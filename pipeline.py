"""Model-agnostic training, evaluation, and artifact saving."""

import csv
import json
import os
import time

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
import torch.nn.functional as F
import trimesh
from torch.utils.data import DataLoader, TensorDataset

from data import load_mesh, normalize_mesh
from metrics import (predict_sdf, reconstruct_mesh, sdf_mae, sdf_rmse,
                     surface_metrics, time_cache_preprocessing, time_inference,
                     volumetric_iou)
from models import model_spec

DEFAULT_CONFIG = {
    "seed": 42,
    "device": "auto",
    "epochs": 100,
    "batch_size": 512,
    "lr": 1e-3,
    "eval_batch_size": 4096,
    "grid_resolution": 64,
    "iou_resolution": 32,
    "log_every": 10,
    "eikonal_weight": 0.0,
    "normal_weight": 0.0,
    "output_dir": "results/sphere_example",
}


def with_defaults(config):
    return {**DEFAULT_CONFIG, **config}


def set_seed(seed):
    torch.manual_seed(int(seed))
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(int(seed))


def get_device(config):
    if config["device"] != "auto":
        return torch.device(config["device"])
    return torch.device("cuda" if torch.cuda.is_available() else "cpu")


def _spatial_gradient(prediction, points, create_graph=True):
    return torch.autograd.grad(prediction.sum(), points, create_graph=create_graph,
                               retain_graph=create_graph, only_inputs=True)[0]


def train_model(model, data, config):
    """Fit an SDF with L1 supervision and optional Eikonal / normal losses."""
    config = with_defaults(config)
    set_seed(config["seed"])
    device = get_device(config)
    model.to(device)
    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats(device)

    dataset = TensorDataset(data["train_x"], data["train_sdf"])
    loader = DataLoader(dataset, batch_size=config["batch_size"], shuffle=True,
                        generator=torch.Generator().manual_seed(config["seed"]))
    optimizer = torch.optim.Adam(model.parameters(), lr=config["lr"])
    scheduler = None
    if config.get("cosine_min_lr") is not None:
        scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
            optimizer, T_max=config["epochs"], eta_min=config["cosine_min_lr"])
    eikonal_weight = float(config["eikonal_weight"])
    normal_weight = float(config["normal_weight"])
    surface_generator = torch.Generator().manual_seed(config["seed"] + 90_001)
    surface_points = data.get("surface_points")
    surface_normals = data.get("surface_normals")
    if normal_weight > 0 and (surface_points is None or surface_normals is None):
        raise ValueError("normal_weight > 0 requires surface_points and surface_normals")

    history, best_val, best_state = [], float("inf"), None
    train_started = time.perf_counter()
    for epoch in range(1, config["epochs"] + 1):
        model.train()
        totals = {"sdf": 0.0, "eikonal": 0.0, "normal": 0.0, "total": 0.0}
        seen = 0
        for x, target in loader:
            x = x.to(device).requires_grad_(eikonal_weight > 0)
            target = target.to(device)
            prediction = model(x)
            sdf_loss = (prediction - target).abs().mean()
            eikonal_loss = prediction.new_zeros(())
            if eikonal_weight > 0:
                gradient = _spatial_gradient(prediction, x)
                eikonal_loss = (gradient.norm(dim=-1) - 1.0).square().mean()

            normal_loss = prediction.new_zeros(())
            if normal_weight > 0:
                count = min(len(x), len(surface_points))
                indices = torch.randint(len(surface_points), (count,), generator=surface_generator)
                surface_x = surface_points[indices].to(device).requires_grad_(True)
                target_normals = surface_normals[indices].to(device)
                surface_prediction = model(surface_x)
                surface_gradient = _spatial_gradient(surface_prediction, surface_x)
                normal_loss = (1.0 - F.cosine_similarity(surface_gradient, target_normals, dim=-1)).mean()

            loss = sdf_loss + eikonal_weight * eikonal_loss + normal_weight * normal_loss
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            optimizer.step()
            batch_size = len(x)
            totals["sdf"] += sdf_loss.detach().item() * batch_size
            totals["eikonal"] += eikonal_loss.detach().item() * batch_size
            totals["normal"] += normal_loss.detach().item() * batch_size
            totals["total"] += loss.detach().item() * batch_size
            seen += batch_size

        if scheduler is not None:
            scheduler.step()

        val_prediction = predict_sdf(model, data["val_x"], config["eval_batch_size"])
        val_mae = sdf_mae(val_prediction, data["val_sdf"])
        row = {"epoch": epoch, "train_loss": totals["total"] / max(seen, 1),
               "train_sdf_l1": totals["sdf"] / max(seen, 1),
               "train_eikonal": totals["eikonal"] / max(seen, 1),
               "train_normal": totals["normal"] / max(seen, 1),
               "val_mae": val_mae}
        history.append(row)
        if val_mae < best_val:
            best_val = val_mae
            best_state = {key: value.detach().cpu().clone() for key, value in model.state_dict().items()}
        if epoch == 1 or epoch % config["log_every"] == 0 or epoch == config["epochs"]:
            print(f"epoch {epoch:4d}  train SDF L1 {row['train_sdf_l1']:.5f}  "
                  f"val MAE {val_mae:.5f}  total {row['train_loss']:.5f}")

    if best_state is None:
        raise RuntimeError("training produced no checkpoint; check that epochs is positive")
    model.load_state_dict(best_state)
    if hasattr(model, "clear_cache"):
        model.clear_cache()
    model._training_time_seconds = time.perf_counter() - train_started
    model._training_peak_memory_mb = (torch.cuda.max_memory_allocated(device) / (1024 ** 2)
                                      if device.type == "cuda" else None)
    return model, history


def _reference_mesh(data):
    metadata = data.get("metadata", {})
    if metadata.get("dataset") == "sphere":
        return trimesh.creation.icosphere(subdivisions=4, radius=float(metadata["radius"]))
    mesh_path = metadata.get("mesh_path")
    if mesh_path and os.path.exists(mesh_path):
        mesh, _, _ = normalize_mesh(load_mesh(mesh_path))
        return mesh
    return None


def evaluate_model(model, data, config):
    """Evaluate SDF fit, surface geometry, occupancy, speed, and memory."""
    config = with_defaults(config)
    device = get_device(config)
    model.eval()
    cache_preprocessing_ms = time_cache_preprocessing(model)
    prediction = predict_sdf(model, data["test_x"], config["eval_batch_size"])
    mesh = reconstruct_mesh(model, config["grid_resolution"], data["bounds"])
    reference = _reference_mesh(data)
    metrics = {
        "test_mae": sdf_mae(prediction, data["test_sdf"]),
        "test_rmse": sdf_rmse(prediction, data["test_sdf"]),
        "num_parameters": sum(parameter.numel() for parameter in model.parameters()),
        "num_experts": getattr(model, "num_experts", None),
        "attention_cache_preprocess_ms": cache_preprocessing_ms,
        "reconstruction": "ok" if mesh is not None else "failed: no zero crossing",
        "training_time_seconds": getattr(model, "_training_time_seconds", None),
        "peak_training_memory_mb": getattr(model, "_training_peak_memory_mb", None),
        **time_inference(model, data["test_x"], config["eval_batch_size"]),
    }
    if getattr(model, "attention", None) == "linear" and hasattr(model, "exact_attention_forward"):
        exact_parts = []
        with torch.no_grad():
            for chunk in data["test_x"].split(config["eval_batch_size"]):
                exact_parts.append(model.exact_attention_forward(chunk.to(device)).cpu())
        exact_prediction = torch.cat(exact_parts)
        approximation_error = prediction - exact_prediction
        metrics["softmax_approx_mae"] = approximation_error.abs().mean().item()
        metrics["softmax_approx_rmse"] = approximation_error.square().mean().sqrt().item()
    if mesh is not None and data.get("eval_surface_points") is not None:
        metrics.update(surface_metrics(mesh, data["eval_surface_points"],
                                       data.get("eval_surface_normals"),
                                       num_samples=config.get("surface_metric_samples", 5000),
                                       seed=config["seed"]))
    else:
        metrics.update({"chamfer_l1": None, "chamfer_l2": None, "normal_consistency": None})
    metrics["volumetric_iou"] = (volumetric_iou(mesh, reference, data["bounds"],
                                                config["iou_resolution"])
                                  if mesh is not None and reference is not None else None)
    return {"metrics": metrics, "mesh": mesh, "reference_mesh": reference}


def _jsonable(value):
    if isinstance(value, dict):
        return {str(key): _jsonable(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [_jsonable(item) for item in value]
    if isinstance(value, (str, int, float, bool)) or value is None:
        return value
    if isinstance(value, torch.Tensor):
        return value.detach().cpu().tolist()
    return str(value)


def save_results(model, history, results, config):
    config = with_defaults(config)
    output_dir = config["output_dir"]
    os.makedirs(output_dir, exist_ok=True)
    with open(os.path.join(output_dir, "config.json"), "w", encoding="utf-8") as file:
        json.dump(_jsonable(config), file, indent=2)
    torch.save(model.state_dict(), os.path.join(output_dir, "model.pt"))
    model_type, model_kwargs = model_spec(model)
    torch.save({"model_type": model_type, "model_kwargs": model_kwargs,
                "state_dict": model.state_dict()}, os.path.join(output_dir, "checkpoint.pt"))
    if history:
        with open(os.path.join(output_dir, "training_history.csv"), "w", newline="", encoding="utf-8") as file:
            writer = csv.DictWriter(file, fieldnames=list(history[0]))
            writer.writeheader()
            writer.writerows(history)
    with open(os.path.join(output_dir, "metrics.json"), "w", encoding="utf-8") as file:
        json.dump(_jsonable(results["metrics"]), file, indent=2)
    if results["mesh"] is not None:
        results["mesh"].export(os.path.join(output_dir, "reconstructed_mesh.ply"))
        mesh_metadata = getattr(model, "_source_metadata", None)
        if mesh_metadata and mesh_metadata.get("center") is not None:
            original = results["mesh"].copy()
            center = np.asarray(torch.as_tensor(mesh_metadata["center"]).detach().cpu())
            original.vertices = original.vertices * float(mesh_metadata["scale"]) + center
            original.export(os.path.join(output_dir, "reconstructed_mesh_original.ply"))

    if history:
        epochs = [row["epoch"] for row in history]
        plt.figure(figsize=(7, 4))
        plt.semilogy(epochs, [row["train_sdf_l1"] for row in history], label="train SDF L1")
        plt.semilogy(epochs, [row["val_mae"] for row in history], label="validation MAE")
        if any(row.get("train_eikonal", 0) > 0 for row in history):
            plt.semilogy(epochs, [max(row["train_eikonal"], 1e-8) for row in history], label="Eikonal")
        if any(row.get("train_normal", 0) > 0 for row in history):
            plt.semilogy(epochs, [max(row["train_normal"], 1e-8) for row in history], label="normal")
        plt.xlabel("epoch")
        plt.ylabel("loss")
        plt.legend()
        plt.tight_layout()
        plt.savefig(os.path.join(output_dir, "loss_curve.png"), dpi=150)
        plt.close()


def run_pipeline(model, data, config):
    model, history = train_model(model, data, config)
    if data.get("metadata"):
        model._source_metadata = data["metadata"]
    results = evaluate_model(model, data, config)
    save_results(model, history, results, config)
    return results
