"""Reproducible architecture and sampling experiments.

Examples:
    python experiments.py                         # compare four models on a sphere
    python experiments.py --suite sampling        # fixed-budget anchor ablation
    python experiments.py --suite full --epochs 50
    python experiments.py data/test_cases/model.npz --model linear
"""

import argparse
import csv
import os
import sys

import torch

from compact_moe import CompactMoESDF
from data import prepare_mesh_data, prepare_sphere_data
from metrics import predict_sdf, time_cache_preprocessing, time_inference
from models import ExactSeparableMoESDF, LinearAttentionMoESDF, MoESDF, VanillaSDF
from pipeline import run_pipeline, set_seed
from sampling import SAMPLERS, sample_experts


def unique_dir(path):
    """Return a fresh output path without replacing any prior experiment."""
    candidate, index = path, 1
    while os.path.exists(candidate):
        candidate, index = f"{path}_{index}", index + 1
    return candidate


def default_config(seed=42, epochs=30, output_dir="results/sphere_study"):
    return {
        "seed": seed,
        "device": "auto",
        "epochs": epochs,
        "batch_size": 512,
        "eval_batch_size": 4096,
        "lr": 5e-4,
        "num_surface_points": 2048,
        "num_eval_surface_points": 5000,
        "num_train_points": 8000,
        "num_val_points": 2000,
        "num_test_points": 3000,
        "near_surface_ratio": 0.7,
        "noise_scales": (0.01, 0.05),
        "radius": 0.5,
        "bounds": 1.2,
        "num_experts": 32,
        "hidden_dim": 64,
        "embedding_dim": 16,
        "query_dim": 32,
        "attention_features": 1024,
        "expert_chunk_size": 32,
        "initial_sigma": 0.35,
        "initial_temperature": 1.0,
        "eikonal_weight": 0.05,
        "normal_weight": 0.02,
        "grid_resolution": 56,
        "iou_resolution": 32,
        "output_root": output_dir,
    }


def _make_model(model_name, data, config, sampler="random"):
    set_seed(config["seed"])
    if model_name == "vanilla":
        return VanillaSDF(hidden_dim=128, num_layers=4)
    anchors, normals, _ = sample_experts(
        data["surface_points"], data["surface_normals"], config["num_experts"],
        method=sampler, seed=config["seed"])
    if model_name == "compact":
        return CompactMoESDF(anchors, normals, hidden_dim=config["hidden_dim"])
    common = {
        "hidden_dim": config["hidden_dim"],
        "embedding_dim": config["embedding_dim"],
        "query_dim": config["query_dim"],
        "initial_sigma": config["initial_sigma"],
        "initial_temperature": config["initial_temperature"],
    }
    if model_name == "moe":
        return MoESDF(anchors, normals, expert_chunk_size=config["expert_chunk_size"], **common)
    if model_name == "separable-exact":
        return ExactSeparableMoESDF(anchors, normals, **common)
    if model_name == "linear":
        return LinearAttentionMoESDF(
            anchors, normals, num_features=config["attention_features"],
            random_seed=config["seed"], **common)
    raise ValueError(f"unknown model: {model_name}")


def _run_one(data, config, model_name, sampler, output_name):
    run_config = dict(config)
    run_config["model"] = model_name
    run_config["sampler"] = sampler
    run_config["output_dir"] = unique_dir(os.path.join(config["output_root"], output_name))
    model = _make_model(model_name, data, run_config, sampler)
    results = run_pipeline(model, data, run_config)
    row = {"model": model_name, "sampler": sampler, "output_dir": run_config["output_dir"],
           **results["metrics"]}
    print(row)
    return row


def _save_summary(rows, output_root):
    os.makedirs(output_root, exist_ok=True)
    path = os.path.join(output_root, "summary.csv")
    fields = list(dict.fromkeys(key for row in rows for key in row))
    with open(path, "w", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(file, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)
    print(f"Saved experiment summary: {path}")


def benchmark_attention_scaling(data, config, output_root, query_count=128):
    """Benchmark exact vs cached linear attention at increasing expert counts.

    Models are initialized identically at each K and evaluated without training;
    this isolates attention scaling and kernel approximation from optimization.
    """
    device = torch.device("cuda" if config["device"] == "auto" and torch.cuda.is_available()
                          else config["device"] if config["device"] != "auto" else "cpu")
    queries = data["test_x"][:query_count]
    expert_counts = [k for k in (8, 16, 32, 64, 128, 256, 512, 1024, 2048)
                     if k <= len(data["surface_points"])]
    rows = []
    for count in expert_counts:
        run_config = dict(config, num_experts=count)
        exact = _make_model("separable-exact", data, run_config, "random").to(device).eval()
        linear = _make_model("linear", data, run_config, "random").to(device).eval()
        linear.load_state_dict(exact.state_dict(), strict=False)
        with torch.no_grad():
            exact_prediction = predict_sdf(exact, queries, batch_size=256)
            linear_prediction = predict_sdf(linear, queries, batch_size=256)
        approximation_error = linear_prediction - exact_prediction
        cache_ms = time_cache_preprocessing(linear)
        exact_timing = time_inference(exact, queries, batch_size=256,
                                      num_warmup=1, num_repeats=3)
        linear_timing = time_inference(linear, queries, batch_size=256,
                                       num_warmup=1, num_repeats=3)
        rows.append({
            "num_experts": count,
            "num_features": config["attention_features"],
            "query_count": len(queries),
            "attention_approx_mae": approximation_error.abs().mean().item(),
            "attention_approx_rmse": approximation_error.square().mean().sqrt().item(),
            "cache_preprocess_ms": cache_ms,
            "exact_query_ms": exact_timing["inference_ms_median"],
            "linear_query_ms": linear_timing["inference_ms_median"],
            "exact_queries_per_second": exact_timing["queries_per_second"],
            "linear_queries_per_second": linear_timing["queries_per_second"],
            "speedup_after_cache": exact_timing["inference_ms_median"] /
                                   max(linear_timing["inference_ms_median"], 1e-12),
        })
        print(rows[-1])
    _save_summary(rows, output_root)
    return rows


def run_suite(mesh_path=None, suite="architecture", model_name="all", sampler="random",
              epochs=30, seed=42, output_dir=None, attention_features=1024, lr=5e-4):
    output_dir = output_dir or ("results/mesh_study" if mesh_path else "results/sphere_study")
    config = default_config(seed=seed, epochs=epochs, output_dir=output_dir)
    config["attention_features"] = int(attention_features)
    config["lr"] = float(lr)
    if mesh_path:
        config.update({"mesh_path": mesh_path, "query_bound": 1.2, "sdf_batch_size": 4096})
        data = prepare_mesh_data(mesh_path, config)
    else:
        data = prepare_sphere_data(config)

    if suite == "attention-scaling":
        return benchmark_attention_scaling(data, config, output_dir)

    rows = []
    if suite in {"architecture", "full"}:
        selected_models = ([model_name] if model_name != "all" else
                           ["vanilla", "moe", "separable-exact", "linear"])
        for name in selected_models:
            model_sampler = sampler if name != "vanilla" else "random"
            rows.append(_run_one(data, config, name, model_sampler, f"{name}_{model_sampler}"))
    if suite in {"sampling", "full"}:
        for sampling_method in SAMPLERS:
            rows.append(_run_one(data, config, "moe", sampling_method,
                                 f"sampling_{sampling_method}"))
    _save_summary(rows, output_dir)
    return rows


def sphere_experiment(**overrides):
    """Backwards-compatible single sphere baseline helper."""
    config = default_config()
    config.update(overrides)
    data = prepare_sphere_data(config)
    model = _make_model("vanilla", data, config)
    config["output_dir"] = unique_dir(os.path.join(config["output_root"], "vanilla"))
    return run_pipeline(model, data, config)


def thingi10k_experiment(mesh_path, model="vanilla", **overrides):
    """Fit a model to one validated Thingi10K-style NPZ mesh."""
    config = default_config(output_dir="results/test_cases")
    config.update(overrides)
    config.update({"mesh_path": mesh_path, "query_bound": 1.2, "sdf_batch_size": 4096})
    config["model"] = model
    config["sampler"] = config.get("sampler", "random")
    mesh_id = os.path.splitext(os.path.basename(mesh_path))[0]
    data = prepare_mesh_data(mesh_path, config)
    config["output_dir"] = unique_dir(os.path.join(config["output_root"], f"{mesh_id}_{model}_seed{config['seed']}"))
    model_instance = _make_model(model, data, config, config.get("sampler", "random"))
    return run_pipeline(model_instance, data, config)


def main(argv=None):
    parser = argparse.ArgumentParser(description="Train and compare SDF models on a sphere or NPZ mesh.")
    parser.add_argument("mesh", nargs="?", help="optional validated NPZ mesh with vertices and facets")
    parser.add_argument("--suite", choices=("architecture", "sampling", "full", "attention-scaling"),
                        default="architecture")
    parser.add_argument("--model", choices=("all", "vanilla", "moe", "separable-exact", "linear", "compact"),
                        default="all", help="'all' runs the original four-model comparison")
    parser.add_argument("--sampler", choices=tuple(SAMPLERS), default="random")
    parser.add_argument("--epochs", type=int, default=30)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--attention-features", type=int, default=1024)
    parser.add_argument("--lr", type=float, default=5e-4)
    parser.add_argument("--output-dir", default=None)
    args = parser.parse_args(argv)
    if args.mesh and args.suite == "architecture" and args.model != "all":
        thingi10k_experiment(args.mesh, model=args.model, epochs=args.epochs, seed=args.seed,
                             output_root=args.output_dir or "results/test_cases", sampler=args.sampler,
                             attention_features=args.attention_features, lr=args.lr)
        return
    run_suite(args.mesh, suite=args.suite, model_name=args.model, sampler=args.sampler,
              epochs=args.epochs, seed=args.seed, output_dir=args.output_dir,
              attention_features=args.attention_features, lr=args.lr)


if __name__ == "__main__":
    main()
