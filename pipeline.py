"""Generic experimental workflow: train -> evaluate -> save.

The pipeline receives an already-built model and an already-prepared data
dictionary of torch tensors (see data.py), so it never needs to know which
architecture or dataset is used.
"""

import json
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd
import torch
from torch.utils.data import DataLoader, TensorDataset

from metrics import predict_sdf, reconstruct_mesh, sdf_mae, sdf_rmse, time_inference

# Values used when a key is missing from the experiment config.
DEFAULT_CONFIG = {
    "seed": 42,
    "device": "auto",
    "epochs": 100,
    "batch_size": 512,
    "lr": 1e-3,
    "eval_batch_size": 4096,
    "grid_resolution": 64,
    "log_every": 10,
    "output_dir": "results/sphere_example",
}


def with_defaults(config):
    return {**DEFAULT_CONFIG, **config}


def set_seed(seed):
    torch.manual_seed(seed)  # model initialisation and any other global torch randomness


def get_device(config):
    """"auto" -> CUDA if available, otherwise CPU.

    Apple MPS is not chosen automatically: in our checks (torch 2.15) it returned
    incorrect input gradients grad_x f for MLPs with hidden width >= 32, which
    would break the planned Eikonal / normal losses. Use device="mps" explicitly
    if you want it anyway.
    """
    if config["device"] != "auto":
        return torch.device(config["device"])
    return torch.device("cuda" if torch.cuda.is_available() else "cpu")


def train_model(model, data, config):
    """Adam + L1 SDF loss. Keeps the weights with the lowest validation MAE."""
    config = with_defaults(config)
    set_seed(config["seed"])
    device = get_device(config)
    model.to(device)

    dataset = TensorDataset(data["train_x"], data["train_sdf"])  # [N, 3], [N, 1] CPU tensors
    loader = DataLoader(dataset, batch_size=config["batch_size"], shuffle=True,
                        generator=torch.Generator().manual_seed(config["seed"]))
    optimizer = torch.optim.Adam(model.parameters(), lr=config["lr"])

    history, best_val, best_state = [], float("inf"), None
    for epoch in range(1, config["epochs"] + 1):
        model.train()
        total_loss = 0.0
        for x, target in loader:
            x, target = x.to(device), target.to(device)   # x: [B, 3], target: [B, 1]
            pred = model(x)                                 # [B, 1]
            loss = (pred - target).abs().mean()             # L1 SDF loss
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
            total_loss += loss.item() * len(x)

        val_mae = sdf_mae(predict_sdf(model, data["val_x"], config["eval_batch_size"]), data["val_sdf"])
        history.append({"epoch": epoch, "train_loss": total_loss / len(dataset), "val_mae": val_mae})
        if val_mae < best_val:
            best_val = val_mae
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
        if epoch == 1 or epoch % config["log_every"] == 0 or epoch == config["epochs"]:
            print(f"epoch {epoch:4d}  train L1 {history[-1]['train_loss']:.5f}  val MAE {val_mae:.5f}")

    model.load_state_dict(best_state)
    return model, history


def evaluate_model(model, data, config):
    """Test-set SDF errors, inference timing and a Marching Cubes reconstruction."""
    config = with_defaults(config)
    pred = predict_sdf(model, data["test_x"], config["eval_batch_size"])
    mesh = reconstruct_mesh(model, config["grid_resolution"], data["bounds"])
    metrics = {
        "test_mae": sdf_mae(pred, data["test_sdf"]),
        "test_rmse": sdf_rmse(pred, data["test_sdf"]),
        "num_parameters": sum(p.numel() for p in model.parameters()),
        "reconstruction": "ok" if mesh is not None else "failed: no zero crossing",
        **time_inference(model, data["test_x"], config["eval_batch_size"]),
    }
    return {"metrics": metrics, "mesh": mesh}


def save_results(model, history, results, config):
    config = with_defaults(config)
    out = config["output_dir"]
    os.makedirs(out, exist_ok=True)
    with open(os.path.join(out, "config.json"), "w") as f:
        json.dump(config, f, indent=2)
    torch.save(model.state_dict(), os.path.join(out, "model.pt"))
    pd.DataFrame(history).to_csv(os.path.join(out, "training_history.csv"), index=False)
    with open(os.path.join(out, "metrics.json"), "w") as f:
        json.dump(results["metrics"], f, indent=2)
    if results["mesh"] is not None:
        results["mesh"].export(os.path.join(out, "reconstructed_mesh.ply"))

    epochs = [row["epoch"] for row in history]
    plt.figure(figsize=(5, 3.5))
    plt.semilogy(epochs, [row["train_loss"] for row in history], label="train L1")
    plt.semilogy(epochs, [row["val_mae"] for row in history], label="val MAE")
    plt.xlabel("epoch")
    plt.legend()
    plt.tight_layout()
    plt.savefig(os.path.join(out, "loss_curve.png"), dpi=120)
    plt.close()


def run_pipeline(model, data, config):
    # 1. Train model
    model, history = train_model(model, data, config)

    # 2. Evaluate model
    results = evaluate_model(model, data, config)

    # 3. Save results
    save_results(model, history, results, config)

    return results
