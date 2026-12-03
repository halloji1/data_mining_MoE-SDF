"""Fit and compare three per-shape SDFs on common training and fresh evaluation data."""

import argparse
import csv
import json
from pathlib import Path

import torch

from data import (compute_sdf, load_mesh, normalize_mesh, prepare_mesh_data,
                  sample_query_points, sample_surface)
from experiments import _make_model, default_config
from models import load_model_checkpoint, model_spec
from pipeline import evaluate_model, train_model
from reproduce_thingi_framework import SCAFFOLD_CONFIG

DATA_SEED = 42
FINAL_SEED = 120126
MESH_SEEDS = {"100028": (42, 43), "100075": (42,), "100077": (42,)}
WIDTHS = (48, 64)


def config_for(mesh_id, init_seed):
    return {
        **default_config(), **SCAFFOLD_CONFIG, "device": "cpu", "seed": init_seed,
        "cosine_min_lr": 0.00002, "mesh_path": f"data/test_cases/{mesh_id}.npz",
        "grid_resolution": 56, "iou_resolution": 32, "eval_batch_size": 4096,
    }


def save_csv(path, rows):
    with path.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=rows[0], lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


def fit(root, mesh_id, init_seed, label, data, width=0):
    cfg = config_for(mesh_id, init_seed)
    directory = root / f"{mesh_id}-{init_seed}-{label}{width or ''}"
    directory.mkdir()
    if label == "compact":
        cfg["hidden_dim"] = width
    model = _make_model(label, data, cfg, "random")
    model, history = train_model(model, data, cfg)
    best = min(history, key=lambda row: row["val_mae"])
    model_type, kwargs = model_spec(model)
    torch.save(dict(model_type=model_type, model_kwargs=kwargs, state_dict=model.state_dict()),
               directory / "checkpoint.pt")
    (directory / "config.json").write_text(json.dumps(
        dict(cfg, model=label, model_kwargs=kwargs, data_seed=DATA_SEED), indent=2))
    save_csv(directory / "training_history.csv", history)
    return dict(mesh_id=mesh_id, init_seed=init_seed, model=label, width=width,
                best_epoch=best["epoch"], val_mae=best["val_mae"],
                train_seconds=model._training_time_seconds, directory=directory.name)


def training_data(mesh_id):
    cfg = config_for(mesh_id, DATA_SEED)
    return prepare_mesh_data(cfg["mesh_path"], cfg, query_splits=("train", "val"))


def train_study(root):
    root.mkdir(parents=True, exist_ok=False)
    selection_mesh = "100028"
    development = training_data(selection_mesh)
    candidates = [fit(root, selection_mesh, 42, "compact", development, width)
                  for width in WIDTHS]
    winner = min(candidates, key=lambda row: (row["val_mae"], row["width"]))
    width = winner["width"]
    save_csv(root / "width_selection.csv", candidates)
    print(f"Selected width {width} by validation MAE", flush=True)
    rows = []
    for mesh_id, seeds in MESH_SEEDS.items():
        data = development if mesh_id == selection_mesh else training_data(mesh_id)
        for seed in seeds:
            for label in ("vanilla", "moe", "compact"):
                if mesh_id == selection_mesh and seed == 42 and label == "compact":
                    rows.append(winner)
                else:
                    rows.append(fit(root, mesh_id, seed, label, data,
                                    width if label == "compact" else 0))
    (root / "frozen_runs.json").write_text(json.dumps(rows, indent=2))


def fresh_evaluation_data(mesh_id):
    cfg = config_for(mesh_id, DATA_SEED)
    mesh, _, _ = normalize_mesh(load_mesh(cfg["mesh_path"]))
    points = sample_query_points(mesh, 5000, cfg, torch.Generator().manual_seed(FINAL_SEED))
    surface, normals = sample_surface(mesh, 5000, torch.Generator().manual_seed(FINAL_SEED + 1))
    return dict(test_x=points, test_sdf=compute_sdf(mesh, points),
                eval_surface_points=surface, eval_surface_normals=normals,
                metadata={"mesh_path": cfg["mesh_path"]}, bounds=cfg["query_bound"])


def evaluate_study(root, scaffold_dir=None):
    if scaffold_dir is None:
        rows = json.loads((root / "frozen_runs.json").read_text())
    else:
        rows = [dict(mesh_id=mesh_id, model=label, init_seed=42,
                     directory=f"{mesh_id}_{label}_seed42")
                for mesh_id in ("100028", "100075") for label in ("vanilla", "moe")]
    results = []
    for mesh_id in dict.fromkeys(row["mesh_id"] for row in rows):
        cfg = config_for(mesh_id, DATA_SEED)
        data = fresh_evaluation_data(mesh_id)
        for row in (r for r in rows if r["mesh_id"] == mesh_id):
            directory = (scaffold_dir or root) / row["directory"]
            model = load_model_checkpoint(directory / "checkpoint.pt")
            outcome = evaluate_model(model, data, dict(cfg, seed=FINAL_SEED + 2))
            metrics = outcome["metrics"]
            if scaffold_dir is None:
                if outcome["mesh"] is not None:
                    outcome["mesh"].export(directory / "reconstructed_mesh.ply")
                metrics["training_time_seconds"] = row["train_seconds"]
                (directory / "fresh_metrics.json").write_text(json.dumps(metrics, indent=2))
            results.append({**row, **metrics})
            print(mesh_id, row["init_seed"], row["model"], metrics["test_mae"], flush=True)
    save_csv(root / ("scaffold_fresh.csv" if scaffold_dir else "metrics.csv"), results)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=Path("results/optimized_thingi"))
    parser.add_argument("--stage", choices=("train", "evaluate", "all"), default="all")
    parser.add_argument("--scaffold-dir", type=Path, help="also score original fixed-LR checkpoints")
    args = parser.parse_args()
    torch.set_num_threads(1)
    if args.stage in ("train", "all"):
        train_study(args.output)
    if args.stage in ("evaluate", "all"):
        evaluate_study(args.output)
        if args.scaffold_dir:
            evaluate_study(args.output, args.scaffold_dir)


if __name__ == "__main__":
    main()
