"""Measure the tangent-plane prior and Gaussian distance penalty in the full MoE."""
import argparse
import contextlib
import csv
import hashlib
import json
import math
import multiprocessing
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
import shutil

import torch

from experiments import _make_model
from metrics import predict_sdf, sdf_mae
from models import load_model_checkpoint, model_spec
from optimize_thingi import (DATA_SEED, FINAL_SEED, config_for, fresh_evaluation_data,
                           save_csv, training_data)
from pipeline import evaluate_model, train_model

GROUPS = (("100028", 42), ("100077", 42), ("100028", 43))
CONDITIONS = {"full": (True, True), "no-plane": (False, True), "no-distance": (True, False)}


def fingerprint(tensors):
    digest = hashlib.sha256()
    for t in tensors:
        digest.update(str((tuple(t.shape), str(t.dtype))).encode())
        digest.update(t.cpu().contiguous().numpy().tobytes())
    return digest.hexdigest()


def write_json(path, value):
    path.write_text(json.dumps(value, indent=2, allow_nan=False) + "\n")


def reuse_full(source, base, model, cfg, data, run):
    manifest = source / "frozen_runs.json"
    if not manifest.is_file():
        return None
    entries = [r for r in json.loads(manifest.read_text()) if r["directory"] == base]
    if len(entries) != 1:
        return None
    old = source / base
    required = ("config.json", "checkpoint.pt", "training_history.csv", "fresh_metrics.json")
    if not all((old / name).is_file() for name in required):
        return None
    old_cfg = json.loads((old / "config.json").read_text())
    if any(old_cfg.get(k) != v for k, v in json.loads(json.dumps(cfg)).items()):
        return None
    if old_cfg.get("data_seed") != DATA_SEED or old_cfg.get("model_kwargs") != model_spec(model)[1]:
        return None
    fitted = load_model_checkpoint(old / "checkpoint.pt")
    if (model_spec(fitted) != model_spec(model)
            or not torch.equal(fitted.anchor_points, model.anchor_points)
            or not torch.equal(fitted.anchor_normals, model.anchor_normals)):
        return None
    with (old / "training_history.csv").open() as handle:
        best = min(csv.DictReader(handle), key=lambda row: float(row["val_mae"]))
    observed = sdf_mae(predict_sdf(fitted, data["val_x"], cfg["eval_batch_size"]), data["val_sdf"])
    archived = entries[0]
    if not (int(best["epoch"]) == archived["best_epoch"]
            and math.isclose(float(best["val_mae"]), observed, abs_tol=1e-7)
            and math.isclose(archived["val_mae"], observed, abs_tol=1e-7)):
        return None
    for name in ("checkpoint.pt", "training_history.csv"):
        shutil.copyfile(old / name, run / name)
    print(f"Matched full reference from {old} at validation MAE {observed:.9f}")
    return dict(best_epoch=archived["best_epoch"], val_mae=archived["val_mae"],
                train_seconds=archived["train_seconds"], reused_from=base)


def train_group(root, reference, mesh, seed):
    torch.set_num_threads(1)
    cfg = config_for(mesh, seed)
    data = training_data(mesh)
    data_hash = fingerprint([data[k] for k in ("train_x", "train_sdf", "val_x", "val_sdf")])
    rows = []
    for label, (plane, distance) in CONDITIONS.items():
        run = root / f"{mesh}-{seed}-{label}"
        run.mkdir(exist_ok=True)
        model = _make_model("moe", data, cfg, "random")
        model.use_geometry = plane
        model.distance_modulation = distance
        model_type, kwargs = model_spec(model)
        anchors_hash = fingerprint([model.anchor_points, model.anchor_normals])
        initial_hash = fingerprint([p.detach() for p in model.parameters()])
        spec = dict(cfg, model_type=model_type, model_kwargs=kwargs, data_seed=DATA_SEED,
                    selection_metric="min validation MAE", data_sha256=data_hash,
                    anchors_sha256=anchors_hash, initial_parameters_sha256=initial_hash)
        marker = run / "fit.json"
        if marker.exists():
            if json.loads((run / "config.json").read_text()) != json.loads(json.dumps(spec)):
                raise ValueError(f"Existing run configuration changed: {run}")
            rows.append(json.loads(marker.read_text()))
            continue
        write_json(run / "config.json", spec)
        print(f"{run.name}: fitting or checking control", flush=True)
        with (run / "run.log").open("w", buffering=1) as log, contextlib.redirect_stdout(log):
            fit = reuse_full(reference, f"{mesh}-{seed}-moe", model, cfg, data, run) if label == "full" else None
            if fit is None:
                model, history = train_model(model, data, cfg)
                best = min(history, key=lambda entry: entry["val_mae"])
                fit = dict(best_epoch=best["epoch"], val_mae=best["val_mae"],
                           train_seconds=model._training_time_seconds, reused_from="")
                save_csv(run / "training_history.csv", history)
                torch.save(dict(model_type=model_type, model_kwargs=kwargs, state_dict=model.state_dict()),
                           run / "checkpoint.pt")
        row = dict(mesh_id=mesh, seed=seed, condition=label, tangent_prior=plane,
                   distance_modulation=distance, directory=run.name, **fit)
        write_json(marker, row)
        rows.append(row)
    return rows


def evaluate(root, reference, rows):
    all_rows = []
    matched_inputs = {}
    for mesh in dict.fromkeys(row["mesh_id"] for row in rows):
        data = fresh_evaluation_data(mesh)
        eval_hash = fingerprint([data[k] for k in ("test_x", "test_sdf", "eval_surface_points",
                                                   "eval_surface_normals")])
        for row in (r for r in rows if r["mesh_id"] == mesh):
            run = root / row["directory"]
            cfg = dict(config_for(mesh, row["seed"]), seed=FINAL_SEED + 2)
            spec = json.loads((run / "config.json").read_text())
            hashes = tuple(spec[key] for key in ("data_sha256", "anchors_sha256", "initial_parameters_sha256"))
            if hashes != matched_inputs.setdefault((mesh, row["seed"]), hashes):
                raise RuntimeError(f"Conditions have different training inputs or initialization: {run}")
            model = load_model_checkpoint(run / "checkpoint.pt")
            if (model.use_geometry, model.distance_modulation) != CONDITIONS[row["condition"]]:
                raise RuntimeError(f"Checkpoint switches differ from the planned condition: {run}")
            outcome = evaluate_model(model, data, cfg)
            metric = outcome["metrics"]
            if outcome["mesh"] is not None:
                outcome["mesh"].export(run / "reconstructed_mesh.ply")
            reference_metrics = reference / row["reused_from"] / "fresh_metrics.json"
            if row["reused_from"] and reference_metrics.is_file():
                old = json.loads(reference_metrics.read_text())
                for key in ("test_mae", "test_rmse", "chamfer_l1", "normal_consistency", "volumetric_iou"):
                    if not math.isclose(metric[key], old[key], rel_tol=1e-5, abs_tol=1e-7):
                        raise RuntimeError(f"Control mismatch: {run.name}, {key}, {metric[key]}, {old[key]}")
            metric["training_time_seconds"] = row["train_seconds"]
            result = {**row, **metric, "fresh_eval_sha256": eval_hash}
            write_json(run / "fresh_metrics.json", result)
            print(run.name, "MAE", metric["test_mae"], flush=True)
            all_rows.append(result)
    save_csv(root / "metrics.csv", all_rows)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=Path("results/geometry_ablation"))
    parser.add_argument("--reference", type=Path, default=Path("results/optimized_thingi"),
                        help="reuse matching full-MoE controls from this study if available")
    parser.add_argument("--jobs", type=int, choices=(1, 2, 3), default=1)
    args = parser.parse_args()
    torch.set_num_threads(1)
    root = args.output
    root.mkdir(parents=True, exist_ok=True)
    write_json(root / "protocol.json", dict(groups=GROUPS, conditions=CONDITIONS,
               condition_flags=["tangent_prior", "distance_modulation"], data_seed=DATA_SEED,
               evaluation_seed=FINAL_SEED, num_workers=args.jobs, torch_threads_per_worker=1,
               normal_input_in_residual=True, eval_surface_seed=FINAL_SEED + 1,
               predicted_surface_seed=FINAL_SEED + 2))
    if args.jobs == 1:
        groups = [train_group(root, args.reference, mesh, seed) for mesh, seed in GROUPS]
    else:
        with ProcessPoolExecutor(args.jobs, mp_context=multiprocessing.get_context("spawn")) as pool:
            futures = [pool.submit(train_group, root, args.reference, mesh, seed) for mesh, seed in GROUPS]
            groups = [future.result() for future in futures]
    evaluate(root, args.reference, [row for group in groups for row in group])


if __name__ == "__main__":
    main()
