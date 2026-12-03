"""Time the four archived sphere models and a matched exact/linear attention pair."""

import argparse
import csv
import json
import random
import statistics
import time
from pathlib import Path

import torch

from data import prepare_sphere_data
from experiments import _make_model, default_config
from metrics import predict_sdf, time_cache_preprocessing
from models import load_model_checkpoint


WARMUPS = 3
REPEATS = 15
TIMING_PROTOCOL = {"timing_cpu_threads": 1, "timing_repeats": REPEATS, "timing_warmups": WARMUPS}


def measure(models, queries, batch_size):
    """Shuffle execution order in each round and time cache builds separately."""
    elapsed = {name: [] for name in models}
    cache_builds = {name: [] for name in models}
    rng = random.Random(42)
    for trial in range(WARMUPS + REPEATS):
        order = list(models)
        rng.shuffle(order)
        for name in order:
            model = models[name]
            cache_ms = time_cache_preprocessing(model)
            start = time.perf_counter()
            predict_sdf(model, queries, batch_size)
            query_ms = (time.perf_counter() - start) * 1000
            if trial >= WARMUPS:
                elapsed[name].append(query_ms)
                if cache_ms is not None:
                    cache_builds[name].append(cache_ms)
    return {name: (statistics.median(elapsed[name]),
                   statistics.median(cache_builds[name]) if cache_builds[name] else None)
            for name in models}


def frozen_sphere_runs(checkpoint_dir):
    with (checkpoint_dir / "summary.csv").open() as source:
        rows = list(csv.DictReader(source))
    if sorted(row["model"] for row in rows) != ["linear", "moe", "separable-exact", "vanilla"]:
        raise ValueError("expected a four-model sphere architecture suite summary")
    models = {}
    for row in rows:
        run_dir = checkpoint_dir / Path(row["output_dir"]).name
        models[row["model"]] = load_model_checkpoint(run_dir / "checkpoint.pt").eval()
        if row["model"] == "vanilla":
            config = json.loads((run_dir / "config.json").read_text())
    queries = prepare_sphere_data(config)["test_x"]
    timings = measure(models, queries, config["eval_batch_size"])
    for row in rows:
        median, build = timings[row["model"]]
        row.update(inference_ms_median=median, queries_per_second=1000 * len(queries) / median,
                   attention_cache_preprocess_ms=build, **TIMING_PROTOCOL)
        for extra in ("output_dir", "reconstruction", "peak_training_memory_mb", "inference_ms_std"):
            row.pop(extra, None)
    return rows


def scaling_runs():
    config = default_config(seed=42)
    config["attention_features"] = 256
    data = prepare_sphere_data(config)
    queries = data["test_x"][:128]
    rows = []
    for count in (8, 16, 32, 64, 128, 256, 512, 1024, 2048):
        config["num_experts"] = count
        exact = _make_model("separable-exact", data, config, "random").eval()
        linear = _make_model("linear", data, config, "random").eval()
        linear.load_state_dict(exact.state_dict(), strict=False)
        error = predict_sdf(exact, queries) - predict_sdf(linear, queries)
        timings = measure({"exact": exact, "linear": linear}, queries, 256)
        exact_ms, _ = timings["exact"]
        linear_ms, cache_ms = timings["linear"]
        rows.append({
            "num_experts": count, "num_features": config["attention_features"],
            "query_count": len(queries), "attention_approx_mae": error.abs().mean().item(),
            "attention_approx_rmse": error.square().mean().sqrt().item(),
            "cache_preprocess_ms": cache_ms, "exact_query_ms": exact_ms, "linear_query_ms": linear_ms,
            "exact_queries_per_second": 1000 * len(queries) / exact_ms,
            "linear_queries_per_second": 1000 * len(queries) / linear_ms,
            "speedup_after_cache": exact_ms / linear_ms, **TIMING_PROTOCOL,
        })
    return rows


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint-dir", type=Path, required=True,
                        help="sphere architecture suite output containing summary.csv and run directories")
    parser.add_argument("--output-dir", type=Path, default=Path("results/sphere_timing"))
    args = parser.parse_args()
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    args.output_dir.mkdir(exist_ok=True, parents=True)
    for name, rows in (("sphere_architecture", frozen_sphere_runs(args.checkpoint_dir)),
                       ("attention_scaling", scaling_runs())):
        target = args.output_dir / f"{name}.csv"
        with target.open("w", newline="") as stream:
            writer = csv.DictWriter(stream, fieldnames=rows[0].keys(), lineterminator="\n")
            writer.writeheader()
            writer.writerows(rows)
        print(target)


if __name__ == "__main__":
    main()
