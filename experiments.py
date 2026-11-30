"""Experiment definitions. Run with:
    python experiments.py                                  # synthetic sphere
    python experiments.py data/test_cases/100028.npz        # one Thingi10K mesh (NPZ)

To create a new experiment, copy sphere_experiment() and change
  - the config dictionary (hyperparameters, output_dir),
  - the data function (prepare_sphere_data or prepare_mesh_data, see thingi10k_experiment),
  - the model (any nn.Module with pred = model(x), x: [B, 3] -> pred: [B, 1]).
run_pipeline() stays the same.
"""

import os
import sys

from data import prepare_mesh_data, prepare_sphere_data
from models import VanillaSDF
from pipeline import run_pipeline


def sphere_experiment():

    config = {
        "seed": 42,
        "device": "auto",
        "epochs": 100,
        "batch_size": 512,
        "lr": 1e-3,
        "output_dir": "results/sphere_example",
    }

    data = prepare_sphere_data(config)

    model = VanillaSDF()

    results = run_pipeline(model, data, config)

    print(results["metrics"])
    return results


def unique_dir(path):
    """Return path, or path_1, path_2, ... if it already exists, so runs are never overwritten."""
    candidate, i = path, 1
    while os.path.exists(candidate):
        candidate, i = f"{path}_{i}", i + 1
    return candidate


def thingi10k_experiment(mesh_path, **overrides):
    """Fit one independent SDF model to one Thingi10K NPZ mesh.

    Keyword overrides (e.g. epochs=2) replace config entries, which is handy for smoke tests.
    """
    config = {
        # Data
        "seed": 42,
        "num_surface_points": 4096,
        "num_train_points": 20000,
        "num_val_points": 5000,
        "num_test_points": 5000,
        "near_surface_ratio": 0.5,
        "noise_std": 0.02,
        "query_bound": 1.2,
        "sdf_batch_size": 4096,

        # Training
        "device": "auto",
        "epochs": 100,
        "batch_size": 512,
        "lr": 1e-3,
    }
    config.update(overrides)
    mesh_id = os.path.splitext(os.path.basename(mesh_path))[0]
    config.setdefault("output_dir", unique_dir(f"results/test_cases/{mesh_id}_seed{config['seed']}"))
    config["mesh_path"] = mesh_path

    data = prepare_mesh_data(mesh_path, config)

    model = VanillaSDF()

    results = run_pipeline(model, data, config)

    print(results["metrics"])
    return results


if __name__ == "__main__":
    if len(sys.argv) > 1:
        thingi10k_experiment(sys.argv[1])
    else:
        sphere_experiment()
