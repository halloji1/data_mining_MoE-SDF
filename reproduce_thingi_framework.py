"""Reproduce the Thingi10K comparison with the original scaffold defaults."""

import argparse

from experiments import thingi10k_experiment


SCAFFOLD_CONFIG = {
    "seed": 42,
    "device": "auto",
    "epochs": 100,
    "batch_size": 512,
    "lr": 1e-3,
    "num_surface_points": 4096,
    "num_train_points": 20000,
    "num_val_points": 5000,
    "num_test_points": 5000,
    "near_surface_ratio": 0.5,
    "noise_std": 0.02,
    "query_bound": 1.2,
    "sdf_batch_size": 4096,
    "eikonal_weight": 0.0,
    "normal_weight": 0.0,
    "num_experts": 32,
    "sampler": "random",
    "output_root": "results/thingi10k_scaffold_aligned",
}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "meshes", nargs="*",
        default=["data/test_cases/100028.npz", "data/test_cases/100075.npz"],
        help="validated Thingi10K NPZ mesh paths",
    )
    args = parser.parse_args()
    for mesh_path in args.meshes:
        for model_name in ("vanilla", "moe"):
            result = thingi10k_experiment(mesh_path, model=model_name, **SCAFFOLD_CONFIG)
            print({"mesh": mesh_path, "model": model_name, **result["metrics"]})


if __name__ == "__main__":
    main()
