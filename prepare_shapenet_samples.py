"""Convert the five ShapeNetCore v2 report inputs from locally available ZIPs."""

import argparse
import csv
import hashlib
import io
from pathlib import Path
import zipfile

import numpy as np
from skimage.measure import marching_cubes
import trimesh
from trimesh.exchange.binvox import load_binvox

from data import load_mesh, validate_mesh


def voxel_to_mesh(raw, source_dimension, pooled_dimension):
    grid = load_binvox(io.BytesIO(raw))
    factor, remainder = divmod(source_dimension, pooled_dimension)
    if tuple(grid.shape) != (source_dimension,) * 3 or remainder or not factor:
        raise ValueError(f"Cannot pool voxel grid with shape {grid.shape} to {pooled_dimension}³")
    pooled = grid.matrix.reshape((pooled_dimension, factor) * 3).mean(axis=(1, 3, 5))
    vertices, facets, _, _ = marching_cubes(
        np.pad(pooled, 1), level=0.25, gradient_direction="ascent", allow_degenerate=False
    )
    centers = (vertices - 1) * factor + (factor - 1) / 2
    vertices = trimesh.transform_points(centers, grid.transform)
    mesh = trimesh.Trimesh(vertices=vertices, faces=facets, process=False)
    validate_mesh(mesh, "voxel-derived surface")
    return mesh


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("archives", type=Path, help="directory containing the five category ZIPs")
    parser.add_argument("--output", type=Path, default=Path("data/shapenet/solid_voxels"))
    args = parser.parse_args()
    manifest = Path(__file__).with_name("reports") / "shapenet_inputs.csv"
    with manifest.open(newline="") as file:
        samples = list(csv.DictReader(file))
    args.output.mkdir(parents=True, exist_ok=True)

    for sample in samples:
        archive = args.archives / f"{sample['category']}.zip"
        with archive.open("rb") as file:
            digest = hashlib.file_digest(file, "sha256").hexdigest()
        if digest != sample["archive_sha256"]:
            raise ValueError(f"{archive}: SHA-256 differs from the reported archive")
        with zipfile.ZipFile(archive) as file:
            raw = file.read(sample["binvox_member"])
        if hashlib.sha256(raw).hexdigest() != sample["binvox_sha256"]:
            raise ValueError(f"{sample['model_id']}: solid voxel input failed SHA-256 verification")
        mesh = voxel_to_mesh(raw, int(sample["source_dimension"]), int(sample["pooled_dimension"]))
        if len(mesh.faces) != int(sample["faces"]) or len(mesh.vertices) != int(sample["vertices"]):
            raise ValueError(f"{sample['model_id']}: converted geometry differs from the report")
        destination = args.output / f"{sample['model_id']}.npz"
        if not destination.exists():
            np.savez_compressed(destination, vertices=mesh.vertices, facets=mesh.faces)
        saved = load_mesh(destination)
        if not (np.array_equal(saved.vertices, mesh.vertices) and np.array_equal(saved.faces, mesh.faces)):
            raise ValueError(f"{destination}: existing geometry differs from the reported conversion")
        print(destination)


if __name__ == "__main__":
    main()
