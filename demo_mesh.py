"""Create a tiny procedural watertight mesh for exercising the NPZ pipeline."""

import argparse
import os

import numpy as np
import trimesh


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", default="data/test_cases/procedural_box.npz")
    args = parser.parse_args()
    os.makedirs(os.path.dirname(args.output) or ".", exist_ok=True)
    mesh = trimesh.creation.box(extents=(1.2, 0.8, 0.6))
    mesh.apply_translation((1.7, -0.8, 0.3))
    np.savez_compressed(args.output,
                        vertices=np.asarray(mesh.vertices, dtype=np.float32),
                        facets=np.asarray(mesh.faces, dtype=np.int64))
    print(f"Saved procedural watertight mesh: {args.output}")


if __name__ == "__main__":
    main()
