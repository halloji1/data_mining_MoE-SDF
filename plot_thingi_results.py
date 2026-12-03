"""Plot reference and seed-42 reconstructions from the frozen Thingi10K study."""

import argparse
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import trimesh

from data import load_mesh, normalize_mesh


# Look at the two circular openings on 100028's positive-y side and at the
# concentric gears and bore on 100077's positive-x side.
VIEWS = {"100028": (-0.40, 1.0, 0.55), "100077": (1.0, 0.50, 0.45)}


def unit(vector):
    return vector / np.linalg.norm(vector)


def render_mesh(mesh, camera, center, span, width, height):
    """Orthographic, flat-shaded rendering with per-pixel triangle depth."""
    coordinates = mesh.vertices @ camera
    xyz = np.array(coordinates)
    scale = min(width / span[0], height / span[1])
    xyz[:, :2] = (xyz[:, :2] - center) * (scale, -scale) + (width / 2, height / 2)
    depth = np.full((height, width), -np.inf)
    image = np.full((height, width, 3), 255, dtype=np.uint8)
    light = camera @ unit(np.array([-0.42, 0.62, 0.72]))
    shade = 0.38 + 0.62 * np.clip(mesh.face_normals @ light, 0, 1)
    colors = (shade[:, None] * [150, 185, 204]).astype(np.uint8)

    for triangle, color in zip(xyz[mesh.faces], colors):
        a, b, c = triangle
        lo = np.maximum(np.floor(triangle[:, :2].min(axis=0)).astype(int), 0)
        hi = np.minimum(np.ceil(triangle[:, :2].max(axis=0)).astype(int), (width, height))
        x0, y0 = lo
        x1, y1 = hi
        ab, ac = b - a, c - a
        det = ab[0] * ac[1] - ab[1] * ac[0]
        if abs(det) < 1e-12 or x1 <= x0 or y1 <= y0:
            continue
        y, x = np.ogrid[y0:y1, x0:x1]
        dx, dy = x + 0.5 - a[0], y + 0.5 - a[1]
        u = (dx * ac[1] - dy * ac[0]) / det
        v = (ab[0] * dy - ab[1] * dx) / det
        z = a[2] + u * ab[2] + v * ac[2]
        local_depth = depth[y0:y1, x0:x1]
        visible = (u >= 0) & (v >= 0) & (u + v <= 1) & (z > local_depth)
        local_depth[visible] = z[visible]
        image[y0:y1, x0:x1][visible] = color
    return image


def plot(root, output, ablation=False):
    if ablation:
        methods = ("full", "no-plane", "no-distance")
        titles = ("Reference mesh", "Full MoE", "Without tangent plane", "Without distance penalty")
        runs = {(mesh, variant): root / f"{mesh}-42-{variant}"
                for mesh in VIEWS for variant in methods}
    else:
        methods = ("vanilla", "moe", "compact")
        titles = ("Reference mesh", "Vanilla MLP", "Original MoE", "Compact MoE")
        rows = json.loads((root / "frozen_runs.json").read_text())
        runs = {(r["mesh_id"], r["model"]): root / r["directory"]
                for r in rows if r["init_seed"] == 42}
    fig, axes = plt.subplots(2, 4, figsize=(11.6, 4.6), gridspec_kw={"height_ratios": [0.65, 1.45]})
    fig.subplots_adjust(left=0.085, right=0.99, top=0.86, bottom=0.09, hspace=0.08, wspace=0.10)
    for ax, title in zip(axes[0], titles):
        ax.set_title(title, fontsize=12, pad=6)
    for index, (mesh_id, view) in enumerate(VIEWS.items()):
        reference, _, _ = normalize_mesh(load_mesh(f"data/test_cases/{mesh_id}.npz"))
        meshes = [reference] + [trimesh.load_mesh(runs[mesh_id, m] / "reconstructed_mesh.ply") for m in methods]
        forward = unit(np.array(view))
        right = unit(np.cross([0, 0, 1], forward))
        camera = np.column_stack([right, np.cross(forward, right), forward])
        # Share one frame per row and include all reconstructed geometry.
        xy = np.vstack([m.vertices for m in meshes]) @ camera[:, :2]
        center = (xy.max(axis=0) + xy.min(axis=0)) / 2
        span = np.ptp(xy, axis=0) * 1.10
        height = 296 if index == 0 else 636
        for ax, mesh in zip(axes[index], meshes):
            ax.imshow(render_mesh(mesh, camera, center, span, 680, height), interpolation="lanczos")
            ax.set_axis_off()
        axes[index, 0].text(-0.035, 0.5, mesh_id, transform=axes[index, 0].transAxes,
                             ha="right", va="center", fontsize=11, fontweight="bold")
    fig.text(0.085, 0.035, "Thingi10K  ·  Same view and scale within each row  ·  Training seed 42", fontsize=9)
    output.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output, dpi=200, facecolor="white")
    plt.close(fig)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--ablation", action="store_true", help="plot both geometry ablations")
    parser.add_argument("--root", type=Path, help="directory containing the fitted models")
    parser.add_argument("--output", type=Path, help="figure destination")
    args = parser.parse_args()
    root = args.root or Path("results/geometry_ablation" if args.ablation else "results/optimized_thingi")
    output = args.output or Path("reports/figures") / ("geometry_ablation.png" if args.ablation else "thingi_shapes.png")
    plot(root, output, args.ablation)
