"""Model-agnostic evaluation utilities. Any model with pred = model(x), x: [B, 3] -> [B, 1] works.

Predictions and targets are float32 tensors of shape [N, 1].
"""

import statistics
import time

import torch
import trimesh
from skimage.measure import marching_cubes


def predict_sdf(model, x, batch_size=4096):
    """Evaluate the model on points [N, 3] in chunks, without gradients. Returns a CPU tensor [N, 1]."""
    device = next(model.parameters()).device
    model.eval()
    with torch.no_grad():
        preds = [model(chunk.to(device)).cpu() for chunk in x.split(batch_size)]
    return torch.cat(preds)


def sdf_mae(pred, target):
    return (pred - target).abs().mean().item()


def sdf_rmse(pred, target):
    return (pred - target).pow(2).mean().sqrt().item()


def time_inference(model, x, batch_size=4096, num_warmup=2, num_repeats=10):
    """Median wall-clock time (ms) to evaluate all points in x, after warm-up runs."""
    device = next(model.parameters()).device

    def sync():
        if device.type == "cuda":
            torch.cuda.synchronize(device)

    for _ in range(num_warmup):
        predict_sdf(model, x, batch_size)
    times = []
    for _ in range(num_repeats):
        sync()
        start = time.perf_counter()
        predict_sdf(model, x, batch_size)
        sync()
        times.append(1000.0 * (time.perf_counter() - start))
    median = statistics.median(times)
    return {"inference_ms_median": median, "inference_ms_std": statistics.pstdev(times),
            "num_queries": len(x), "queries_per_second": len(x) / (median / 1000.0)}


def reconstruct_mesh(model, resolution=64, bounds=1.0, batch_size=65536):
    """Extract the zero level set with Marching Cubes on a resolution^3 grid in [-bounds, bounds]^3.

    Returns a trimesh.Trimesh, or None if the predicted field has no zero crossing
    (a failed reconstruction must not be reported as zero error).
    """
    coords = torch.linspace(-bounds, bounds, resolution)
    grid = torch.stack(torch.meshgrid(coords, coords, coords, indexing="ij"), dim=-1).reshape(-1, 3)  # [R^3, 3]
    volume = predict_sdf(model, grid, batch_size).reshape(resolution, resolution, resolution)
    if not (volume.min() < 0 < volume.max()):
        return None
    spacing = 2.0 * bounds / (resolution - 1)
    # skimage works on NumPy arrays. gradient_direction="descent" yields outward-facing triangles
    # for an inside-negative SDF (checked in tests: the reconstructed sphere has positive volume).
    verts, faces, _, _ = marching_cubes(volume.numpy(), level=0.0, spacing=(spacing,) * 3,
                                        gradient_direction="descent")
    return trimesh.Trimesh(vertices=verts - bounds, faces=faces)
