"""SDF prediction, surface reconstruction, shape metrics, and timing utilities."""

import statistics
import time

import numpy as np
import torch
import trimesh
from scipy.spatial import cKDTree
from skimage.measure import marching_cubes


def predict_sdf(model, x, batch_size=4096):
    """Evaluate the model on points [N, 3] in chunks, without gradients. Returns a CPU tensor [N, 1]."""
    parameter = next(model.parameters(), None)
    device = parameter.device if parameter is not None else x.device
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
    parameter = next(model.parameters(), None)
    device = parameter.device if parameter is not None else x.device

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


def time_cache_preprocessing(model):
    """Measure one-time expert-cache construction for models that expose it."""
    if getattr(model, "attention", None) != "linear" or not hasattr(model, "prepare_cache"):
        return None
    parameter = next(model.parameters(), None)
    device = parameter.device if parameter is not None else torch.device("cpu")
    if device.type == "cuda":
        torch.cuda.synchronize(device)
    model.clear_cache()
    started = time.perf_counter()
    model.prepare_cache()
    if device.type == "cuda":
        torch.cuda.synchronize(device)
    return 1000.0 * (time.perf_counter() - started)


def _sample_mesh_surface(mesh, num_points, seed=0):
    """Deterministically sample points and face normals proportional to triangle area."""
    rng = np.random.default_rng(seed)
    areas = np.asarray(mesh.area_faces, dtype=np.float64)
    if not len(areas) or not np.isfinite(areas).all() or areas.sum() <= 0:
        raise ValueError("mesh has no finite, positive-area faces")
    face_ids = rng.choice(len(areas), size=num_points, replace=True, p=areas / areas.sum())
    uv = rng.random((num_points, 2))
    reflected = uv.sum(axis=1) > 1.0
    uv[reflected] = 1.0 - uv[reflected]
    triangles = np.asarray(mesh.triangles)[face_ids]
    points = (triangles[:, 0] + uv[:, :1] * (triangles[:, 1] - triangles[:, 0])
              + uv[:, 1:] * (triangles[:, 2] - triangles[:, 0]))
    normals = np.asarray(mesh.face_normals)[face_ids]
    return points, normals


def surface_metrics(predicted_mesh, reference_points, reference_normals=None,
                    num_samples=10000, seed=0):
    """Symmetric Chamfer distances and oriented normal consistency.

    Chamfer values are reported as the sum of the two directional means, in
    normalized coordinate units (and squared units for ``chamfer_l2``).
    """
    if predicted_mesh is None or len(predicted_mesh.faces) == 0:
        return {"chamfer_l1": None, "chamfer_l2": None, "normal_consistency": None}
    predicted_points, predicted_normals = _sample_mesh_surface(predicted_mesh, num_samples, seed)
    reference_points = np.asarray(torch.as_tensor(reference_points).detach().cpu(), dtype=np.float64)
    if reference_points.ndim != 2 or reference_points.shape[1] != 3 or len(reference_points) == 0:
        raise ValueError("reference_points must be a non-empty [N, 3] array")
    pred_to_ref_distance, pred_to_ref_index = cKDTree(reference_points).query(predicted_points, k=1)
    ref_to_pred_distance, ref_to_pred_index = cKDTree(predicted_points).query(reference_points, k=1)
    result = {
        "chamfer_l1": float(pred_to_ref_distance.mean() + ref_to_pred_distance.mean()),
        "chamfer_l2": float(np.square(pred_to_ref_distance).mean()
                             + np.square(ref_to_pred_distance).mean()),
    }
    if reference_normals is None:
        result["normal_consistency"] = None
    else:
        reference_normals = np.asarray(torch.as_tensor(reference_normals).detach().cpu(), dtype=np.float64)
        reference_normals /= np.maximum(np.linalg.norm(reference_normals, axis=1, keepdims=True), 1e-12)
        predicted_normals /= np.maximum(np.linalg.norm(predicted_normals, axis=1, keepdims=True), 1e-12)
        pred_dot = np.einsum("ij,ij->i", predicted_normals, reference_normals[pred_to_ref_index])
        ref_dot = np.einsum("ij,ij->i", reference_normals, predicted_normals[ref_to_pred_index])
        result["normal_consistency"] = float(0.5 * (pred_dot.mean() + ref_dot.mean()))
    return result


def volumetric_iou(predicted_mesh, reference_mesh, bounds=1.2, resolution=40,
                   batch_size=8192):
    """Grid-based occupancy IoU; returns None for open or invalid surfaces."""
    meshes = (predicted_mesh, reference_mesh)
    if any(mesh is None or not mesh.is_watertight for mesh in meshes):
        return None
    coords = np.linspace(-bounds, bounds, resolution, dtype=np.float32)
    grid = np.stack(np.meshgrid(coords, coords, coords, indexing="ij"), axis=-1).reshape(-1, 3)
    occupancy = []
    try:
        for mesh in meshes:
            chunks = [mesh.contains(points) for points in np.array_split(grid, max(1, int(np.ceil(len(grid) / batch_size))))]
            occupancy.append(np.concatenate(chunks))
    except (ValueError, ModuleNotFoundError, ImportError, RuntimeError):
        return None
    union = np.logical_or(occupancy[0], occupancy[1]).sum()
    if union == 0:
        return None
    return float(np.logical_and(occupancy[0], occupancy[1]).sum() / union)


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
