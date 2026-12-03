"""Data preparation.

Every dataset is returned as a plain dictionary of float32 CPU torch tensors with
the same keys, so the pipeline does not care where the data came from:

    surface_points   [N_s, 3]  points on the surface
    surface_normals  [N_s, 3]  outward unit normals at those points
    train_x, val_x, test_x       [N, 3]  query points
    train_sdf, val_sdf, test_sdf [N, 1]  signed distances (inside < 0, surface = 0, outside > 0)
    bounds           float     queries lie in [-bounds, bounds]^3

Available datasets:
    prepare_sphere_data(config)            analytical sphere
    prepare_mesh_data(mesh_path, config)   one Thingi10K mesh stored as .npz
                                           (adds a "metadata" dict with normalisation parameters)

Randomness comes from torch.Generator objects. Each split (surface, train, val, test) gets
its own generator seeded from (seed, stream), so changing one split never changes the others.
NumPy is only used at library boundaries (np.load for NPZ files, trimesh for signed distances).
"""

import os

import numpy as np
import torch
import trimesh

STREAMS = {"surface": 0, "train": 1, "val": 2, "test": 3, "surface_eval": 4}


def make_generator(seed, stream):
    """Deterministic torch.Generator for one data split."""
    return torch.Generator().manual_seed(1000 * seed + STREAMS[stream])


# ---------------------------------------------------------------------------------------------
# Synthetic sphere
# ---------------------------------------------------------------------------------------------

def sphere_sdf(x, radius):
    """Analytical sphere SDF f(x) = ||x||_2 - R. x: [N, 3] -> [N, 1]."""
    return x.norm(dim=-1, keepdim=True) - radius


def sample_sphere_surface(num_points, radius, generator):
    """Uniform points on the sphere; the outward normal is the unit direction."""
    directions = torch.randn(num_points, 3, generator=generator)
    normals = directions / directions.norm(dim=-1, keepdim=True)                 # [N, 3]
    return radius * normals, normals


def sample_sphere_queries(num_points, radius, generator, near_surface_ratio=0.7,
                          noise_scales=(0.01, 0.05), bounds=1.0):
    """Mix of near-surface queries (surface + Gaussian noise) and uniform queries in the box."""
    num_near = int(near_surface_ratio * num_points)
    surface, _ = sample_sphere_surface(num_near, radius, generator)
    scale_index = torch.randint(len(noise_scales), (num_near, 1), generator=generator)
    scales = torch.tensor(noise_scales)[scale_index]                             # [N_near, 1], one scale per point
    near = surface + scales * torch.randn(num_near, 3, generator=generator)
    uniform = (2 * torch.rand(num_points - num_near, 3, generator=generator) - 1) * bounds
    x = torch.cat([near, uniform]).clamp(-bounds, bounds)
    return x, sphere_sdf(x, radius)


def prepare_sphere_data(config):
    """Synthetic sphere dataset. Train / val / test use independent random streams."""
    radius = config.get("radius", 0.5)
    bounds = config.get("bounds", 1.0)
    seed = config["seed"]

    surface_points, surface_normals = sample_sphere_surface(
        config.get("num_surface_points", 5000), radius, make_generator(seed, "surface"))
    eval_surface_points, eval_surface_normals = sample_sphere_surface(
        config.get("num_eval_surface_points", 5000), radius, make_generator(seed, "surface_eval"))
    data = {"surface_points": surface_points, "surface_normals": surface_normals,
            "eval_surface_points": eval_surface_points,
            "eval_surface_normals": eval_surface_normals,
            "bounds": bounds, "metadata": {"dataset": "sphere", "radius": radius}}
    for split, default_size in [("train", 20000), ("val", 2000), ("test", 5000)]:
        x, sdf = sample_sphere_queries(
            config.get(f"num_{split}_points", default_size), radius,
            make_generator(seed, split),
            near_surface_ratio=config.get("near_surface_ratio", 0.7),
            noise_scales=config.get("noise_scales", (0.01, 0.05)), bounds=bounds)
        data[f"{split}_x"], data[f"{split}_sdf"] = x, sdf
    return data


# ---------------------------------------------------------------------------------------------
# Real meshes stored as NPZ (Thingi10K samples: arrays "vertices" [V, 3] float, "facets" [F, 3] int)
# ---------------------------------------------------------------------------------------------

VERTEX_KEY, FACE_KEY = "vertices", "facets"


def load_mesh(mesh_path):
    """Load an NPZ mesh, check array shapes / values, and return a validated trimesh.Trimesh.

    The mesh is built with process=False so that no vertices are merged and no faces are
    removed or reoriented: invalid inputs are reported (ValueError), never silently repaired.
    """
    with np.load(mesh_path, allow_pickle=False) as arrays:
        missing = {VERTEX_KEY, FACE_KEY} - set(arrays.files)
        if missing:
            raise ValueError(f"{mesh_path}: missing arrays {sorted(missing)}; found {arrays.files}")
        vertices, faces = arrays[VERTEX_KEY], arrays[FACE_KEY]

    if vertices.ndim != 2 or vertices.shape[1] != 3 or len(vertices) == 0:
        raise ValueError(f"{mesh_path}: vertices must have shape [V, 3], got {vertices.shape}")
    if faces.ndim != 2 or faces.shape[1] != 3 or len(faces) == 0:
        raise ValueError(f"{mesh_path}: faces must have shape [F, 3], got {faces.shape}")
    if not np.issubdtype(faces.dtype, np.integer):
        raise ValueError(f"{mesh_path}: faces must be integer indices, got {faces.dtype}")
    if not np.isfinite(vertices).all():
        raise ValueError(f"{mesh_path}: vertices contain NaN or Inf")
    if faces.min() < 0 or faces.max() >= len(vertices):
        raise ValueError(f"{mesh_path}: face indices outside [0, {len(vertices) - 1}]")

    mesh = trimesh.Trimesh(vertices=vertices.astype(np.float64), faces=faces.astype(np.int64), process=False)
    validate_mesh(mesh, mesh_path)
    return mesh


def validate_mesh(mesh, name="mesh"):
    """Signed distances need a closed, consistently oriented surface with positive volume
    (positive volume <=> face normals point outward)."""
    problems = []
    if not mesh.is_watertight:
        problems.append("not watertight")
    if not mesh.is_winding_consistent:
        problems.append("inconsistent face winding")
    if not (np.isfinite(mesh.volume) and mesh.volume > 0):
        problems.append(f"invalid enclosed volume ({mesh.volume:.4g})")
    if problems:
        raise ValueError(f"{name}: unsuitable for signed distances: {', '.join(problems)}")


def normalize_mesh(mesh):
    """x_normalized = (x - c) / s, with c the bounding-box center and s half the longest side.

    The result fits in [-1, 1]^3 with the aspect ratio preserved. Returns (mesh, center, scale)
    with center a float64 [3] tensor and scale a float; original coordinates are x = s * x_normalized + c.
    """
    center = mesh.bounds.mean(axis=0)              # bounds: [2, 3] (min corner, max corner)
    scale = float(mesh.extents.max() / 2.0)
    normalized = trimesh.Trimesh(vertices=(mesh.vertices - center) / scale, faces=mesh.faces, process=False)
    return normalized, torch.tensor(center), scale


def sample_surface(mesh, num_points, generator=None):
    """Area-weighted surface samples and the outward normal of the triangle each lies on.

    Returns surface_points [N, 3], surface_normals [N, 3] (unit length), float32 tensors.
    """
    triangles = torch.tensor(mesh.triangles, dtype=torch.float32)           # [F, 3 corners, 3]
    face_normals = torch.tensor(mesh.face_normals, dtype=torch.float32)     # [F, 3]
    areas = torch.tensor(mesh.area_faces, dtype=torch.float64)              # [F]
    # Pick a triangle with probability proportional to its area.
    face_index = torch.multinomial(areas, num_points, replacement=True, generator=generator)  # [N]
    # Uniform point in the chosen triangle: barycentric (u, v) in the unit square, reflected
    # back into the lower triangle u + v <= 1.
    uv = torch.rand(num_points, 2, generator=generator)
    flip = uv.sum(dim=1) > 1
    uv[flip] = 1 - uv[flip]
    a, b, c = triangles[face_index].unbind(dim=1)                           # corners, each [N, 3]
    points = a + uv[:, :1] * (b - a) + uv[:, 1:] * (c - a)
    return points, face_normals[face_index]


def sample_query_points(mesh, num_points, config, generator=None):
    """Near-surface points p + eps, eps ~ N(0, noise_std^2 I), plus uniform points in
    [-query_bound, query_bound]^3. Returns x [N, 3] (near-surface points first)."""
    bound = config.get("query_bound", 1.2)
    num_near = int(config.get("near_surface_ratio", 0.5) * num_points)
    surface, _ = sample_surface(mesh, num_near, generator)
    near = surface + config.get("noise_std", 0.02) * torch.randn(num_near, 3, generator=generator)
    uniform = (2 * torch.rand(num_points - num_near, 3, generator=generator) - 1) * bound
    return torch.cat([near, uniform])


def compute_sdf(mesh, query_points, batch_size=4096):
    """Exact signed distance to the triangle mesh, inside negative. query_points [N, 3] -> sdf [N, 1].

    trimesh works on NumPy arrays, so each batch is converted at the boundary.
    trimesh.proximity.signed_distance is positive inside, so its output is negated.
    """
    sdf = [-trimesh.proximity.signed_distance(mesh, chunk.numpy())
           for chunk in torch.as_tensor(query_points).split(batch_size)]
    return torch.tensor(np.concatenate(sdf), dtype=torch.float32).unsqueeze(-1)


def prepare_mesh_data(mesh_path, config, query_splits=("train", "val", "test")):
    """Per-shape dataset for one NPZ mesh, in the same dictionary format as prepare_sphere_data."""
    mesh = load_mesh(mesh_path)                               # load + validate
    mesh, center, scale = normalize_mesh(mesh)                # all later steps use [-1, 1]^3 coordinates
    seed = config["seed"]

    surface_points, surface_normals = sample_surface(
        mesh, config.get("num_surface_points", 4096), make_generator(seed, "surface"))
    eval_surface_points, eval_surface_normals = sample_surface(
        mesh, config.get("num_eval_surface_points", 5000), make_generator(seed, "surface_eval"))
    data = {"surface_points": surface_points, "surface_normals": surface_normals,
            "eval_surface_points": eval_surface_points,
            "eval_surface_normals": eval_surface_normals,
            "bounds": config.get("query_bound", 1.2)}
    for split in query_splits:
        x = sample_query_points(mesh, config.get(f"num_{split}_points", 5000), config, make_generator(seed, split))
        data[f"{split}_x"] = x
        data[f"{split}_sdf"] = compute_sdf(mesh, x, config.get("sdf_batch_size", 4096))
    data["metadata"] = {
        "dataset": "mesh",
        "mesh_path": mesh_path,
        "mesh_id": os.path.splitext(os.path.basename(mesh_path))[0],
        "center": center,
        "scale": scale,
        "num_vertices": len(mesh.vertices),
        "num_faces": len(mesh.faces),
        "num_bodies": int(mesh.body_count),
    }
    return data
