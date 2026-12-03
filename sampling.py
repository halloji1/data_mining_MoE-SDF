"""Deterministic surface-anchor sampling for expert initialization."""

import torch


def _validate(points, k):
    points = torch.as_tensor(points, dtype=torch.float32).detach().cpu()
    if points.ndim != 2 or points.shape[1] != 3 or len(points) == 0:
        raise ValueError("points must be a non-empty [N, 3] tensor")
    if not 1 <= int(k) <= len(points):
        raise ValueError(f"k must be between 1 and the number of points ({len(points)})")
    if not torch.isfinite(points).all():
        raise ValueError("points must be finite")
    return points, int(k)


def random_sampling(points, k, seed=0):
    """Uniformly select K distinct indices with a local seeded generator."""
    points, k = _validate(points, k)
    generator = torch.Generator().manual_seed(int(seed))
    return torch.randperm(len(points), generator=generator)[:k]


def farthest_point_sampling(points, k, seed=0):
    """Greedy Euclidean coverage (FPS), returning unique indices into ``points``.

    The first point is seeded uniformly at random. Each later point maximizes
    its distance to the nearest selected point. Complexity is O(NK), with O(N)
    working memory.
    """
    points, k = _validate(points, k)
    generator = torch.Generator().manual_seed(int(seed))
    first = int(torch.randint(len(points), (1,), generator=generator).item())
    selected = torch.empty(k, dtype=torch.long)
    selected[0] = first
    min_distance_sq = (points - points[first]).square().sum(dim=-1)
    min_distance_sq[first] = -1
    for i in range(1, k):
        next_index = int(min_distance_sq.argmax().item())
        selected[i] = next_index
        distance_sq = (points - points[next_index]).square().sum(dim=-1)
        min_distance_sq = torch.minimum(min_distance_sq, distance_sq)
        min_distance_sq[selected[:i + 1]] = -1
    return selected


def kmeans_sampling(points, k, seed=0, iterations=25):
    """Cluster surface points and select the nearest unique point to each center."""
    points, k = _validate(points, k)
    centers = points[random_sampling(points, k, seed)].clone()
    for _ in range(max(1, int(iterations))):
        distances = torch.cdist(points, centers)
        labels = distances.argmin(dim=1)
        counts = torch.bincount(labels, minlength=k)
        sums = torch.zeros_like(centers)
        sums.index_add_(0, labels, points)
        nonempty = counts > 0
        centers[nonempty] = sums[nonempty] / counts[nonempty, None]

    distances = torch.cdist(centers, points)
    selected = []
    used = set()
    for row in distances:
        for index in row.argsort().tolist():
            if index not in used:
                selected.append(index)
                used.add(index)
                break
    if len(selected) != k:
        raise RuntimeError("k-means sampling could not produce K unique surface points")
    return torch.tensor(selected, dtype=torch.long)


def curvature_scores(points, normals, neighbors=16, chunk_size=256):
    """Estimate local normal variation as a mesh-free curvature proxy.

    For each point this returns ``1 - ||mean(neighbour normals)||``. The score
    is zero on a locally planar patch and rises near sharp changes in surface
    orientation. It is an approximation, not a principal-curvature estimate.
    Pairwise distances are computed in chunks to bound peak memory.
    """
    points, _ = _validate(points, len(points))
    normals = torch.as_tensor(normals, dtype=torch.float32).detach().cpu()
    if normals.shape != points.shape:
        raise ValueError("normals must have the same [N, 3] shape as points")
    normals = torch.nn.functional.normalize(normals, dim=-1, eps=1e-8)
    if len(points) == 1:
        return torch.zeros(1)
    k = min(max(1, int(neighbors)), len(points) - 1)
    scores = torch.empty(len(points), dtype=torch.float32)
    for start in range(0, len(points), max(1, int(chunk_size))):
        end = min(start + max(1, int(chunk_size)), len(points))
        nearest = torch.cdist(points[start:end], points).topk(k + 1, largest=False).indices[:, 1:]
        mean_normal = normals[nearest].mean(dim=1)
        scores[start:end] = 1.0 - mean_normal.norm(dim=-1).clamp(max=1.0)
    return scores.clamp_min(0.0)


def curvature_aware_sampling(points, normals, k, seed=0, neighbors=16,
                              curvature_weight=0.25, chunk_size=256):
    """Coverage sampling with a bonus for high local normal variation."""
    points, k = _validate(points, k)
    normals = torch.as_tensor(normals, dtype=torch.float32).detach().cpu()
    if normals.shape != points.shape:
        raise ValueError("normals must have the same [N, 3] shape as points")
    if k == 1:
        return curvature_scores(points, normals, neighbors, chunk_size).argmax().reshape(1)

    curvature = curvature_scores(points, normals, neighbors, chunk_size)
    curvature = curvature / curvature.max().clamp_min(1e-8)
    first = int(curvature.argmax().item())
    selected = torch.empty(k, dtype=torch.long)
    selected[0] = first
    min_distance_sq = (points - points[first]).square().sum(dim=-1)
    max_distance = min_distance_sq.max().clamp_min(1e-8)
    min_distance_sq[first] = -1
    for i in range(1, k):
        coverage = min_distance_sq.clamp_min(0.0) / max_distance
        score = coverage + float(curvature_weight) * curvature
        score[selected[:i]] = -1
        next_index = int(score.argmax().item())
        selected[i] = next_index
        distance_sq = (points - points[next_index]).square().sum(dim=-1)
        min_distance_sq = torch.minimum(min_distance_sq, distance_sq)
        min_distance_sq[selected[:i + 1]] = -1
    return selected


SAMPLERS = {
    "random": random_sampling,
    "fps": farthest_point_sampling,
    "kmeans": kmeans_sampling,
    "curvature": curvature_aware_sampling,
}


def sample_experts(points, normals, k, method="random", seed=0, **kwargs):
    """Return ``(anchor_points, anchor_normals, indices)`` for a named sampler."""
    if method not in SAMPLERS:
        raise ValueError(f"unknown sampler {method!r}; choose from {sorted(SAMPLERS)}")
    points_cpu, k = _validate(points, k)
    normals_cpu = torch.as_tensor(normals, dtype=torch.float32).detach().cpu()
    if normals_cpu.shape != points_cpu.shape:
        raise ValueError("normals must have the same [N, 3] shape as points")
    if method == "curvature":
        indices = SAMPLERS[method](points_cpu, normals_cpu, k, seed=seed, **kwargs)
    else:
        indices = SAMPLERS[method](points_cpu, k, seed=seed, **kwargs)
    return points_cpu[indices], normals_cpu[indices], indices
