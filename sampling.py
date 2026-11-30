"""Expert anchor sampling.

Sampling functions return indices into the original point cloud, so selected
points and normals stay aligned: p = points[idx], n = normals[idx].
FPS, K-means and curvature-aware sampling will be added here later.
"""

import torch


def random_sampling(points, k, seed):
    """K distinct indices chosen uniformly at random. points: [N, 3] -> idx: [K] (int64 tensor)."""
    generator = torch.Generator().manual_seed(seed)
    return torch.randperm(len(points), generator=generator)[:k]
