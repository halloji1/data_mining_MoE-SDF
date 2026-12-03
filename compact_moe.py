"""A per-shape SDF with a shared global MLP and local tangent-plane experts."""

import math

import torch
from torch import nn
from torch.nn import functional as F


class CompactMoESDF(nn.Module):
    """Evaluate the shared MLP once per query and mix low-rank local corrections.

    Gaussian distance weights combine the signed tangent planes, distance to
    the anchors, and a short learned vector per anchor. The global network sees
    those geometric features and supplies the coefficients of the correction.
    """

    def __init__(self, anchor_points, anchor_normals, hidden_dim=64, initial_sigma=0.25):
        super().__init__()
        points = torch.as_tensor(anchor_points, dtype=torch.float32).detach().clone()
        normals = torch.as_tensor(anchor_normals, dtype=torch.float32).detach().clone()
        if points.ndim != 2 or points.shape[1] != 3 or len(points) == 0:
            raise ValueError("anchor_points must have shape [K, 3] with K > 0")
        if normals.shape != points.shape or not torch.isfinite(points).all():
            raise ValueError("expected finite anchor points and one normal per anchor")
        if not torch.isfinite(normals).all() or (normals.norm(dim=1) < 1e-8).any():
            raise ValueError("anchor normals must be finite and nonzero")
        if hidden_dim < 1 or not math.isfinite(initial_sigma) or initial_sigma <= 0:
            raise ValueError("hidden_dim and initial_sigma must be positive")
        self.hidden_dim = int(hidden_dim)
        self.initial_sigma = float(initial_sigma)
        self.num_experts = len(points)
        normals = F.normalize(normals, dim=1)
        self.register_buffer("anchor_points", points)
        self.register_buffer("anchor_normals", normals)
        self.register_buffer("anchor_squared_norms", points.square().sum(dim=1))
        self.register_buffer("plane_offsets", (points * normals).sum(dim=1))

        self.log_sigma = nn.Parameter(torch.tensor(math.log(initial_sigma)))
        self.gate_bias = nn.Parameter(torch.zeros(self.num_experts))
        self.plane_scale = nn.Parameter(torch.tensor(0.25))
        rank = 8
        self.expert_values = nn.Parameter(torch.empty(self.num_experts, rank))
        nn.init.normal_(self.expert_values, std=0.02)

        # XYZ, two Fourier frequencies per axis, and three local geometry features.
        self.backbone = nn.Sequential(
            nn.Linear(18, hidden_dim), nn.Softplus(beta=50),
            nn.Linear(hidden_dim, hidden_dim), nn.Softplus(beta=50),
            nn.Linear(hidden_dim, hidden_dim), nn.Softplus(beta=50),
            nn.Linear(hidden_dim, rank + 1),
        )

    def forward(self, x):
        squared_dist = (x.square().sum(dim=1, keepdim=True) + self.anchor_squared_norms
                        - 2 * (x @ self.anchor_points.T)).clamp_min(0.0)
        sigma = self.log_sigma.exp().clamp_min(1e-3)
        weights = torch.softmax(self.gate_bias - squared_dist / (2 * sigma.square()), dim=1)
        planes = x @ self.anchor_normals.T - self.plane_offsets
        mean_plane = (weights * planes).sum(dim=1, keepdim=True)
        abs_plane = (weights * planes.abs()).sum(dim=1, keepdim=True)
        radius = ((weights * squared_dist).sum(dim=1, keepdim=True) + 1e-8).sqrt()
        phase = torch.cat((math.pi * x, (2 * math.pi) * x), dim=1)
        features = torch.cat((x, phase.sin(), phase.cos(), mean_plane, abs_plane, radius), dim=1)
        outputs = self.backbone(features)
        local_residual = (outputs[:, 1:] * (weights @ self.expert_values)).sum(dim=1, keepdim=True)
        return outputs[:, :1] + self.plane_scale * mean_plane + local_residual

    def checkpoint_kwargs(self):
        return {"hidden_dim": self.hidden_dim, "initial_sigma": self.initial_sigma}
