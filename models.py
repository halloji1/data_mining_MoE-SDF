"""SDF models used in the project.

All models implement ``model(x) -> [B, 1]`` for query coordinates ``x: [B, 3]``.
Expert-based models are fitted per shape: pass sampled surface anchors and their
outward unit normals when constructing the model.
"""

import math

import torch
import torch.nn as nn
import torch.nn.functional as F

from compact_moe import CompactMoESDF


def _mlp(input_dim, output_dim, hidden_dim, hidden_layers, softplus_beta=50.0):
    layers = []
    width = input_dim
    for _ in range(hidden_layers):
        layers.extend((nn.Linear(width, hidden_dim), nn.Softplus(beta=softplus_beta)))
        width = hidden_dim
    layers.append(nn.Linear(width, output_dim))
    return nn.Sequential(*layers)


def _inverse_softplus(value):
    return math.log(math.expm1(value))


def _orthogonal_projection(input_dim, num_features, seed):
    """Gaussian-marginal projection vectors arranged in orthogonal blocks."""
    generator = torch.Generator().manual_seed(int(seed))
    blocks = []
    remaining = num_features
    while remaining > 0:
        gaussian = torch.randn(input_dim, input_dim, generator=generator)
        orthogonal, triangular = torch.linalg.qr(gaussian)
        signs = torch.sign(torch.diagonal(triangular)).clamp(min=-1.0, max=1.0)
        signs[signs == 0] = 1.0
        orthogonal = orthogonal * signs.unsqueeze(0)
        count = min(input_dim, remaining)
        radii = torch.randn(input_dim, input_dim, generator=generator).norm(dim=0)[:count]
        blocks.append(orthogonal[:, :count] * radii.unsqueeze(0))
        remaining -= count
    return torch.cat(blocks, dim=1)


class VanillaSDF(nn.Module):
    """Global MLP baseline: ``f(x) = MLP(x)``."""

    def __init__(self, hidden_dim=128, num_layers=4, softplus_beta=100.0):
        super().__init__()
        if num_layers < 2:
            raise ValueError("num_layers must be at least 2")
        self.hidden_dim = int(hidden_dim)
        self.num_layers = int(num_layers)
        self.softplus_beta = float(softplus_beta)
        dims = [3] + [hidden_dim] * (num_layers - 1) + [1]
        layers = []
        for i in range(num_layers):
            layers.append(nn.Linear(dims[i], dims[i + 1]))
            if i < num_layers - 1:
                layers.append(nn.Softplus(beta=softplus_beta))
        self.mlp = nn.Sequential(*layers)

    def forward(self, x):
        return self.mlp(x)


class _ExpertSDFBase(nn.Module):
    """Common anchors, expert embeddings, query keys, and exact attention."""

    def __init__(self, anchor_points, anchor_normals, embedding_dim=16,
                 query_dim=32, query_hidden_dim=64, initial_sigma=0.35,
                 initial_temperature=1.0, distance_modulation=True):
        super().__init__()
        anchors = torch.as_tensor(anchor_points, dtype=torch.float32)
        normals = torch.as_tensor(anchor_normals, dtype=torch.float32)
        if anchors.ndim != 2 or anchors.shape[-1] != 3 or len(anchors) == 0:
            raise ValueError("anchor_points must be a non-empty [K, 3] tensor")
        if normals.shape != anchors.shape:
            raise ValueError("anchor_normals must have the same [K, 3] shape as anchor_points")
        if not torch.isfinite(anchors).all() or not torch.isfinite(normals).all():
            raise ValueError("anchors and normals must be finite")
        normal_lengths = normals.norm(dim=-1, keepdim=True).clamp_min(1e-8)
        normals = normals / normal_lengths
        self.register_buffer("anchor_points", anchors.detach().clone())
        self.register_buffer("anchor_normals", normals.detach().clone())
        self.num_experts = len(anchors)
        self.embedding_dim = int(embedding_dim)
        self.query_dim = int(query_dim)
        self.query_net = _mlp(3, query_dim, query_hidden_dim, 2)
        self.expert_embeddings = nn.Parameter(torch.empty(self.num_experts, embedding_dim))
        self.expert_keys = nn.Parameter(torch.empty(self.num_experts, query_dim))
        nn.init.normal_(self.expert_embeddings, std=0.02)
        nn.init.normal_(self.expert_keys, std=0.02)
        self.raw_sigma = nn.Parameter(torch.tensor(_inverse_softplus(initial_sigma)))
        self.raw_temperature = nn.Parameter(torch.tensor(_inverse_softplus(initial_temperature)))
        self.distance_modulation = bool(distance_modulation)

    @property
    def sigma(self):
        return F.softplus(self.raw_sigma).clamp_min(1e-4)

    @property
    def temperature(self):
        return F.softplus(self.raw_temperature).clamp_min(1e-4)

    def attention_logits(self, x):
        query = F.normalize(self.query_net(x), dim=-1, eps=1e-8)
        keys = F.normalize(self.expert_keys, dim=-1, eps=1e-8)
        logits = query @ keys.transpose(0, 1) / self.temperature
        if self.distance_modulation:
            distance_sq = (x[:, None, :] - self.anchor_points[None, :, :]).square().sum(dim=-1)
            logits = logits - distance_sq / (2.0 * self.sigma.square())
        return logits


class MoESDF(_ExpertSDFBase):
    """Geometry-aware MoE-SDF with context-conditioned shared residual experts.

    Each expert predicts a residual from local coordinates, its surface normal,
    and a learned embedding. A first-order tangent-plane SDF prior is added before
    distance-modulated softmax attention aggregates the experts.
    """

    def __init__(self, anchor_points, anchor_normals, hidden_dim=64,
                 embedding_dim=16, query_dim=32, initial_sigma=0.35,
                 initial_temperature=1.0, expert_chunk_size=64,
                 distance_modulation=True, use_geometry=True):
        super().__init__(anchor_points, anchor_normals, embedding_dim, query_dim,
                         max(hidden_dim, 32), initial_sigma, initial_temperature,
                         distance_modulation)
        self.residual_net = _mlp(6 + embedding_dim, 1, hidden_dim, 2)
        self.expert_chunk_size = max(1, int(expert_chunk_size))
        self.use_geometry = bool(use_geometry)
        self.hidden_dim = int(hidden_dim)

    def forward(self, x):
        weights = torch.softmax(self.attention_logits(x), dim=-1)
        residual_parts = []
        for start in range(0, self.num_experts, self.expert_chunk_size):
            end = min(start + self.expert_chunk_size, self.num_experts)
            local = x[:, None, :] - self.anchor_points[None, start:end, :]
            normals = self.anchor_normals[None, start:end, :].expand(len(x), -1, -1)
            embeddings = self.expert_embeddings[None, start:end, :].expand(len(x), -1, -1)
            features = torch.cat((local, normals, embeddings), dim=-1)
            residual = self.residual_net(features.reshape(-1, features.shape[-1]))
            residual_parts.append(residual.reshape(len(x), end - start))
        residual = torch.cat(residual_parts, dim=1)
        if self.use_geometry:
            geometric = ((x[:, None, :] - self.anchor_points[None, :, :])
                         * self.anchor_normals[None, :, :]).sum(dim=-1)
        else:
            geometric = torch.zeros_like(residual)
        return (weights * (residual + geometric)).sum(dim=-1, keepdim=True)


class SeparableMoESDF(_ExpertSDFBase):
    """Separable expert control with either exact or kernelized softmax attention.

    The residual has the form ``h(x)^T v_j``. It is intentionally shared by the
    exact-softmax and linear-attention models so their difference isolates the
    attention approximation.
    """

    def __init__(self, anchor_points, anchor_normals, hidden_dim=64,
                 embedding_dim=16, query_dim=32, initial_sigma=0.35,
                 initial_temperature=1.0, attention="exact", num_features=64,
                 random_seed=0, distance_modulation=True, use_geometry=True):
        super().__init__(anchor_points, anchor_normals, embedding_dim, query_dim,
                         max(hidden_dim, 32), initial_sigma, initial_temperature,
                         distance_modulation)
        if attention not in {"exact", "linear"}:
            raise ValueError("attention must be 'exact' or 'linear'")
        self.attention = attention
        self.num_features = int(num_features)
        self.use_geometry = bool(use_geometry)
        self.hidden_dim = int(hidden_dim)
        self.random_seed = int(random_seed)
        self.query_value_net = _mlp(3, hidden_dim, hidden_dim, 2)
        self.expert_value_net = _mlp(6 + embedding_dim, hidden_dim, hidden_dim, 2)
        if attention == "linear":
            if self.num_features < 4:
                raise ValueError("num_features must be at least 4")
            projection = _orthogonal_projection(query_dim + 3, self.num_features, random_seed)
            self.register_buffer("feature_projection", projection)
            self._linear_cache = None

    def train(self, mode=True):
        if mode:
            self.clear_cache()
        return super().train(mode)

    def _apply(self, fn, *args, **kwargs):
        # Cached tensors are derived values and do not move with registered buffers.
        self.clear_cache()
        return super()._apply(fn, *args, **kwargs)

    def _load_from_state_dict(self, *args, **kwargs):
        self.clear_cache()
        return super()._load_from_state_dict(*args, **kwargs)

    def clear_cache(self):
        if hasattr(self, "_linear_cache"):
            self._linear_cache = None

    def prepare_cache(self):
        """Precompute fixed expert terms for inference; a no-op for exact attention."""
        if self.attention != "linear":
            return None
        with torch.no_grad():
            self._linear_cache = self._build_linear_cache()
        return self._linear_cache

    def expert_values(self):
        context = torch.cat((self.anchor_points, self.anchor_normals,
                             self.expert_embeddings), dim=-1)
        return self.expert_value_net(context)

    def _exact_forward(self, x):
        weights = torch.softmax(self.attention_logits(x), dim=-1)
        query_values = self.query_value_net(x)
        residual = query_values @ self.expert_values().transpose(0, 1)
        if self.use_geometry:
            geometric = ((x[:, None, :] - self.anchor_points[None, :, :])
                         * self.anchor_normals[None, :, :]).sum(dim=-1)
        else:
            geometric = torch.zeros_like(residual)
        return (weights * (residual + geometric)).sum(dim=-1, keepdim=True)

    def exact_attention_forward(self, x):
        """Evaluate exact softmax attention with the current separable parameters."""
        return self._exact_forward(x)

    def _rbf_features(self, z):
        """Positive random features whose inner product estimates an RBF kernel."""
        projected = z @ self.feature_projection
        return torch.exp(projected - z.square().sum(dim=-1, keepdim=True)) \
            / math.sqrt(self.num_features)

    def _build_linear_cache(self):
        temperature_scale = self.temperature.sqrt()
        sigma = self.sigma
        normalized_keys = F.normalize(self.expert_keys, dim=-1, eps=1e-8)
        key_input = torch.cat((normalized_keys / temperature_scale,
                               self.anchor_points / sigma), dim=-1)
        key_features = self._rbf_features(key_input)
        weighted_features = key_features
        values = self.expert_values()
        denominator_cache = weighted_features.sum(dim=0, keepdim=True).transpose(0, 1)
        value_cache = weighted_features.transpose(0, 1) @ values
        if self.use_geometry:
            normal_cache = weighted_features.transpose(0, 1) @ self.anchor_normals
            point_normal = (self.anchor_points * self.anchor_normals).sum(dim=-1, keepdim=True)
            point_normal_cache = weighted_features.transpose(0, 1) @ point_normal
        else:
            normal_cache = None
            point_normal_cache = None
        return denominator_cache, value_cache, normal_cache, point_normal_cache

    def _linear_forward(self, x):
        query = F.normalize(self.query_net(x), dim=-1, eps=1e-8)
        query_input = torch.cat((query / self.temperature.sqrt(), x / self.sigma), dim=-1)
        query_features = self._rbf_features(query_input)
        use_saved_cache = not self.training and not torch.is_grad_enabled()
        if use_saved_cache and self._linear_cache is not None:
            denominator_cache, value_cache, normal_cache, point_normal_cache = self._linear_cache
        else:
            denominator_cache, value_cache, normal_cache, point_normal_cache = self._build_linear_cache()
            if use_saved_cache:
                self._linear_cache = (denominator_cache, value_cache, normal_cache, point_normal_cache)
        denominator = query_features @ denominator_cache
        query_values = self.query_value_net(x)
        residual_numerator = ((query_features @ value_cache) * query_values).sum(dim=-1, keepdim=True)
        numerator = residual_numerator
        if self.use_geometry:
            weighted_normals = query_features @ normal_cache
            weighted_point_normal = query_features @ point_normal_cache
            geometric_numerator = (x * weighted_normals).sum(dim=-1, keepdim=True) - weighted_point_normal
            numerator = numerator + geometric_numerator
        return numerator / denominator.clamp_min(1e-8)

    def forward(self, x):
        if self.attention == "linear":
            return self._linear_forward(x)
        return self._exact_forward(x)


class ExactSeparableMoESDF(SeparableMoESDF):
    """Exact softmax attention control for the separable residual architecture."""

    def __init__(self, *args, **kwargs):
        kwargs["attention"] = "exact"
        super().__init__(*args, **kwargs)


class LinearAttentionMoESDF(SeparableMoESDF):
    """Separable MoE-SDF with random-feature softmax-kernel linear attention.

    Expert terms are cached in ``eval()`` mode, making query evaluation O(1) in
    the number of experts for fixed feature dimensions. Training and cache-build
    preprocessing remain O(K); the approximation is measured against the exact
    separable control in experiments.
    """

    def __init__(self, *args, **kwargs):
        kwargs["attention"] = "linear"
        super().__init__(*args, **kwargs)


def model_spec(model):
    """Return constructor metadata for a self-contained inference checkpoint."""
    if isinstance(model, CompactMoESDF):
        return "CompactMoESDF", model.checkpoint_kwargs()
    if isinstance(model, LinearAttentionMoESDF):
        model_type = "LinearAttentionMoESDF"
    elif isinstance(model, ExactSeparableMoESDF):
        model_type = "ExactSeparableMoESDF"
    elif isinstance(model, MoESDF):
        model_type = "MoESDF"
    elif isinstance(model, VanillaSDF):
        model_type = "VanillaSDF"
        return model_type, {"hidden_dim": model.hidden_dim, "num_layers": model.num_layers,
                            "softplus_beta": model.softplus_beta}
    else:
        raise TypeError(f"unsupported model type: {type(model).__name__}")

    kwargs = {
        "embedding_dim": model.embedding_dim,
        "query_dim": model.query_dim,
        "initial_sigma": 0.35,
        "initial_temperature": 1.0,
        "distance_modulation": model.distance_modulation,
        "use_geometry": model.use_geometry,
        "hidden_dim": model.hidden_dim,
    }
    if model_type == "MoESDF":
        kwargs["expert_chunk_size"] = model.expert_chunk_size
    else:
        kwargs["num_features"] = model.num_features
        kwargs["random_seed"] = model.random_seed
    return model_type, kwargs


def load_model_checkpoint(path, map_location="cpu"):
    """Rebuild and load a saved model without needing the original dataset."""
    checkpoint = torch.load(path, map_location=map_location, weights_only=True)
    state = checkpoint["state_dict"]
    model_type = checkpoint["model_type"]
    kwargs = checkpoint["model_kwargs"]
    if model_type == "VanillaSDF":
        model = VanillaSDF(**kwargs)
    else:
        anchors = state["anchor_points"]
        normals = state["anchor_normals"]
        constructor = {"MoESDF": MoESDF, "CompactMoESDF": CompactMoESDF,
                       "ExactSeparableMoESDF": ExactSeparableMoESDF,
                       "LinearAttentionMoESDF": LinearAttentionMoESDF}.get(model_type)
        if constructor is None:
            raise ValueError(f"unknown saved model type: {model_type}")
        model = constructor(anchors, normals, **kwargs)
    model.load_state_dict(state)
    return model
