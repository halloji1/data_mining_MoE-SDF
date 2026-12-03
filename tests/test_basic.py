"""Lightweight CPU tests on the synthetic sphere and NPZ meshes. Run with:  python -m pytest tests"""

import json
import os
import sys

import numpy as np
import pytest
import torch
import trimesh

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

from data import (compute_sdf, load_mesh, normalize_mesh, prepare_mesh_data,  # noqa: E402
                  prepare_sphere_data, sample_query_points, sample_surface, sphere_sdf)
from metrics import reconstruct_mesh  # noqa: E402
from models import LinearAttentionMoESDF, MoESDF, VanillaSDF  # noqa: E402
from pipeline import run_pipeline, train_model  # noqa: E402
from sampling import random_sampling  # noqa: E402

SMALL = {"seed": 0, "device": "cpu", "epochs": 2, "batch_size": 256, "lr": 1e-3,
         "num_surface_points": 500, "num_train_points": 1000, "num_val_points": 200,
         "num_test_points": 200, "grid_resolution": 24}


def assert_close(actual, expected, atol):
    torch.testing.assert_close(actual, torch.as_tensor(expected, dtype=actual.dtype).expand_as(actual),
                               atol=atol, rtol=0)


def assert_float32_tensors(data):
    for key in ["surface_points", "surface_normals", "train_x", "train_sdf", "val_x", "val_sdf",
                "test_x", "test_sdf"]:
        assert isinstance(data[key], torch.Tensor) and data[key].dtype == torch.float32, key
        assert data[key].device.type == "cpu", key


# ---------------------------------------------------------------------------------------------
# Synthetic sphere
# ---------------------------------------------------------------------------------------------

def test_sphere_sdf_values_and_signs():
    R = 0.5
    points = torch.tensor([[0.0, 0.0, 0.0], [0.5, 0.0, 0.0], [0.0, 0.9, 0.0]])
    assert_close(sphere_sdf(points, R), [[-0.5], [0.0], [0.4]], atol=1e-6)  # inside < 0 < outside

    data = prepare_sphere_data(SMALL)
    assert_float32_tensors(data)
    assert_close(data["surface_points"].norm(dim=1), R, atol=1e-6)
    assert_close(data["surface_normals"].norm(dim=1), 1.0, atol=1e-6)
    assert_close(data["surface_normals"] * R, data["surface_points"], atol=1e-6)  # outward
    for split in ["train", "val", "test"]:
        x, sdf = data[f"{split}_x"], data[f"{split}_sdf"]
        assert x.shape == (SMALL[f"num_{split}_points"], 3) and sdf.shape == (len(x), 1)
        assert_close(sdf, x.norm(dim=1, keepdim=True) - R, atol=1e-6)
        assert (sdf < 0).any() and (sdf > 0).any()


def test_splits_are_deterministic_and_distinct():
    a, b = prepare_sphere_data(SMALL), prepare_sphere_data(SMALL)
    assert torch.equal(a["train_x"], b["train_x"])
    assert not torch.allclose(a["train_x"][:200], a["test_x"])


def test_model_shapes_forward_backward():
    model = VanillaSDF(hidden_dim=32, num_layers=3)
    x = torch.randn(17, 3)
    pred = model(x)
    assert pred.shape == (17, 1)
    pred.sum().backward()
    assert all(p.grad is not None and torch.isfinite(p.grad).all() for p in model.parameters())


def test_linear_prediction_reuses_cache_until_weights_change():
    from metrics import predict_sdf

    points = torch.eye(3)
    model = LinearAttentionMoESDF(points, points, num_features=16).eval()
    cache = model.prepare_cache()
    before = predict_sdf(model, points, batch_size=2)
    assert model._linear_cache is cache
    state = model.state_dict()
    state["anchor_points"] = points.roll(1, dims=0)
    model.load_state_dict(state)
    assert model._linear_cache is None
    after = predict_sdf(model, points)
    assert torch.isfinite(after).all() and not torch.allclose(before, after)
    model.train()
    assert model._linear_cache is None


def test_full_moe_geometry_ablations_remove_one_term_each():
    anchors = torch.tensor([[0., 0., 0.], [1., 0., 0.]])
    normals = torch.tensor([[0., 1., 0.], [1., 0., 0.]])
    queries = torch.tensor([[0.1, 0.2, 0.], [0.8, -0.3, 0.]])
    model = MoESDF(anchors, normals)
    with torch.no_grad():
        full = model(queries)
        logits = model.attention_logits(queries)
        local = queries[:, None] - anchors
        planes = (local * normals).sum(-1)
        weights = logits.softmax(dim=-1)

        model.use_geometry = False
        torch.testing.assert_close(model.attention_logits(queries), logits)
        torch.testing.assert_close(full - model(queries), (weights * planes).sum(1, keepdim=True))

        model.use_geometry = True
        model.distance_modulation = False
        learned_logits = logits + local.square().sum(-1) / (2 * model.sigma.square())
        torch.testing.assert_close(model.attention_logits(queries), learned_logits)
        # Retaining the tangent-plane term also matters when the distance penalty is off.
        with_planes = model(queries)
        model.use_geometry = False
        torch.testing.assert_close(with_planes - model(queries),
                                   (learned_logits.softmax(-1) * planes).sum(1, keepdim=True))


def test_random_sampling_indices():
    points = torch.randn(100, 3)
    idx = random_sampling(points, 10, seed=0)
    assert idx.dtype == torch.int64 and len(idx) == 10 and len(idx.unique()) == 10
    assert idx.min() >= 0 and idx.max() < 100
    assert torch.equal(idx, random_sampling(points, 10, seed=0))


def test_short_training_reduces_loss():
    data = prepare_sphere_data(SMALL)
    _, history = train_model(VanillaSDF(hidden_dim=32, num_layers=3), data, dict(SMALL, epochs=5))
    assert len(history) == 5
    assert history[-1]["train_loss"] < history[0]["train_loss"]


class AnalyticSphere(torch.nn.Module):
    """Exact sphere SDF wrapped as a model, to test reconstruction independently of training."""

    def __init__(self, radius=0.5):
        super().__init__()
        self.radius = torch.nn.Parameter(torch.tensor(radius))

    def forward(self, x):
        return x.norm(dim=-1, keepdim=True) - self.radius


def test_marching_cubes_reconstructs_sphere():
    mesh = reconstruct_mesh(AnalyticSphere(0.5), resolution=48, bounds=1.0)
    assert mesh is not None and len(mesh.faces) > 0
    np.testing.assert_allclose(np.linalg.norm(mesh.vertices, axis=1), 0.5, atol=0.02)
    assert abs(mesh.volume - 4.0 / 3.0 * np.pi * 0.5 ** 3) < 0.02  # positive volume: outward faces
    assert reconstruct_mesh(AnalyticSphere(-1.0), resolution=16) is None  # no zero crossing -> None


def test_end_to_end_pipeline_saves_results(tmp_path):
    config = dict(SMALL, output_dir=str(tmp_path / "run"))
    results = run_pipeline(VanillaSDF(hidden_dim=32, num_layers=3), prepare_sphere_data(config), config)
    assert np.isfinite(results["metrics"]["test_mae"])
    for name in ["config.json", "model.pt", "training_history.csv", "metrics.json", "loss_curve.png"]:
        assert (tmp_path / "run" / name).exists(), name
    with open(tmp_path / "run" / "metrics.json") as f:
        assert json.load(f)["test_rmse"] >= 0
    reloaded = VanillaSDF(hidden_dim=32, num_layers=3)
    reloaded.load_state_dict(torch.load(tmp_path / "run" / "model.pt", weights_only=True))


# ---------------------------------------------------------------------------------------------
# NPZ mesh data (procedural box saved to a temporary NPZ; Thingi10K smoke test if available)
# ---------------------------------------------------------------------------------------------

BOX_EXTENTS = torch.tensor([4.0, 2.0, 1.0])     # raw box, deliberately off-center below
BOX_OFFSET = torch.tensor([10.0, -3.0, 5.0])
BOX_HALF = BOX_EXTENTS / 4                       # half extents after normalization (scale = 2)
MESH_SMALL = {"seed": 0, "device": "cpu", "epochs": 2, "batch_size": 256, "lr": 1e-3,
              "num_surface_points": 500, "num_train_points": 1000, "num_val_points": 300,
              "num_test_points": 300, "grid_resolution": 24}


def box_sdf(x, half_extents):
    """Analytical box SDF (inside negative). x: [N, 3] -> [N, 1]."""
    q = x.abs() - half_extents
    return (q.clamp(min=0).norm(dim=-1) + q.max(dim=-1).values.clamp(max=0)).unsqueeze(-1)


@pytest.fixture
def box_npz(tmp_path):
    box = trimesh.creation.box(extents=BOX_EXTENTS.numpy())
    path = tmp_path / "box.npz"
    np.savez(path, vertices=box.vertices + BOX_OFFSET.numpy(), facets=box.faces.astype(np.int32))
    return str(path)


def test_load_npz_mesh(box_npz):
    mesh = load_mesh(box_npz)
    assert mesh.vertices.shape == (8, 3) and mesh.faces.shape == (12, 3)
    assert mesh.is_watertight and mesh.is_winding_consistent and mesh.volume > 0


def test_invalid_npz_meshes_are_rejected(tmp_path):
    box = trimesh.creation.box()
    cases = {
        "open": dict(vertices=box.vertices, facets=box.faces[:-1]),          # missing a face
        "inverted": dict(vertices=box.vertices, facets=box.faces[:, ::-1]),   # negative volume
        "bad_index": dict(vertices=box.vertices, facets=box.faces + 100),
        "nan": dict(vertices=np.full((8, 3), np.nan), facets=box.faces),
        "wrong_keys": dict(points=box.vertices, faces=box.faces),
    }
    for name, arrays in cases.items():
        np.savez(tmp_path / f"{name}.npz", **arrays)
        with pytest.raises(ValueError):
            load_mesh(str(tmp_path / f"{name}.npz"))


def test_normalization(box_npz):
    mesh, center, scale = normalize_mesh(load_mesh(box_npz))
    assert isinstance(center, torch.Tensor) and center.shape == (3,)
    assert_close(center, BOX_OFFSET.double(), atol=1e-9)
    assert scale == pytest.approx(2.0)                                     # half the longest side (4)
    np.testing.assert_allclose(mesh.bounds, [(-BOX_HALF).numpy(), BOX_HALF.numpy()], atol=1e-9)
    assert np.abs(mesh.vertices).max() == pytest.approx(1.0)


def test_surface_samples_and_normals(box_npz):
    mesh, _, _ = normalize_mesh(load_mesh(box_npz))
    points, normals = sample_surface(mesh, 1000, torch.Generator().manual_seed(0))
    assert points.shape == (1000, 3) and normals.shape == (1000, 3) and points.dtype == torch.float32
    assert_close(normals.norm(dim=1), 1.0, atol=1e-6)
    assert_close(box_sdf(points, BOX_HALF), 0.0, atol=1e-6)               # on the surface
    # Outward normals: stepping along +n leaves the box, stepping along -n enters it.
    assert (box_sdf(points + 0.01 * normals, BOX_HALF) > 0).all()
    assert (box_sdf(points - 0.01 * normals, BOX_HALF) < 0).all()
    again, _ = sample_surface(mesh, 1000, torch.Generator().manual_seed(0))
    assert torch.equal(points, again)                                      # reproducible
    # Area weighting: the two 1x0.5 faces (normal +-x) hold 0.5 / 3.5 of the area.
    x_face_fraction = (normals[:, 0].abs() > 0.5).float().mean().item()
    assert abs(x_face_fraction - 0.5 / 3.5) < 0.04


def test_mesh_sdf_signs_and_distances(box_npz):
    mesh, _, _ = normalize_mesh(load_mesh(box_npz))
    x = sample_query_points(mesh, 2000, {"query_bound": 1.2}, torch.Generator().manual_seed(0))
    assert x.shape == (2000, 3) and x[1000:].abs().max() <= 1.2           # uniform half inside the box
    sdf = compute_sdf(mesh, x, batch_size=512)
    assert sdf.shape == (2000, 1) and sdf.dtype == torch.float32
    assert_close(sdf, box_sdf(x, BOX_HALF), atol=1e-5)
    assert compute_sdf(mesh, torch.zeros(1, 3))[0, 0] < 0                  # center is inside
    surface, _ = sample_surface(mesh, 200, torch.Generator().manual_seed(1))
    assert_close(compute_sdf(mesh, surface), 0.0, atol=1e-5)


def test_prepare_mesh_data_is_reproducible_and_splits_independent(box_npz):
    a, b = prepare_mesh_data(box_npz, MESH_SMALL), prepare_mesh_data(box_npz, MESH_SMALL)
    assert_float32_tensors(a)
    for key in ["surface_points", "train_x", "val_x", "test_x", "train_sdf"]:
        assert torch.equal(a[key], b[key]), key
    assert a["train_x"].shape == (1000, 3) and a["train_sdf"].shape == (1000, 1)
    assert not torch.allclose(a["val_x"], a["test_x"])
    assert not torch.allclose(a["train_x"][:300], a["val_x"])
    assert not torch.allclose(a["surface_points"][:300], a["train_x"][:300])
    assert a["metadata"]["scale"] == pytest.approx(2.0)
    c = prepare_mesh_data(box_npz, dict(MESH_SMALL, seed=1))
    assert not torch.allclose(a["train_x"], c["train_x"])


def test_mesh_data_runs_through_pipeline(box_npz, tmp_path):
    config = dict(MESH_SMALL, output_dir=str(tmp_path / "box_run"))
    results = run_pipeline(VanillaSDF(hidden_dim=32, num_layers=3), prepare_mesh_data(box_npz, config), config)
    assert np.isfinite(results["metrics"]["test_mae"])
    assert (tmp_path / "box_run" / "metrics.json").exists()


# Local samples that passed mesh validation (watertight, consistent winding, positive volume).
VALID_THINGI = [p for p in ["data/test_cases/100028.npz", "data/test_cases/100075.npz"]
                if os.path.exists(os.path.join(ROOT, p))]


@pytest.mark.skipif(not VALID_THINGI, reason="no valid local Thingi10K NPZ sample")
def test_thingi10k_smoke(tmp_path):
    path = os.path.join(ROOT, VALID_THINGI[0])
    config = dict(MESH_SMALL, output_dir=str(tmp_path / "thingi"))
    data = prepare_mesh_data(path, config)
    assert_float32_tensors(data)
    assert data["surface_points"].abs().max() <= 1.0 + 1e-5
    assert (data["train_sdf"] < 0).any() and (data["train_sdf"] > 0).any()
    results = run_pipeline(VanillaSDF(hidden_dim=32, num_layers=3), data, config)
    assert np.isfinite(results["metrics"]["test_mae"])
