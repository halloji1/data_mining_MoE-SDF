# Geometry-Aware Mixture-of-Experts Signed Distance Fields

**Course:** Data Mining — Fall 2026
**Project:** MoE-SDF for per-shape 3D reconstruction

This project compares a global SDF MLP with local geometry-aware experts. It includes reproducible data preparation, expert sampling, training losses, mesh reconstruction, geometric metrics, and exact-versus-approximate attention benchmarks. The final study covers an analytic sphere, a procedural box and three Thingi10K meshes. [Final report](REPORT.md) · [Metrics and figures](reports/) · [Downloadable experiment runs](reports/artifacts/README.md)

## Method

For a query point `x`, each expert is anchored at a sampled surface point `p_j` with outward normal `n_j`. The MoE-SDF prediction is

```math
f(x) = \sum_j a(x,j)\,[r_j(x) + n_j^T(x-p_j)]
```

The normal term is a first-order local SDF prior. Attention combines a learned query-key score with a Gaussian distance penalty. The shared residual MLP receives local coordinates, the anchor normal, and a learned expert embedding. All models use the sign convention **inside < 0, surface = 0, outside > 0**.

The original sphere study compares the first four configurations. The real-mesh optimization study also evaluates `compact`.

| Model | Residual | Attention | Purpose |
|---|---|---|---|
| `vanilla` | Global MLP | — | Global baseline |
| `moe` | Context-conditioned shared MLP | Exact softmax | Full geometry-aware MoE-SDF |
| `separable-exact` | `h(x)ᵀv_j` | Exact softmax | Control for isolating attention approximation error |
| `linear` | `h(x)ᵀv_j` | Positive random-feature RBF map | Cache-based query-time acceleration |
| `compact` | Global MLP with low-rank local corrections | Gaussian weights over 32 anchors in the reported study | Lower per-query cost |

The linear model uses the separable residual so expert-dependent values can be cached. Learned query and key vectors are unit-normalized; the combined learned-similarity and spatial score is then represented by a Gaussian RBF over query/key features and 3D positions. Positive random features approximate that kernel. Cache construction costs `O(K)` in the number of experts; after construction, query evaluation is independent of `K` for fixed feature dimensions. Its output approximates the exact-softmax separable control and should be evaluated with `softmax_approx_mae` and the reported latency, rather than treated as an exact rewrite of arbitrary MLP experts.

## Install

Python 3.11 is recommended. NumPy is pinned below 2 to support the compiled PyTorch, Matplotlib, and scikit-image wheels used in the course environment.

```bash
python -m venv .venv
source .venv/bin/activate       # Windows: .venv\\Scripts\\activate
python -m pip install -r requirements.txt
```

## Run experiments

Run a four-model architecture comparison on an analytic sphere:

```bash
python experiments.py --suite architecture --epochs 30
```

Compare all four anchor samplers with a fixed expert budget:

```bash
python experiments.py --suite sampling --epochs 30
```

Run both comparisons, or choose a single model:

```bash
python experiments.py --suite full --epochs 30
python experiments.py --model linear --epochs 30
```

Measure attention approximation error and cache/query scaling as the expert budget grows (this timing-only control uses identically initialized, untrained separable models):

```bash
python experiments.py --suite attention-scaling --attention-features 256
```

Fit a model to one validated NPZ mesh containing `vertices` (`[V, 3]`, float) and `facets` (`[F, 3]`, integer triangle indices):

```bash
python experiments.py data/test_cases/100028.npz --model moe --sampler fps --epochs 50
```

To exercise the mesh pipeline without downloading an external dataset, generate a small, watertight procedural box and fit it:

```bash
python demo_mesh.py
python experiments.py data/test_cases/procedural_box.npz --model moe --sampler fps --epochs 10
```

The runner saves a separate directory per run under `results/`, including the config, state dictionary, self-contained `checkpoint.pt`, training history, metrics, loss curve, and reconstructed PLY mesh. Repeated runs receive a numeric suffix and do not overwrite existing results. A suite also writes `summary.csv` with model, sampling, accuracy, parameter, memory, preprocessing, and timing fields. Set `--seed` and `--output-dir` to control a run. Load a model with `models.load_model_checkpoint(path)`.

### Sampling options

- `random`: uniform sampling without replacement.
- `fps`: greedy farthest-point sampling for spatial coverage.
- `kmeans`: cluster points and select the nearest unique surface point to each center.
- `curvature`: FPS-style coverage with a bonus for local normal variation. This is a mesh-free curvature proxy, not an estimate of principal curvature.

All samplers return indices into the original point cloud so points and normals remain aligned.

### Loss and evaluation

Training minimizes L1 SDF error. Optional weights `eikonal_weight` and `normal_weight` add `(||∇f||₂ - 1)²` regularization and oriented surface-normal consistency. The experiment defaults use small nonzero weights; set either to `0` to disable it.

The runner reports:

- test SDF MAE and RMSE;
- symmetric Chamfer L1 and squared L2 distances in normalized coordinates;
- oriented normal consistency in `[-1, 1]`;
- grid-based occupancy IoU when both surfaces are watertight;
- the held-out output MAE/RMSE between a trained linear model and its exact-softmax control using the same learned parameters;
- trainable parameter count, peak CUDA training memory when available, training time, cache-build time, and median evaluation time / throughput;
- a Marching Cubes reconstruction of the predicted zero level set.

Grid-based IoU and mesh metrics are estimates whose values depend on grid resolution and surface sample count. `None` means a metric was not defined or the required watertight mesh was unavailable.

## Data and reproducibility

`data.py` provides an analytic sphere and a validated single-mesh NPZ path. Each shape is normalized to fit `[-1, 1]^3`; near-surface and uniform queries are split into independent seeded train, validation, and test streams. Test queries are separate from training queries. Surface samples used for metrics are also drawn from a separate stream.

Raw datasets are intentionally excluded from Git. ShapeNetCore access is gated by its dataset terms; Thingi10K meshes can be converted to the documented NPZ format. Signed-distance labels for mesh experiments require closed, consistently wound meshes with positive volume. Invalid meshes are rejected instead of silently repaired. The current code performs **per-shape fitting**: its query split measures interpolation on one known shape, not generalization to unseen objects or categories.

Download the five small Thingi10K sample NPZ files referenced by this project (IDs `100026`, `100027`, `100028`, `100037`, `100075`) with:

```bash
python download_thingi_samples.py
```

The files are placed in the git-ignored `data/test_cases/` directory. Of these samples, `100028` and `100075` pass the current loader checks; `100075` has self-intersections according to the [official geometry metadata](https://huggingface.co/datasets/Thingi10K/Thingi10K/resolve/main/metadata/geometry_data.csv), so its signed-distance metrics need caution. Check the [official per-model license metadata](https://huggingface.co/datasets/Thingi10K/Thingi10K/resolve/main/metadata/input_summary.csv) before redistributing any mesh. The sphere experiment is self-contained and gives analytical ground truth. ShapeNetCore remains gated and is not included in the current results.

Reproduce the Vanilla-vs-MoE comparison on the two accepted sample meshes using the original scaffold's 100-epoch defaults (20,000 / 5,000 / 5,000 query points, L1 loss, and random anchors):

```bash
python reproduce_thingi_framework.py
```

### Three-model optimization study

The compact variant runs a shared MLP once per point and blends learned features from nearby surface anchors. To fit a single mesh, pass `--model compact` to `experiments.py`. To reproduce the reported comparison, run these commands from the project root after installing the dependencies.

```bash
python download_thingi_samples.py
python download_thingi_samples.py --confirmation-only
python optimize_thingi.py
python plot_thingi_results.py
```

The study selects the compact width on the validation split of mesh `100028`, then evaluates all three models on fresh query points from `100028`, `100075`, and `100077`. The output directory contains the training curves as CSV, selected checkpoints, reconstructions and metrics. For another run, pass a fresh directory with `--output` and pass that same path to the plotting script with `--root`. To re-evaluate the saved models, pass the same directory with `--stage evaluate`.

The reported CPU experiments used Python 3.11, PyTorch 2.0.1, NumPy 1.26.4, SciPy 1.16.3, scikit-image 0.20.0, trimesh 5.2.2, rtree 1.4.1 and Matplotlib 3.7.1.

### Full MoE geometry ablations

The full MoE, the MoE with the tangent-plane term removed and the MoE with the attention distance penalty removed are evaluated on the same two clean Thingi10K meshes. With the samples downloaded as above, run:

```bash
python ablate_geometry.py --jobs 3
python plot_thingi_results.py --ablation
```

The runner uses matching control checkpoints if available and otherwise fits the controls. It writes the paired metrics and per-run records to `results/geometry_ablation/`. [Measured results](reports/geometry_ablation.csv) · [Reconstruction figure](reports/figures/geometry_ablation.png)

## Code map

```text
models.py       Vanilla SDF, context-conditioned MoE-SDF, exact and linear separable models
sampling.py     Random, FPS, K-means, and curvature-aware anchor selection
data.py         Analytic sphere and validated NPZ mesh preprocessing
pipeline.py     Training, optional geometric losses, metrics, reconstruction, and artifacts
metrics.py      SDF errors, surface distances, normal consistency, IoU, and timing
experiments.py  Reproducible architecture and sampling suites
demo_mesh.py    Generate a small watertight box for the NPZ mesh path
download_thingi_samples.py  Download the five README-listed Thingi10K sample NPZ files
reproduce_thingi_framework.py  Run the real-mesh comparison with the original scaffold defaults
REPORT.md       Final report, findings, and dataset limitations
```
