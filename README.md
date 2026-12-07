# Geometry-Aware Mixture-of-Experts Signed Distance Fields

**Course:** Data Mining — Fall 2026
**Project:** MoE-SDF for per-shape 3D reconstruction

This project compares a global SDF MLP with local geometry-aware experts. It includes reproducible data preparation, expert sampling, training losses, mesh reconstruction, geometric metrics, and exact-versus-approximate attention benchmarks. The final study covers an analytic sphere, a procedural box, three Thingi10K meshes, and five ShapeNetCore references. [Final report](REPORT.md) · [Metrics and figures](reports/) · [Downloadable experiment runs](reports/artifacts/README.md)

小组交接从这里开始。[中文交接说明](HANDOFF.md) · [样本网格与来源](data/README.md) · [逐次实验结果与模型权重](results/README.md)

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

To fit the bundled watertight box, run:

```bash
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

The repository includes the six Thingi10K NPZ files used for screening and fitting and the generated procedural box. A fresh clone can run the Thingi10K and synthetic studies using these files and the analytic sphere. Mesh experiments require closed, consistently wound meshes with positive volume. The code fits each mesh separately and evaluates held-out queries on that shape. The ShapeNetCore study uses separate category archives available through the dataset's access process. [Inputs, credits and checksums](data/README.md)

To restore the six Thingi10K files from the pinned upstream revision, run both commands:

```bash
python download_thingi_samples.py
python download_thingi_samples.py --confirmation-only
```

The first command restores the five initial samples to `data/test_cases/`. Of those, `100028` and `100075` pass the loader checks. The second command restores the independently selected gear, `100077`. The official metadata records 439 self-intersections for `100075`, which make its signed-distance metrics uncertain. [Geometry records](https://huggingface.co/datasets/Thingi10K/Thingi10K/blob/2d5d3b2f3cd3711028ad75b12788c13b25559ec6/metadata/geometry_data.csv)

Reproduce the Vanilla-vs-MoE comparison on the two accepted sample meshes using the original scaffold's 100-epoch defaults (20,000 / 5,000 / 5,000 query points, L1 loss, and random anchors):

```bash
python reproduce_thingi_framework.py
```

### ShapeNetCore v2 sample runs

Vanilla and full MoE were compared on five voxel-derived references using 100 epochs per shape and model. Full MoE reduced mean test SDF MAE by 5.7%, while Vanilla had lower Chamfer L1 in the original five paired evaluations. [Results and error analysis](REPORT.md#shapenetcore-v2-sample-runs) · [Metrics CSV](reports/shapenet_metrics.csv)

With approved access to [ShapeNetCore v2](https://huggingface.co/datasets/ShapeNet/ShapeNetCore), obtain the five ZIP files in the [pinned input manifest](reports/shapenet_inputs.csv). Set `SHAPENET_ARCHIVE_DIR` to their local directory. Run the following from the project root with the Python dependencies installed.

```bash
python prepare_shapenet_samples.py "$SHAPENET_ARCHIVE_DIR"
python reproduce_thingi_framework.py data/shapenet/solid_voxels/*.npz
```

The conversion checks the archive and solid voxel hashes and saves the closed meshes as local NPZ files. The scaffold writes checkpoints, metrics, and reconstructed meshes to `results/thingi10k_scaffold_aligned/`.

### Three-model optimization study

The compact variant runs a shared MLP once per point and blends learned features from nearby surface anchors. To fit a single mesh, pass `--model compact` to `experiments.py`. To reproduce the reported comparison, run these commands from the project root after installing the dependencies.

```bash
python optimize_thingi.py
python plot_thingi_results.py
```

The study selects the compact width on the validation split of mesh `100028`, then evaluates all three models on fresh query points from `100028`, `100075`, and `100077`. The output directory contains the training curves as CSV, selected checkpoints, reconstructions and metrics. For another run, pass a fresh directory with `--output` and pass that same path to the plotting script with `--root`. To re-evaluate the saved models, pass the same directory with `--stage evaluate`.

The reported CPU experiments used Python 3.11, PyTorch 2.0.1, NumPy 1.26.4, SciPy 1.16.3, scikit-image 0.20.0, trimesh 5.2.2, rtree 1.4.1 and Matplotlib 3.7.1.

### Full MoE geometry ablations

The full MoE, the MoE with the tangent-plane term removed and the MoE with the attention distance penalty removed are evaluated on the same two clean Thingi10K meshes. To reproduce the study using the bundled meshes and published full-model controls, run:

```bash
python ablate_geometry.py --jobs 3 --reference results/published/optimized_thingi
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
download_thingi_samples.py  Restore the six bundled Thingi10K meshes from upstream
reproduce_thingi_framework.py  Run the real-mesh comparison with the original scaffold defaults
REPORT.md       Final report, findings, and dataset limitations
```
