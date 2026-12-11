# Mixture-of-Experts Signed Distance Fields

**Data Mining, Fall 2026 — Final Project (Problem 2)**

Ji Wang (jw4809) · Yu Wang (yw4559) · Hanchen Qiu (hq2225)

📄 **[Final report (PDF)](report.pdf)**

We study a geometry-aware mixture-of-experts (MoE) approach to learning neural signed distance fields (SDFs). Instead of representing the whole field with one global MLP, the model combines local experts anchored at sampled surface points: each expert corrects a first-order tangent-plane estimate, and attention blends their predictions. The project addresses the four parts of Problem 2:

| Requirement | What we did | Report |
|---|---|---|
| (a) Distance-modulated attention | Gaussian modulation of each attention score with a learnable bandwidth | §2.3, §4.7 |
| (b) Representative anchor subsampling | Farthest-point, k-means and curvature-aware samplers vs. uniform random | §2.6, §4.2 |
| (c) Linear attention with `K`-independent query time | Separable experts + positive random features with `O(K)` caches | §2.4–2.5, §4.3 |
| (d) Comparison with a regular SDF network | Vanilla MLP vs. MoE on Thingi10K and ShapeNetCore v2, plus a compact MoE | §2.7, §4.5–4.8 |

## Key findings

- **Parameter efficiency vs. reconstruction.** On ShapeNetCore v2 the full MoE reduces mean test MAE by **5.7%** with **59% fewer parameters** than the vanilla MLP, but its surface metrics do not consistently improve (vanilla has lower Chamfer L1 on all five shapes).
- **Anchor selection matters.** On the sphere, FPS and k-means representatives reduce test MAE by **60.7%** and **66.8%** relative to random anchors.
- **Linear attention scales.** At `K = 2,048` experts, cached linear attention is **14.4×** faster per query than exact separable attention (CPU, excluding the one-time cache build).
- **Compact MoE gives the best overall results on Thingi10K.** On the gripper gear (`100077`) it reaches test MAE **0.00779** and IoU **0.848** (vanilla: 0.00888 / 0.790), wins 23 of 24 metric comparisons across the four mesh–seed pairs, and is **16–17×** faster at query time than the full MoE.

All results are per-shape fits on CPU; see [Limitations](#limitations).

## Method

For a query `x`, expert `j` is anchored at surface point `p_j` with unit outward normal `n_j`:

```math
f(x) = \sum_{j=1}^{K} a(x,j)\,\big(r([x-p_j,\ n_j,\ e_j]) + n_j^T(x-p_j)\big)
```

`n_jᵀ(x − p_j)` is the signed distance to the tangent plane at `p_j`, and the shared residual network `r` (conditioned on the relative coordinate, the normal and a learnable embedding `e_j ∈ ℝ¹⁶`) corrects it. Queries and keys are L2-normalized, and each attention score is multiplied by a Gaussian of the query–anchor distance with learnable bandwidth `σ`:

```math
a(x,j) = \frac{\exp\!\big(q(x)^T k_j/\tau\big)\,g(\|x-p_j\|)}{\sum_{l}\exp\!\big(q(x)^T k_l/\tau\big)\,g(\|x-p_l\|)},\qquad g(d)=\exp\!\Big(-\frac{d^2}{2\sigma^2}\Big)
```

All models use the sign convention **inside < 0, surface = 0, outside > 0**.

| Model | Parameters (`K = 32`) | Description |
|---|---:|---|
| `vanilla` | 33,665 | Global MLP, 3 hidden layers of width 128, Softplus |
| `moe` (full MoE) | 13,731 | Shared context-conditioned residual + tangent-plane prior + distance-modulated softmax attention |
| `separable-exact` | 26,402 | Residual factored as `h(x)ᵀv_j`, exact attention; control for the linear variant |
| `linear` | 26,402 | Separable residual + positive random-feature attention with cached aggregates |
| `compact` | 10,411 | One shared MLP per query: Gaussian gate with per-anchor biases, local tangent-distance summaries, rank-8 local correction |

**Linear attention.** With normalized queries and keys, the modulated score is a Gaussian (RBF) kernel on concatenated query/position vectors, which positive random features (Performer-style) estimate without bias. Combined with the separable residual, the sum over experts collapses into four caches built in `O(Km)`; after that each query costs `O(m)`, independent of `K`. The nonlinear residual of the full MoE cannot be cached this way.

**Training.** L1 loss on SDF values; the sphere and box runs add an Eikonal term (weight 0.05) and an oriented surface-normal term (weight 0.02). The Thingi10K and ShapeNet runs use L1 only, matching the course scaffold.

## Results

Metrics: test SDF MAE/RMSE on held-out queries; Chamfer L1 between 5,000 points on the Marching Cubes reconstruction (56³) and 5,000 reference points; normal consistency (NC); occupancy IoU on a 32³ grid. Table numbers refer to the report; full-precision values are in [`reports/`](reports/).

### Sphere architecture comparison (Table 2)

`K = 32`, 30 epochs, seed 42. Latency for 3,000 queries, one CPU thread, median of 15 runs.

| Model | MAE ↓ | RMSE ↓ | Params | ms ↓ | Cache ms | Chamfer L1 ↓ | NC ↑ |
|---|---:|---:|---:|---:|---:|---:|---:|
| Vanilla MLP | 0.00292 | 0.00608 | 33,665 | **6.33** | — | 0.02549 | 0.99851 |
| MoE-SDF (exact) | 0.00294 | 0.00790 | 13,731 | 77.57 | — | 0.02501 | **0.99894** |
| Separable, exact | **0.00177** | **0.00476** | 26,402 | 6.64 | — | **0.02485** | 0.99892 |
| Separable, linear | 0.00309 | 0.02162 | 26,402 | 15.42 | 0.30 | 0.02539 | 0.99891 |

![Sphere architecture comparison](reports/figures/sphere_architecture.png)

### Anchor sampling (Table 3)

Full MoE, sphere, `K = 32`, 10 epochs, identical splits.

| Sampler | MAE ↓ | RMSE ↓ | Chamfer L1 ↓ | MAE vs. random |
|---|---:|---:|---:|---:|
| Uniform random | 0.00664 | 0.01531 | 0.02541 | — |
| Farthest-point sampling | 0.00261 | 0.00571 | **0.02493** | −60.7% |
| k-means representatives | **0.00221** | **0.00514** | 0.02515 | −66.8% |
| Curvature-aware coverage | 0.00357 | 0.00791 | 0.02518 | −46.3% |

![Sampling ablation](reports/figures/sphere_sampling.png)

### Attention scaling: exact vs. linear (Table 4)

Untrained, identically initialized separable models; 128 queries, `m = 256` features, one CPU thread, median of 15 runs after 3 warm-ups.

| K | Cache build (ms) | Exact query (ms) | Linear query (ms) | Speed-up | Approx. MAE |
|---:|---:|---:|---:|---:|---:|
| 8 | 0.099 | 0.427 | 0.452 | 0.95× | 0.0473 |
| 32 | 0.136 | 0.512 | 0.449 | 1.14× | 0.0373 |
| 128 | 0.287 | 0.791 | 0.435 | 1.82× | 0.0420 |
| 512 | 0.767 | 1.899 | 0.435 | 4.37× | 0.0381 |
| 1,024 | 1.464 | 3.665 | 0.451 | 8.13× | 0.0392 |
| 2,048 | 3.158 | 7.070 | 0.492 | 14.38× | 0.0364 |

![Attention scaling](reports/figures/attention_scaling.png)

### Procedural box (§4.4)

Full MoE with FPS anchors (`K = 32`, 10 epochs) on a translated, non-cubic box: MAE 0.01644, RMSE 0.03674, Chamfer L1 0.05837, NC 0.954, IoU 0.935.

![Procedural box](reports/figures/procedural_box_reconstruction.png)

### Thingi10K, scaffold protocol (Table 5)

100 epochs, constant learning rate, L1, seed 42, original test split. Latency for 5,000 queries with PyTorch's default thread count — compare ratios within this table only.

| Mesh | Model | MAE ↓ | RMSE ↓ | Chamfer L1 ↓ | NC ↑ | IoU ↑ | ms ↓ |
|---|---|---:|---:|---:|---:|---:|---:|
| 100028 | Vanilla | 0.00467 | 0.00816 | 0.03231 | 0.7565 | **0.839** | **6.10** |
| 100028 | Full MoE | **0.00435** | **0.00735** | **0.03036** | **0.7717** | 0.830 | 44.52 |
| 100075† | Vanilla | **0.00789** | 0.01153 | **0.05228** | **0.6957** | **0.637** | **5.01** |
| 100075† | Full MoE | 0.00804 | **0.01124** | 0.05461 | 0.6898 | 0.579 | 49.00 |

† 439 self-intersections in the upstream metadata; signed-distance labels and IoU may be unreliable, so this mesh is exploratory.

### Compact MoE on real meshes (Table 6)

All three models retrained for 100 epochs with cosine learning-rate decay (1e-3 → 2e-5); both MoEs share the same anchors. The compact width (64) was selected on the validation split of `100028`. Evaluation on 5,000 fresh queries per mesh; latency for 5,000 queries on one CPU thread.

| Mesh | Seed | Model | MAE ↓ | RMSE ↓ | Chamfer L1 ↓ | NC ↑ | IoU ↑ | ms ↓ |
|---|---:|---|---:|---:|---:|---:|---:|---:|
| 100028 | 42 | Vanilla | 0.00423 | 0.00865 | 0.03430 | 0.7358 | 0.822 | 12.08 |
| 100028 | 42 | Full MoE | 0.00582 | 0.00921 | 0.03573 | 0.7320 | 0.815 | 136.30 |
| 100028 | 42 | Compact MoE | **0.00382** | **0.00611** | **0.02578** | **0.8339** | **0.919** | **8.47** |
| 100028 | 43 | Vanilla | **0.00334** | 0.00733 | 0.03186 | 0.7464 | 0.804 | 11.74 |
| 100028 | 43 | Full MoE | 0.00510 | 0.00877 | 0.03428 | 0.7361 | 0.812 | 140.60 |
| 100028 | 43 | Compact MoE | 0.00421 | **0.00653** | **0.02693** | **0.8192** | **0.899** | **8.33** |
| 100075† | 42 | Vanilla | 0.00770 | 0.01300 | 0.05424 | 0.7030 | 0.545 | 12.77 |
| 100075† | 42 | Full MoE | 0.00786 | 0.01123 | 0.05226 | 0.7145 | 0.570 | 141.48 |
| 100075† | 42 | Compact MoE | **0.00698** | **0.00971** | **0.04952** | **0.7234** | **0.585** | **8.56** |
| 100077 | 42 | Vanilla | 0.00888 | 0.01785 | 0.07001 | 0.6513 | 0.790 | 13.35 |
| 100077 | 42 | Full MoE | 0.00963 | 0.01756 | 0.06939 | 0.6437 | 0.779 | 144.34 |
| 100077 | 42 | Compact MoE | **0.00779** | **0.01278** | **0.06089** | **0.7095** | **0.848** | **8.87** |

`100077` was selected by a prespecified mesh-quality rule before any model was evaluated on it. The compact model changes the backbone, gate and input features together, so its advantage cannot be attributed to a single component.

![Reference meshes and seed-42 reconstructions](reports/figures/thingi_shapes.png)

### Geometry ablations of the full MoE (Table 7)

Same anchors, initial weights, data and training protocol; 13,731 parameters in all variants.

| Mesh | Seed | Variant | MAE ↓ | RMSE ↓ | Chamfer L1 ↓ | NC ↑ | IoU ↑ |
|---|---:|---|---:|---:|---:|---:|---:|
| 100028 | 42 | Full MoE | 0.00582 | 0.00921 | 0.03573 | 0.7320 | 0.815 |
| 100028 | 42 | w/o tangent plane | **0.00414** | **0.00804** | **0.03239** | 0.7336 | 0.801 |
| 100028 | 42 | w/o distance mod. | 0.00465 | 0.00817 | 0.03409 | **0.7393** | **0.821** |
| 100028 | 43 | Full MoE | 0.00510 | **0.00877** | **0.03428** | **0.7361** | **0.812** |
| 100028 | 43 | w/o tangent plane | **0.00479** | 0.00911 | 0.03686 | 0.7216 | 0.786 |
| 100028 | 43 | w/o distance mod. | 0.00554 | 0.00930 | 0.03659 | 0.7150 | 0.800 |
| 100077 | 42 | Full MoE | 0.00963 | 0.01756 | 0.06939 | **0.6437** | 0.779 |
| 100077 | 42 | w/o tangent plane | **0.00827** | **0.01538** | **0.06751** | 0.6133 | **0.797** |
| 100077 | 42 | w/o distance mod. | 0.00948 | 0.01852 | 0.07003 | 0.6253 | 0.781 |

Removing the tangent plane lowers MAE in all three pairs but has inconsistent effects on reconstruction; the effect of distance modulation is seed-dependent. Neither component is shown to uniformly improve the full MoE.

![Geometry ablations](reports/figures/geometry_ablation.png)

### ShapeNetCore v2 (Table 8)

Five voxel-derived references (official 128³ solid voxels → 32³ block average → 0.25 isosurface), scaffold protocol, 100 epochs, seed 42.

| Shape | MAE ↓ Vanilla | MAE ↓ MoE | Chamfer L1 ↓ Vanilla | Chamfer L1 ↓ MoE | IoU ↑ Vanilla | IoU ↑ MoE |
|---|---:|---:|---:|---:|---:|---:|
| Bottle | 0.00369 | **0.00332** | **0.02941** | 0.02950 | **0.962** | 0.961 |
| Bowl | **0.00608** | 0.00645 | **0.04253** | 0.04347 | **0.878** | 0.865 |
| Faucet | 0.00470 | **0.00438** | **0.02750** | 0.02812 | 0.932 | **0.939** |
| Lamp | 0.00432 | **0.00395** | **0.03115** | 0.03117 | **0.994** | 0.989 |
| Mug | 0.00441 | **0.00378** | **0.04175** | 0.04229 | 0.953 | **0.957** |
| **Mean** | 0.00464 | **0.00438** | **0.03447** | 0.03491 | **0.944** | 0.942 |

A post-hoc split of the test queries shows that the MoE's MAE gain comes from the uniformly sampled half (0.00513 → 0.00436), while near-surface MAE rises (0.00414 → 0.00439), which explains why field accuracy and reconstruction quality disagree (§4.8). The post-hoc analysis and the Chamfer resampling were run outside the main pipeline and are not included in this repository.

## Repository layout

```text
models.py                     Vanilla, full, separable-exact and linear MoE; checkpoint loading
compact_moe.py                Compact MoE
sampling.py                   Random, FPS, k-means and curvature-aware anchor selection
data.py                       Analytic sphere, mesh validation/normalization, query sampling, SDF labels
pipeline.py                   Training loop, losses, reconstruction and run artifacts
metrics.py                    SDF errors, Chamfer, normal consistency, IoU, timing
experiments.py                Single runs and the sphere architecture / sampling suites
benchmark_sphere_timing.py    Single-thread sphere latency (Table 2) and attention scaling (Table 4)
reproduce_thingi_framework.py Vanilla vs. full MoE with the scaffold protocol (Tables 5, 8)
optimize_thingi.py            Three-model Thingi10K comparison (Table 6)
ablate_geometry.py            Geometry ablations (Table 7)
plot_thingi_results.py        Figures 5 and 6
prepare_shapenet_samples.py   ShapeNetCore voxel grids → closed NPZ meshes
download_thingi_samples.py    Restore the bundled Thingi10K meshes from upstream
demo_mesh.py                  Generate the procedural box
tests/                        Lightweight CPU test suite
data/test_cases/              Bundled input meshes (NPZ); checksums in data/SHA256SUMS
reports/                      Per-run metrics (CSV) and figures
results/published/            Checkpoints, configs, training histories, metrics and meshes
                              for the sphere, procedural-box and Thingi10K runs
report.pdf                    Final report
```

## Installation

Python 3.11 is recommended. NumPy is pinned below 2 for compatibility with the PyTorch, Matplotlib and scikit-image wheels used in the course environment.

```bash
python -m venv .venv
source .venv/bin/activate        # Windows: .venv\Scripts\activate
python -m pip install -r requirements.txt
python -m pytest tests           # optional quick CPU checks
```

The reported experiments ran on CPU with Python 3.11, PyTorch 2.0.1, NumPy 1.26.4, SciPy 1.16.3, scikit-image 0.20.0, trimesh 5.2.2, rtree 1.4.1 and Matplotlib 3.7.1.

## Usage

Fit one model to a mesh. Input NPZ files contain `vertices` (`[V, 3]`, float) and `facets` (`[F, 3]`, integer triangle indices); meshes must be closed, consistently wound and have positive volume.

```bash
python experiments.py data/test_cases/100028.npz --model compact --epochs 100
python experiments.py data/test_cases/procedural_box.npz --model moe --sampler fps --epochs 10
```

Options: `--model {vanilla, moe, separable-exact, linear, compact, all}`, `--sampler {random, fps, kmeans, curvature}`, `--epochs`, `--lr`, `--seed`, `--attention-features`, `--output-dir`. Each run writes its own directory under `results/` with `config.json`, a self-contained `checkpoint.pt`, `training_history.csv`, `metrics.json`, a loss curve and the reconstructed PLY mesh; suites also write `summary.csv`. Reload a model with `models.load_model_checkpoint(path)`.

## Reproducing the report

Run from the project root. The Thingi10K and procedural meshes are bundled.

```bash
# Sphere architecture study (Table 2 accuracy and surface metrics)
python experiments.py --suite architecture --epochs 30 --seed 42 \
    --attention-features 1024 --lr 0.0005 --output-dir results/sphere_study
# Sphere timings (Table 2 latency) and attention scaling (Table 4)
python benchmark_sphere_timing.py --checkpoint-dir results/sphere_study
# Anchor-sampling study (Table 3)
python experiments.py --suite sampling --epochs 10 --seed 42 \
    --attention-features 256 --lr 0.001
# Procedural box (§4.4)
python demo_mesh.py
python experiments.py data/test_cases/procedural_box.npz --model moe \
    --sampler fps --epochs 10 --lr 0.001 --attention-features 256 \
    --output-dir results/procedural_box
# Thingi10K scaffold protocol (Table 5)
python reproduce_thingi_framework.py
# Three-model comparison (Table 6) and scaffold re-evaluation on fresh queries
python optimize_thingi.py --scaffold-dir results/thingi10k_scaffold_aligned
# Geometry ablations (Table 7)
python ablate_geometry.py --jobs 3
# Figures 5 and 6
python plot_thingi_results.py
python plot_thingi_results.py --ablation
```

`python experiments.py --suite attention-scaling` runs a quicker version of the scaling sweep (1 warm-up, 3 timed runs, default thread count); the numbers in Table 4 come from `benchmark_sphere_timing.py`.

**ShapeNetCore v2 (Table 8).** ShapeNetCore is distributed under restricted access terms, so the converted meshes and fitted checkpoints are not included. With approved access to [ShapeNetCore v2](https://huggingface.co/datasets/ShapeNet/ShapeNetCore), download the five category ZIPs listed in [`reports/shapenet_inputs.csv`](reports/shapenet_inputs.csv) (model IDs, pinned revision and SHA-256 checksums), then run:

```bash
python prepare_shapenet_samples.py "$SHAPENET_ARCHIVE_DIR"
python reproduce_thingi_framework.py data/shapenet/solid_voxels/*.npz
```

## Data and credits

| File | Design | Author | License | Use |
|---|---|---|---|---|
| `100028.npz` | Battery door mounts ([thing:33732](https://www.thingiverse.com/thing:33732)) | northshore | CC BY-SA | Main clean mesh |
| `100075.npz` | Robot-arm front part ([thing:34829](https://www.thingiverse.com/thing:34829)) | bentommye | CC BY | Exploratory (self-intersecting) |
| `100077.npz` | Gripper gear ([thing:34829](https://www.thingiverse.com/thing:34829)) | bentommye | CC BY | Independent confirmation mesh |
| `100026`, `100027`, `100037` | Parts of [thing:33732](https://www.thingiverse.com/thing:33732) | northshore | CC BY-SA | Failed the input checks; not used |
| `procedural_box.npz` | Generated by `demo_mesh.py` | — | — | Pipeline validation |

The Thingi10K files are the unmodified upstream NPZ files from [Thingi10K](https://huggingface.co/datasets/Thingi10K/Thingi10K) (Zhou & Jacobson, 2016), pinned at revision `2d5d3b2f3cd3711028ad75b12788c13b25559ec6`; each keeps its original author's license. Verify them with `(cd data && sha256sum -c SHA256SUMS)`, or restore them with `python download_thingi_samples.py` and `python download_thingi_samples.py --confirmation-only`. ShapeNetCore v2: Chang et al., *ShapeNet: An Information-Rich 3D Model Repository*, arXiv:1512.03012, 2015.

## Limitations

- Three Thingi10K meshes (one self-intersecting) and five voxel-derived ShapeNet shapes; voxel pooling removes fine detail, so scores refer to the processed meshes. All results are per-shape fits, not cross-object generalization.
- Most comparisons use one seed; `100028` uses two, and the seed changes some rankings. The sampling study uses one shape, one seed and 10 epochs.
- With `m = 256`, the untrained linear approximation differs from exact attention by 0.036–0.047 MAE; trained large-`K` accuracy has not been established. The linear variant requires the separable residual.
- Chamfer, NC and IoU are estimated from finite samples and coarse grids. All timings are on CPU, and the scaffold-protocol timings were not single-threaded.

## Author contributions

All members took part in the method discussions, reviewed each other's code and results, and wrote the report sections corresponding to their own work.

| Member | Contribution |
|---|---|
| Ji Wang (jw4809) | Model design and attention: geometry-aware MoE-SDF with shared context-conditioned experts and tangent-plane prior, distance-modulated attention, separable experts and random-feature linear attention with `O(K)` caching (`models.py`); sphere architecture comparison, attention-scaling and timing benchmarks (`benchmark_sphere_timing.py`). |
| Yu Wang (yw4559) | Data, sampling and evaluation: data pipeline (`data.py`, `demo_mesh.py`), the four anchor samplers (`sampling.py`), sampling study and procedural-box validation, training loop, losses and metrics (`pipeline.py`, `metrics.py`), ShapeNetCore preparation and comparison (`prepare_shapenet_samples.py`), MAE-vs-reconstruction analysis. |
| Hanchen Qiu (hq2225) | Thingi10K experiments and compact MoE: mesh screening and scaffold reproduction (`download_thingi_samples.py`, `reproduce_thingi_framework.py`), compact MoE design and tuning (`compact_moe.py`, `optimize_thingi.py`), three-model comparison, geometry ablations (`ablate_geometry.py`) and reconstruction figures (`plot_thingi_results.py`). |

## References

1. J. J. Park et al. DeepSDF: Learning continuous signed distance functions for shape representation. CVPR, 2019.
2. K. Choromanski et al. Rethinking attention with Performers. ICLR, 2021.
3. A. Katharopoulos et al. Transformers are RNNs: Fast autoregressive transformers with linear attention. ICML, 2020.
4. N. Shazeer et al. Outrageously large neural networks: The sparsely-gated mixture-of-experts layer. ICLR, 2017.
5. A. Gropp et al. Implicit geometric regularization for learning shapes. ICML, 2020.
6. Q. Zhou and A. Jacobson. Thingi10K: A dataset of 10,000 3D-printing models. arXiv:1605.04797, 2016.
7. A. X. Chang et al. ShapeNet: An information-rich 3D model repository. arXiv:1512.03012, 2015.
