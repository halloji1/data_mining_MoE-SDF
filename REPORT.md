# Final Project Report: Geometry-Aware MoE-SDF

**Course:** Data Mining — Fall 2026
**Experiment dates:** November 30–December 5, 2026

## Abstract

We fit signed-distance fields to individual 3D meshes using a global MLP and geometry-aware mixtures of experts. A compact variant blends local tangent-plane features and runs one shared MLP per query. On the independently selected gripper gear (`100077`), it achieved test MAE 0.00779 and occupancy IoU 0.848, compared with 0.00888 and 0.790 for Vanilla and 0.00963 and 0.779 for the full MoE under the same training protocol. Across four mesh/seed comparisons it reduced single-thread query latency by 16–17× relative to the full MoE. On the battery door mounts (`100028`), the compact model improved surface reconstruction at both seeds. The ranking by distance MAE changed with the seed. Removing the explicit tangent-plane term from the full MoE lowered test MAE in all three paired comparisons, while its effect on occupancy IoU depended on the mesh. A separate sphere study compares four anchor samplers and exact versus approximate attention. At 2,048 experts and 256 features, a cached 128-point linear-attention query took 0.49 ms compared with 7.07 ms for exact attention.

## Method

For query `x`, expert `j` is anchored at surface point `p_j` with unit normal `n_j`. The geometry-aware prediction is

```math
f(x)=\sum_{j=1}^{K} a(x,j)\,[r_j(x)+n_j^T(x-p_j)]
```

The local tangent-plane term supplies a first-order SDF prior. Exact attention uses a learned query-key similarity and Gaussian spatial penalty:

```math
a(x,j)=\mathrm{softmax}_j\left(q(x)^T k_j/\tau - \|x-p_j\|_2^2/(2\sigma^2)\right).
```

The full MoE residual is a shared MLP over local coordinates, normal, and learned expert embedding. The separable control uses `r_j(x)=h(x)^T v_j`; this lets exact and linear attention share the same residual architecture. The linear variant unit-normalizes query/key vectors and approximates the combined learned-similarity and spatial kernel with positive random features. It precomputes expert-weighted feature/value sums for inference.

In the exact-attention implementation, the query and key vectors are L2-normalized before their dot product; the temperature remains learned. This constrains learned similarity to a bounded range while retaining the README's learned query/key, temperature, spatial bandwidth, and softmax-attention design.

All runs minimize L1 SDF error. The sphere and procedural box runs also use Eikonal and surface-normal losses. The Thingi10K and ShapeNetCore runs use L1 alone. Data splits use independent deterministic random streams. Queries are a mixture of near-surface points and uniform points in a bounding cube. SDF signs follow inside-negative, outside-positive.

## Experimental setup

For the synthetic architecture comparison, we used an analytic sphere of radius `0.5`, with query bounds `[-1.2, 1.2]^3`. The architecture comparison used seed `42`, `K=32`, `8,000 / 2,000 / 3,000` train/validation/test queries, `2,048` training surface points, 30 epochs, batch size `512`, learning rate `5e-4`, Eikonal weight `0.05`, and normal weight `0.02`. The linear model used 1,024 random features. All four architecture runs used the same sampled queries and random anchor sampler. Runs used CPU because CUDA was unavailable; peak CUDA memory is therefore not reported.

The sampling ablation used the same sphere and `K=32`, seed `42`, 10 epochs, batch size `512`, learning rate `1e-3`, and the same train/validation/test splits. Only the anchor sampler changed.

The mesh-path run generated a translated, non-cubic watertight box with [`demo_mesh.py`](demo_mesh.py), then fit MoE-SDF with FPS anchors (`K=32`, seed `42`, 10 epochs, learning rate `1e-3`). The mesh data pipeline normalized it and computed signed distances through trimesh. This is a procedural validation shape, not a Thingi10K sample.

For the real-mesh comparison, the five small Thingi10K NPZ examples listed in the project README were downloaded from the [official Thingi10K NPZ directory](https://huggingface.co/datasets/Thingi10K/Thingi10K/tree/main/npz). IDs `100028` and `100075` passed the current watertightness, winding, and positive-volume checks; the other three were rejected by at least one check. We compared Vanilla SDF and MoE-SDF on both accepted meshes using the scaffold's mesh defaults: seed `42`, 4,096 surface samples, 20,000 / 5,000 / 5,000 train/validation/test queries, a 50% near-surface mix with noise standard deviation `0.02`, Adam with learning rate `1e-3`, batch size `512`, and 100 epochs. We retained the scaffold's L1-only objective and best-validation-checkpoint selection. MoE uses 32 randomly sampled anchors. The original scaffold's VanillaSDF (128 hidden units, four linear layers, Softplus) and the model/data/pipeline call pattern are retained. Dataset licenses are per model and were read from the [official input summary metadata](https://huggingface.co/datasets/Thingi10K/Thingi10K/resolve/main/metadata/input_summary.csv). These are per-shape fitting results, not a train/test split across objects.

The attention-scaling benchmark used identically initialized, untrained exact and linear separable models, 128 query points, 256 random features, and expert counts from 8 to 2,048. This isolates attention cost and approximation error from training. We measured the frozen sphere checkpoints and the scaling benchmark with one PyTorch CPU thread. Each timing is the median of 15 observations following three warmups. We shuffled the model order in every round and timed each linear cache build separately immediately before its query.

## Architecture results

| Model | Test MAE ↓ | Test RMSE ↓ | Parameters | Inference ms / 3,000 queries ↓ | Cache build ms | Chamfer L1 ↓ | Normal consistency ↑ | Grid IoU ↑ |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Vanilla MLP | 0.00292 | 0.00608 | 33,665 | **6.33** | — | 0.02549 | 0.99851 | 1.000 |
| MoE-SDF, exact attention | 0.00294 | 0.00790 | 13,731 | 77.57 | — | 0.02501 | 0.99894 | 1.000 |
| Separable, exact attention | **0.00177** | **0.00476** | 26,402 | 6.64 | — | **0.02485** | 0.99892 | 1.000 |
| Separable, linear attention | 0.00309 | 0.02162 | 26,402 | 15.42 | 0.30 | 0.02539 | 0.99891 | 1.000 |

All models produced a zero-level mesh. The sphere's symmetry makes it a useful pipeline check, but it is not a demanding shape benchmark. Chamfer values are in normalized coordinates, computed from sampled surfaces. IoU uses a 32³ occupancy grid, so the identical `1.000` scores are coarse estimates rather than evidence of identical geometry.

![Sphere architecture comparison](reports/figures/sphere_architecture.png)

The linear model's held-out SDF MAE is low after fitting, but its same-parameter exact-softmax control differs by `0.05954` MAE (`0.09926` RMSE) over the test queries. The model has learned under the approximate kernel; these figures show the finite-feature output is not a drop-in numerical match to exact attention. Its RMSE is also larger than its MAE, indicating a small number of larger errors. With 32 experts, 1,024 features and 3,000 queries, the trained linear model took 15.42 ms per batch compared with 6.64 ms for the exact separable control.

## Procedural mesh run

| Shape | Model | Sampler | Epochs | Test MAE ↓ | Test RMSE ↓ | Chamfer L1 ↓ | Normal consistency ↑ | Grid IoU ↑ |
|---|---|---|---:|---:|---:|---:|---:|---:|
| Translated box | MoE-SDF | FPS, K=32 | 10 | 0.01644 | 0.03674 | 0.05837 | 0.95412 | 0.935 |

The reconstruction is close to the box, with larger errors than on the sphere at this short fitting budget. The Chamfer and occupancy values demonstrate evaluation on a non-spherical closed surface; they are not real-dataset results.

![Procedural box ground truth and reconstruction](reports/figures/procedural_box_reconstruction.png)

## Thingi10K sample runs

The exploratory 30-epoch run on `100028` gave MAE 0.00940 for Vanilla and 0.01192 for the full MoE. The table below uses the subsequent 100-epoch scaffold protocol. Training budget, sampling mix, anchor selection and regularization changed between protocols, so the reversal in their ranking has several possible causes.

| Mesh ID | Model | License | Test MAE ↓ | Test RMSE ↓ | Parameters | Chamfer L1 ↓ | Normal consistency ↑ | Grid IoU ↑ | Train sec | Inference ms / 5,000 queries |
|---|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| 100028 | Vanilla MLP | CC BY-SA | 0.00467 | 0.00816 | 33,665 | 0.03231 | 0.75645 | **0.839** | **14.08** | **6.10** |
| 100028 | MoE-SDF | CC BY-SA | **0.00435** | **0.00735** | **13,731** | **0.03036** | **0.77174** | 0.830 | 61.12 | 44.52 |
| 100075 | Vanilla MLP | CC BY | **0.00789** | 0.01153 | 33,665 | **0.05228** | **0.69569** | **0.637** | **14.01** | **5.01** |
| 100075 | MoE-SDF | CC BY | 0.00804 | **0.01124** | **13,731** | 0.05461 | 0.68980 | 0.579 | 63.59 | 49.00 |

On `100028`, MoE-SDF is about 6.8% lower in test MAE than Vanilla and also improves RMSE, Chamfer, and normal consistency; Vanilla has slightly higher grid IoU and is much faster. MoE uses about 59% fewer parameters. On `100075`, MAE and the surface metrics are close or favor Vanilla, while MoE has a slightly lower RMSE. The [official geometry metadata](https://huggingface.co/datasets/Thingi10K/Thingi10K/resolve/main/metadata/geometry_data.csv) reports zero self-intersections and `solid=1` for `100028`, but also three connected components. It reports 439 self-intersections and `solid=0` for `100075`. The current loader accepts `100075` based on watertightness, winding, and positive volume, but self-intersections can make its signed-distance labels and occupancy score unreliable. Treat that row as exploratory. Each result is from one seed and per-object fitting; this sample does not establish generalization across the Thingi10K dataset.

## Compact MoE on real meshes

The full MoE evaluates a residual MLP for each query–anchor pair. The compact model evaluates one MLP per query. It receives the query coordinates, sine and cosine features at two frequencies, and three geometric summaries from nearby anchors (weighted signed tangent distance, absolute tangent distance and root mean squared anchor distance). A Gaussian gate with learned bandwidth and anchor biases blends 32 local experts. The output adds a weighted tangent-plane term and a rank-eight local correction to the global prediction. Both the backbone and the expert parametrization changed in this variant.

We fixed the compact model width by comparing two options on the validation split of `100028` at seed 42. Width 48 reached validation MAE 0.004118 and width 64 reached 0.003746. We kept width 64 on every mesh and seed. Vanilla, the original full MoE and the compact MoE each used 100 epochs of Adam, batch size 512, L1 distance loss and the same cosine learning-rate decay from 0.001 to 0.00002. Both MoEs received identical sets of 32 random anchors for each mesh and seed. We retained the weights with the lowest validation MAE. On `100028`, a second training seed changes initialization, batch order and the sampled anchors while keeping training and validation points fixed.

For an additional clean shape, we selected `100077` (GripperGear, CC BY) before viewing any scores. It was the first ID above `100075` with 100–1,500 faces, one component, a closed solid surface, no recorded self-intersections and a CC BY or CC BY-SA license. The gripper gear is a different part of the same robot-arm design as `100075`. We fit each model separately to this mesh with the settings selected on `100028`. [Geometry metadata](https://huggingface.co/datasets/Thingi10K/Thingi10K/blob/2d5d3b2f3cd3711028ad75b12788c13b25559ec6/metadata/geometry_data.csv) · [Model metadata](https://huggingface.co/datasets/Thingi10K/Thingi10K/blob/2d5d3b2f3cd3711028ad75b12788c13b25559ec6/metadata/input_summary.csv)

After fixing every checkpoint we drew 5,000 fresh queries per mesh, half near the surface and half uniform, plus 5,000 independent reference surface points. Every model saw the same evaluation points. We used a 56³ reconstruction grid, 32³ occupancy grid, and median inference time over ten repeats after two warmups with one CPU thread. Absolute timing and the test draws differ from the earlier scaffold experiment. The `100028` reference occupies only 142 of 32,768 grid locations. A change of a few locations can move its IoU by several percentage points.

| Mesh | Training seed | Model | MAE ↓ | RMSE ↓ | Chamfer L1 ↓ | Normal consistency ↑ | IoU ↑ | ms / 5,000 ↓ |
|---|---:|---|---:|---:|---:|---:|---:|---:|
| 100028 | 42 | Vanilla | 0.00423 | 0.00865 | 0.03430 | 0.7358 | 0.822 | 12.08 |
| 100028 | 42 | Full MoE | 0.00582 | 0.00921 | 0.03573 | 0.7320 | 0.815 | 136.30 |
| 100028 | 42 | Compact MoE | 0.00382 | 0.00611 | 0.02578 | 0.8339 | 0.919 | 8.47 |
| 100028 | 43 | Vanilla | 0.00334 | 0.00733 | 0.03186 | 0.7464 | 0.804 | 11.74 |
| 100028 | 43 | Full MoE | 0.00510 | 0.00877 | 0.03428 | 0.7361 | 0.812 | 140.60 |
| 100028 | 43 | Compact MoE | 0.00421 | 0.00653 | 0.02693 | 0.8192 | 0.899 | 8.33 |
| 100075 | 42 | Vanilla | 0.00770 | 0.01300 | 0.05424 | 0.7030 | 0.545 | 12.77 |
| 100075 | 42 | Full MoE | 0.00786 | 0.01123 | 0.05226 | 0.7145 | 0.570 | 141.48 |
| 100075 | 42 | Compact MoE | 0.00698 | 0.00971 | 0.04952 | 0.7234 | 0.585 | 8.56 |
| 100077 | 42 | Vanilla | 0.00888 | 0.01785 | 0.07001 | 0.6513 | 0.790 | 13.35 |
| 100077 | 42 | Full MoE | 0.00963 | 0.01756 | 0.06939 | 0.6437 | 0.779 | 144.34 |
| 100077 | 42 | Compact MoE | 0.00779 | 0.01278 | 0.06089 | 0.7095 | 0.848 | 8.87 |

The compact model uses 10,411 trainable parameters, compared with 13,731 for the full MoE and 33,665 for Vanilla. Files with all training times, throughput, Chamfer L2 and per-run metrics are available alongside the validation sweep and historical checkpoint re-evaluation. [Complete results](reports/thingi_optimized.csv) · [Width selection](reports/thingi_widths.csv) · [Earlier checkpoints on fresh queries](reports/thingi_scaffold_fresh.csv)

On the gear, the compact model improves every reported reconstruction metric relative to both controls. The seed-42 render recovers part of the outer tooth pattern, although the tooth tips are irregular and the center hole is poorly resolved. On the mounts, the compact reconstruction shows a gap between the long bar and the two small parts that both controls merge. Its IoU improves at both seeds. At seed 43, Vanilla has lower query MAE (0.00334 versus 0.00421) while compact has lower RMSE and surface distance.

On the same fresh test points at seed 42, the earlier fixed-learning-rate full MoE reached MAE 0.00443 and IoU 0.830 on the mounts. Compact reached 0.00382 and 0.919 under the new protocol. On the self-intersecting mesh `100075`, the earlier Vanilla checkpoint retained the highest measured IoU (0.637 versus 0.585 for compact). This mesh has an ambiguous interior. Across the four matched comparisons, compact evaluated 5,000 points in 8.33–8.87 ms, compared with 136.30–144.34 ms for full MoE and 11.74–13.35 ms for Vanilla. Fit times exclude width selection.

![Reference meshes and seed-42 reconstructions](reports/figures/thingi_shapes.png)

*Figure credits.* The top row uses the battery door mounts by northshore (CC BY-SA). The bottom row uses the gripper gear by bentommye (CC BY). The figure shows normalized reference geometry and reconstructed surfaces under matching views. [Battery door mounts, design 33732](https://www.thingiverse.com/thing:33732) · [Gripper gear, design 34829](https://www.thingiverse.com/thing:34829) · [Thingi10K author and license records](https://huggingface.co/datasets/Thingi10K/Thingi10K/blob/2d5d3b2f3cd3711028ad75b12788c13b25559ec6/metadata/contextual_data.csv)

## Geometry ablations on real meshes

We tested two terms in the original full MoE. **Without the tangent plane**, each expert predicts only its learned residual. The residual still receives the anchor normal, local coordinates and expert embedding. **Without the distance penalty**, the gate learns its weights from query–key similarity and temperature alone. The local residual and the tangent plane both remain active. Each variant stores 13,731 parameters. The bandwidth parameter has no effect when the penalty is disabled. These are the two geometric ablations proposed in the [original project plan](https://github.com/halloji1/data_mining_MoE-SDF/blob/3fc97ccf68b343230d96e22c6861fc2474d2af45/README.md#L136-L143).

The battery door mounts (`100028`, seeds 42 and 43) and gripper gear (`100077`, seed 42) give three paired comparisons. Within each comparison, all variants share 32 random anchors, the same initial parameter values, 20,000 training queries and 5,000 validation queries. Each ablated variant was trained for 100 epochs from initialization with the same L1 objective, Adam optimizer and cosine schedule used for the compact study. Each fit kept its best validation-MAE checkpoint. For the full controls, we reused the published checkpoints after checking their settings, anchors and validation MAE. All three variants were scored on the same 5,000 held-out queries per mesh and the same surface evaluation samples as the compact study. Reconstruction uses a 56³ grid and occupancy IoU a 32³ grid.

| Mesh | Seed | Variant | MAE ↓ | RMSE ↓ | Chamfer L1 ↓ | Normal consistency ↑ | IoU ↑ |
|---|---:|---|---:|---:|---:|---:|---:|
| 100028 | 42 | Full MoE | 0.00582 | 0.00921 | 0.03573 | 0.7320 | 0.815 |
| 100028 | 42 | Without tangent plane | 0.00414 | 0.00804 | 0.03239 | 0.7336 | 0.801 |
| 100028 | 42 | Without distance penalty | 0.00465 | 0.00817 | 0.03409 | 0.7393 | 0.821 |
| 100028 | 43 | Full MoE | 0.00510 | 0.00877 | 0.03428 | 0.7361 | 0.812 |
| 100028 | 43 | Without tangent plane | 0.00479 | 0.00911 | 0.03686 | 0.7216 | 0.786 |
| 100028 | 43 | Without distance penalty | 0.00554 | 0.00930 | 0.03659 | 0.7150 | 0.800 |
| 100077 | 42 | Full MoE | 0.00963 | 0.01756 | 0.06939 | 0.6437 | 0.779 |
| 100077 | 42 | Without tangent plane | 0.00827 | 0.01538 | 0.06751 | 0.6133 | 0.797 |
| 100077 | 42 | Without distance penalty | 0.00948 | 0.01852 | 0.07003 | 0.6253 | 0.781 |

Removing the tangent-plane term lowered test MAE in all three pairs. On the mounts, the reconstructed volume overlapped the reference less at both seeds. On the gear, IoU increased from 0.779 to 0.797 while normal consistency fell from 0.6437 to 0.6133. A lower pointwise distance error therefore did not consistently improve the reconstructed surface.

The distance penalty showed a seed-dependent effect on the mounts. Removing it improved all five metrics at seed 42 and worsened all five at seed 43. On the gear, removing it slightly improved MAE and IoU while worsening RMSE, Chamfer L1 and normal consistency. The two meshes and three matched pairs give limited evidence for choosing this term across shapes.

[Full precision results](reports/geometry_ablation.csv) · [Checkpoints and per-run records](reports/artifacts/README.md)

![Reference meshes and seed-42 geometry ablations](reports/figures/geometry_ablation.png)

*Seed 42, same view and scale within each row. Reference geometry and source credits are given in the preceding Thingi10K figure.*

## ShapeNetCore v2 sample runs

We compared Vanilla SDF and the full MoE on five shapes, one from each available category. No raw OBJ passed the initial geometry and size screen across the five local archives. For each reported shape we started from the official 128³ solid voxel grid, block-averaged to 32³, padded with an empty border, and extracted the 0.25 occupancy isosurface. Every reference mesh was closed, consistently wound, positively oriented, and a single connected body. Its axis extents differed from the source OBJ by at most 10% of the OBJ's longest extent. An initial fragmented bowl was excluded before the final comparison. [Model IDs, source revision and SHA-256 hashes](reports/shapenet_inputs.csv) · [ShapeNetCore v2 dataset](https://huggingface.co/datasets/ShapeNet/ShapeNetCore) · [ShapeNet technical report](https://arxiv.org/abs/1512.03012)

Both models used the scaffold's 100-epoch, L1-only settings with seed 42. Per mesh we used 20,000 training queries, 5,000 validation queries and 5,000 held-out queries. Half of each split comes from surface samples perturbed with Gaussian noise of standard deviation 0.02, and half is drawn uniformly from the bounding cube. We selected checkpoints by validation MAE. Marching Cubes extracts the zero level set at 56³, Chamfer L1 sums the mean nearest-point distance in each direction between two sets of 5,000 surface samples, and occupancy IoU compares mesh interiors on a 32³ grid.

| Shape | Test MAE ↓ Vanilla / Full MoE | Chamfer L1 ↓ Vanilla / Full MoE | Grid IoU ↑ Vanilla / Full MoE |
|---|---:|---:|---:|
| Bottle | 0.00369 / **0.00332** | **0.02941** / 0.02950 | **0.962** / 0.961 |
| Bowl | **0.00608** / 0.00645 | **0.04253** / 0.04347 | **0.878** / 0.865 |
| Faucet | 0.00470 / **0.00438** | **0.02750** / 0.02812 | 0.932 / **0.939** |
| Lamp | 0.00432 / **0.00395** | **0.03115** / 0.03117 | **0.994** / 0.989 |
| Mug | 0.00441 / **0.00378** | **0.04175** / 0.04229 | 0.953 / **0.957** |

The full MoE reduced mean test MAE from 0.00464 to 0.00438 (5.7%) and had the lower MAE on four of five shapes. Vanilla had the lower Chamfer L1 on all five in the original evaluation and higher occupancy IoU on three. [Full-precision metrics](reports/shapenet_metrics.csv)

### Why distance MAE and reconstruction can rank the models differently

MAE measures the magnitude error of signed-distance predictions across test queries. Reconstruction depends on where those predictions cross zero. For example, multiplying every SDF prediction by the same positive constant can change MAE while preserving signs and the zero surface. Chamfer responds to the positions of the reconstructed surface points. Grid IoU responds to which grid sites the reconstructed mesh encloses, so small surface shifts can leave IoU unchanged or flip occupancy at nearby sites.

We reevaluated the saved checkpoints on the original test split and averaged each subset's MAE over the five shapes. On the uniform half of the test queries, MAE went from 0.00513 for Vanilla to 0.00436 for the full MoE. On the surface-perturbed half it went from 0.00414 to 0.00439. The overall advantage therefore came from the uniform half of the query mix. In the post-hoc band where the true SDF magnitude was at most 0.01 in normalized coordinates, MAE was 0.00383 for Vanilla and 0.00413 for the full MoE. For the bottle specifically, uniform-query MAE fell from 0.00420 to 0.00332 while the surface-perturbed MAE rose from 0.00318 to 0.00333. This helps explain how its overall field error improved while its reconstruction metrics were nearly tied.

We also recomputed Chamfer L1 on ten new pairs of sampled point sets per shape, using seeds 43–52 and keeping the fitted meshes fixed. The full MoE scored lower in three of ten repeats for the bottle and four of ten for the lamp. The two small margins in the original table are sensitive to surface sampling. The bowl and mug favored Vanilla in all ten repeats, while the faucet favored it in nine. The faucet and mug had higher IoU for the full MoE in the original grid evaluation even with higher Chamfer L1, consistent with occupancy and boundary distances measuring different aspects of the surface.

The results cover five voxel-derived references and one training seed. The protocol measures reconstruction and accuracy on held-out points from the same fitted shape.

## Anchor-sampling ablation

| Sampler | Test MAE ↓ | Test RMSE ↓ | Chamfer L1 ↓ | Grid IoU ↑ |
|---|---:|---:|---:|---:|
| Uniform random | 0.00664 | 0.01531 | 0.02541 | 1.000 |
| Farthest-point sampling | 0.00261 | 0.00571 | 0.02493 | 1.000 |
| K-means representatives | **0.00221** | **0.00514** | 0.02515 | 1.000 |
| Curvature-aware coverage | 0.00357 | 0.00791 | 0.02518 | 1.000 |

K-means gave the lowest SDF error in this short, single-seed sphere run; FPS was close. The curvature proxy did not help on the smooth sphere. These results are exploratory because they use only 10 epochs and one shape/seed.

![Sampling ablation](reports/figures/sphere_sampling.png)

## Attention scaling

The benchmark evaluates 128 points with 256 features. Speedup is the ratio of exact latency to cached linear latency.

| Experts K | Cache build ms | Exact query ms | Linear query ms | Speedup after cache | Approximation MAE |
|---:|---:|---:|---:|---:|---:|
| 8 | 0.099 | 0.427 | 0.452 | 0.95× | 0.04734 |
| 32 | 0.136 | 0.512 | 0.449 | 1.14× | 0.03726 |
| 128 | 0.287 | 0.791 | 0.435 | 1.82× | 0.04197 |
| 512 | 0.767 | 1.899 | 0.435 | 4.37× | 0.03812 |
| 1,024 | 1.464 | 3.665 | 0.451 | 8.13× | 0.03925 |
| 2,048 | 3.158 | 7.070 | 0.492 | 14.38× | 0.03640 |

Across these expert counts, cached linear queries took 0.42–0.50 ms on this CPU. At 2,048 experts the cached linear query was 14.38× faster than the exact query. Building the cache took 3.16 ms, bringing a first batch to about 3.65 ms. Exact and linear latencies at 8 and 16 experts differed by at most 0.03 ms. The trained sphere comparison above used a larger batch and four times as many features, which changes the cost of the linear query.

![Attention scaling](reports/figures/attention_scaling.png)

## Limitations and next work

- The Thingi10K studies cover three accepted meshes, including one with 439 reported self-intersections. The ShapeNetCore study covers five voxel-derived references. Pooling limits the detail of those reference surfaces. [ShapeNetCore access terms](https://huggingface.co/datasets/ShapeNet/ShapeNetCore)
- Experiments fit one shape at a time and split query points from that same shape. They measure per-shape reconstruction, not generalization to unseen objects or categories.
- The sphere sampling comparison uses one seed and ten epochs. The compact study repeats training on `100028` at two seeds. The other two meshes use one training seed each.
- With a fixed random projection, the linear approximation produced MAE between 0.035 and 0.048 across the untrained expert budgets. The speedup at 2,048 experts applies to batches of 128 and depends on feature count, hardware, and reuse of the cache.
- Surface distances use finite samples, normal consistency uses nearest sampled points, and volumetric IoU uses a coarse grid. None should be read as an exact continuous-surface metric.
- All reported runs used a CPU. GPU memory and throughput were outside the scope of these runs.

## Reproduction

The Thingi10K and procedural sample meshes are bundled with the repository. Reproducing the ShapeNetCore runs requires approved access to the five category ZIPs. The published checkpoints and per-run measurements can be browsed or downloaded before starting a new run. [Input meshes](data/README.md) · [Experiment files](results/README.md)

```bash
python experiments.py --suite architecture --epochs 30 --seed 42 \
  --attention-features 1024 --lr 0.0005 --output-dir results/final_sphere_study_v2
python experiments.py --suite sampling --epochs 10 --seed 42 \
  --attention-features 256 --lr 0.001 --output-dir results/final_sampling_study
python benchmark_sphere_timing.py --checkpoint-dir results/final_sphere_study_v2 \
  --output-dir results/sphere_timing
python experiments.py data/test_cases/procedural_box.npz --model moe --sampler fps \
  --epochs 10 --seed 42 --attention-features 256 --lr 0.001 \
  --output-dir results/procedural_box
python reproduce_thingi_framework.py
python optimize_thingi.py --scaffold-dir results/thingi10k_scaffold_aligned
python plot_thingi_results.py
python ablate_geometry.py --jobs 3
python plot_thingi_results.py --ablation
```

To reproduce the ShapeNetCore fits, follow the [ShapeNetCore commands in the README](README.md#shapenetcore-v2-sample-runs).

The CSV files alongside this report contain the full metrics for these runs: [`sphere_architecture.csv`](reports/sphere_architecture.csv), [`sphere_sampling.csv`](reports/sphere_sampling.csv), [`attention_scaling.csv`](reports/attention_scaling.csv), [`procedural_box.csv`](reports/procedural_box.csv), and [`thingi10k.csv`](reports/thingi10k.csv). The downloadable run archives contain the saved checkpoints, metrics, training histories and reconstructed meshes. Extraction and evaluation instructions accompany them. [Experiment archives](reports/artifacts/README.md)
