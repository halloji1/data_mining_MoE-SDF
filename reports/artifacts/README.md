# Saved runs

[Reported runs](reported-runs.zip) contains the fitted models behind the report, including the compact width-selection trial. [Exploratory runs](exploratory-runs.zip) contains earlier experiments. The final comparison tables and figures used in the report are available in [reports](../) and [figures](../figures/).

| Archive | Files | Compressed bytes | Contents |
|---|---:|---:|---|
| Reported runs | 147 | 3,940,706 | 26 self-contained checkpoints, 26 configurations, 26 training histories and 25 reconstructed surfaces |
| [Geometry ablations](geometry-ablation.zip) | 65 | 876,743 | 9 checkpoints, 9 reconstructions, 9 training histories, per-run settings and metrics, and the shared protocol |
| Exploratory runs | 78 | 2,675,185 | 12 configurations, histories and reconstructions with 4 self-contained checkpoints and 8 earlier weight dictionaries |

### Reported experiments

All archive paths are relative to the project root and begin with `results/`.

| Folder under `results/` | Runs and outputs |
|---|---|
| `optimized_thingi/` | 12 final compact, full MoE and Vanilla fits across four mesh/seed pairs. Each has a checkpoint, configuration, per-epoch CSV, metrics on fresh query points and a predicted PLY. The thirteenth run is the width-48 validation candidate and contains its checkpoint, configuration and training history. |
| `thingi10k_scaffold_aligned/` | Four fixed-learning-rate Vanilla and full MoE fits on meshes 100028 and 100075. Historical metrics are stored beside the weights. Scores on the newer query set are in `optimized_thingi/scaffold_fresh.csv`. |
| `final_sphere_study_v2/` | Four sphere architecture fits and their original measurements. The corrected timing measurements are in [sphere_architecture.csv](../sphere_architecture.csv) and [attention_scaling.csv](../attention_scaling.csv). |
| `final_sampling_study/` | Four sphere runs comparing anchor samplers. |
| `procedural_box/` | One MoE fitted to the generated box using FPS anchors, with its checkpoint, metrics and reconstructed surface. |

### Geometry ablations

The ablation study compares the full MoE with two variants. One removes the tangent-plane term from each expert's output. The other removes the spatial distance penalty from the attention scores. Each of the three mesh/seed groups uses the corresponding full-model checkpoint from the optimization study as its control. Six additional fits cover the two variants on the battery door mounts at seeds 42 and 43 and the gripper gear at seed 42. [Per-run comparison](../geometry_ablation.csv)

Predicted surfaces use normalized coordinates. The per-epoch CSVs record validation MAE and training losses. The earlier pipeline also saved 13 PNG loss curves in the reported archive. The optimized fits use their CSVs as the curve data. The report's timing benchmark uses freshly constructed matched models for the expert-count sweep.

The exploratory archive includes the 30-epoch Thingi10K comparison in `thingi10k/`, the first sphere architecture suite in `final_sphere_study/`, the original attention timing sweep in `final_attention_scaling/`, and four earlier linear-attention configurations in `linear_*/`. The eight older sphere and linear `model.pt` files hold plain state dictionaries from those implementations.

### Check and use the files

From the project root, verify the archive and file-list hashes, then extract the reported files into a new directory. The [inventory](FILES.csv) lists every member, its byte count and its SHA-256 hash.

```bash
(cd reports/artifacts && shasum -a 256 -c SHA256SUMS)
export SDF_RUN_DIR="$(mktemp -d)"
unzip -q reports/artifacts/reported-runs.zip -d "$SDF_RUN_DIR"
```

After installing the project requirements, query the compact model for the gripper gear at the origin and one other point in normalized coordinates.

```bash
python - <<'PY'
import os
from pathlib import Path
import torch
from models import load_model_checkpoint

folder = Path(os.environ["SDF_RUN_DIR"]) / "results/optimized_thingi/100077-42-compact64"
model = load_model_checkpoint(folder / "checkpoint.pt").eval()
with torch.no_grad():
    print(model(torch.tensor([[0., 0., 0.], [0.8, 0., 0.]])))
PY
```

To regenerate the real-mesh metrics, download the inputs from the pinned Thingi10K revision and evaluate the extracted weights. This writes new measurements into the extracted copy. The commands use the same geometry and query seeds as the report. Latency depends on the machine.

```bash
python download_thingi_samples.py
python download_thingi_samples.py --confirmation-only
python optimize_thingi.py --stage evaluate \
    --output "$SDF_RUN_DIR/results/optimized_thingi" \
    --scaffold-dir "$SDF_RUN_DIR/results/thingi10k_scaffold_aligned"
```

To re-evaluate the saved ablations, extract their archive beside the reported runs and use the optimized checkpoints in the extracted copy as the full-model references. The run uses each `fit.json` record to resume from the saved weights.

```bash
unzip -q reports/artifacts/geometry-ablation.zip -d "$SDF_RUN_DIR"
python ablate_geometry.py --output "$SDF_RUN_DIR/results/geometry_ablation" \
    --reference "$SDF_RUN_DIR/results/optimized_thingi"
```

### Source attribution

The project normalized source meshes, sampled surface locations and normals, fitted per-shape models, and extracted predicted zero surfaces with Marching Cubes. The following source credits and license labels accompany the sampled geometry and reconstructed assets derived from each model.

| Thingi10K ID | Source component | Creator | License and source design |
|---|---|---|---|
| 100028 | `battery_door_mounts.stl` | northshore | CC BY-SA · [Full ABS RC plane with brushless electric motor](https://www.thingiverse.com/thing:33732) |
| 100075 | `ArmFront_v3.stl` | bentommye | CC BY · [Micro Robot arm](https://www.thingiverse.com/thing:34829) |
| 100077 | `GripperGear.stl` | bentommye | CC BY · [Micro Robot arm](https://www.thingiverse.com/thing:34829) |

The dataset records license families for each source component and author names for each design. [Thingi10K file and license records](https://huggingface.co/datasets/Thingi10K/Thingi10K/blob/2d5d3b2f3cd3711028ad75b12788c13b25559ec6/metadata/input_summary.csv) · [Thingi10K design credits](https://huggingface.co/datasets/Thingi10K/Thingi10K/blob/2d5d3b2f3cd3711028ad75b12788c13b25559ec6/metadata/contextual_data.csv)
