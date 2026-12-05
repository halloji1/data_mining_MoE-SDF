# 实验用网格

[test_cases/](test_cases/) 包含六个来自 Thingi10K 的网格和一个程序生成的长方体。复现主要模型对比使用 `100028`、`100075` 和 `100077`，其中 `100075` 只作探索性分析。每个 NPZ 文件包含顶点坐标 `vertices`（每行三个坐标）和三角面 `facets`（每行三个顶点索引）。各模型的结果见[项目报告](../REPORT.md)。

## Thingi10K 样本和作者

| 仓库文件 | 原始设计文件名 | 作者与设计 | 原作许可 | 本项目中的用途 |
|---|---|---|---|---|
| [100026.npz](test_cases/100026.npz) | `battery_and_controller_housing_-_V3_-_1300mAhr_battery.stl` | [northshore，33732][plane] | CC BY-SA | 输入检查，未通过 |
| [100027.npz](test_cases/100027.npz) | `battery_cover_-_1300mAhr_battery.stl` | [northshore，33732][plane] | CC BY-SA | 输入检查，未通过 |
| [100028.npz](test_cases/100028.npz) | `battery_door_mounts.stl` | [northshore，33732][plane] | CC BY-SA | 电池舱门支架，用于选取模型宽度、对比训练和消融实验 |
| [100037.npz](test_cases/100037.npz) | `tail_wheel_bracket_-_V3.stl` | [northshore，33732][plane] | CC BY-SA | 输入检查，未通过 |
| [100075.npz](test_cases/100075.npz) | `ArmFront_v3.stl` | [bentommye，34829][arm] | CC BY | 机械臂前部，通过输入检查，但上游记录了 439 处自交，内外判断和 IoU 有不确定性 |
| [100077.npz](test_cases/100077.npz) | `GripperGear.stl` | [bentommye，34829][arm] | CC BY | 夹爪齿轮，预先按网格质量筛选，用于确认结果和消融实验 |

[plane]: https://www.thingiverse.com/thing:33732
[arm]: https://www.thingiverse.com/thing:34829

这六个文件由 Thingi10K 以 NPZ 格式发布，本仓库保留上游文件的全部原始字节。数据集由 Qingnan Zhou 和 Alec Jacobson 整理。各文件沿用表中原作的许可，转载时须注明作者；发布适用 CC BY-SA 的改编作品时还须按相同许可共享。上游元数据记录了许可类别，未列具体版本号。[数据集及引用信息](https://huggingface.co/datasets/Thingi10K/Thingi10K) · [Creative Commons 许可类别说明](https://creativecommons.org/share-your-work/cclicenses/)

样本固定在 Thingi10K 修订 `2d5d3b2f3cd3711028ad75b12788c13b25559ec6`。下列上游记录分别提供可下载文件、原始文件名与设计 ID、作者与许可，以及网格质量指标。[NPZ 文件目录](https://huggingface.co/datasets/Thingi10K/Thingi10K/tree/2d5d3b2f3cd3711028ad75b12788c13b25559ec6/npz) · [文件记录](https://huggingface.co/datasets/Thingi10K/Thingi10K/blob/2d5d3b2f3cd3711028ad75b12788c13b25559ec6/metadata/input_summary.csv) · [设计与署名](https://huggingface.co/datasets/Thingi10K/Thingi10K/blob/2d5d3b2f3cd3711028ad75b12788c13b25559ec6/metadata/contextual_data.csv) · [几何指标](https://huggingface.co/datasets/Thingi10K/Thingi10K/blob/2d5d3b2f3cd3711028ad75b12788c13b25559ec6/metadata/geometry_data.csv)

## 程序生成的样本

[procedural_box.npz](test_cases/procedural_box.npz) 由本项目的 [demo_mesh.py](../demo_mesh.py) 生成，包含 8 个顶点和 12 个三角面。它用于检查训练、表面重建和坐标还原能否正确处理平移过的长方体。

## 核对样本或重新获取文件

从仓库根目录运行下面的命令可以核对全部七个文件。[SHA256SUMS](SHA256SUMS) 中的路径相对于本目录。

```bash
(cd data && shasum -a 256 -c SHA256SUMS)
```

如果需要重新获取文件，以下两条下载命令分别获取最初的五个 Thingi10K 样本和后来选定的齿轮。最后一条重新生成长方体。

```bash
python download_thingi_samples.py
python download_thingi_samples.py --confirmation-only
python demo_mesh.py
```
