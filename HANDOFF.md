# MoE-SDF 小组交接

**交接日期：2026 年 12 月 5 日。** 本次作业比较了 Vanilla、完整 MoE 和紧凑型 MoE 在单个网格上的距离预测与表面重建。球体、程序生成的长方体、Thingi10K 对比和两项几何消融都已完成。答辩或交作业时先看[最终报告](REPORT.md)。

## 从哪里找文件

| 想做什么 | 打开哪里 |
|---|---|
| 查实验到底用了哪些输入 | [7 个 NPZ 网格、原作者和用途](data/README.md)。6 个来自 Thingi10K，另有 1 个长方体。球体由代码生成。 |
| 查报告里的数值 | [三种模型的 12 次拟合](reports/thingi_optimized.csv) · [两项几何消融的 9 条记录](reports/geometry_ablation.csv) · [重建对照图](reports/figures/thingi_shapes.png) |
| 查某次训练的设置、权重或预测网格 | [逐次实验索引](results/README.md)。例如[齿轮的 Compact MoE](results/published/optimized_thingi/100077-42-compact64/)包含配置、逐轮损失、测试指标、检查点和 PLY 文件。 |
| 一次下载整组实验 | [ZIP 与逐文件校验清单](reports/artifacts/README.md)。三个 ZIP 的内容也已展开到 `results/published/`，可以逐个浏览。 |

## 复核和复跑

从仓库根目录使用 Python 3.11，按 [README 的安装步骤](README.md#install) 配好环境。克隆仓库后即可使用随附网格。下面的命令会核对数据、运行测试，并用交付的网格与重建结果重画消融图，无需重新训练。

```bash
(cd data && shasum -a 256 -c SHA256SUMS)
python -m pytest -q
python plot_thingi_results.py --ablation --root results/published/geometry_ablation --output results/check/geometry_ablation.png
```

要从头训练两项消融，可运行下列命令。它用三个已发布的完整 MoE 作对照，重新训练六个变体，输出到独立目录。首次运行使用空目录；相同命令再次运行会复用其中已经训练完成的检查点。

```bash
python ablate_geometry.py --reference results/published/optimized_thingi --output results/recheck_geometry --jobs 3
```

## 汇报时注意

- 在齿轮 `100077`（种子 42）上，紧凑型 MoE 的 MAE 为 0.00779、IoU 为 0.848，Vanilla 为 0.00888、0.790。在支架 `100028` 上，紧凑型的 IoU 在两个种子下都更高，MAE 则在种子 43 下由 Vanilla 领先。[逐组对比](REPORT.md#compact-moe-on-real-meshes)
- 去掉切平面项后，三个配对实验的 MAE 都下降，支架上的 IoU 在两个种子下都下降，齿轮上的 IoU 上升。去掉注意力距离惩罚后，支架在两个种子下的五项指标变化方向相反。[消融表和重建图](REPORT.md#geometry-ablations-on-real-meshes)
- 所有真实网格实验都是逐个形状拟合，在同一形状上留出查询点测试。`100075` 有 439 处已知自交，只作探索性参考。性能数字来自 CPU；按小组安排，本次没有开展 GPU 性能测试。

## ShapeNetCore 接手事项

12 月 3 日核对时，已登录的账号仍需向发布方申请访问。截至本次交接，报告中没有 ShapeNetCore 的训练结果。已经获批的组员可以用自己的账号从官方页面获取样本。[ShapeNetCore](https://huggingface.co/datasets/ShapeNet/ShapeNetCore) · [官方归档](https://huggingface.co/datasets/ShapeNet/ShapeNetCore-archive)

获批后，记录数据版本、类别和模型 ID，将选定网格转换为含 `vertices`（三列顶点坐标）和 `facets`（三列整数三角面索引）的 NPZ，以模型 ID 命名，放到本地 `data/shapenet/`。下列命令接受一个 NPZ 路径，在同一形状上复用原框架的 100 轮设置比较 Vanilla 和完整 MoE。把示例中的 `MODEL_ID` 替换为实际文件名。

```bash
python reproduce_thingi_framework.py data/shapenet/MODEL_ID.npz
```

加载器会检查封闭性、面朝向是否一致和体积是否为正。记录被拒绝的样本及原因。运行记录写入 `results/thingi10k_scaffold_aligned/` 下以模型 ID 命名的子目录。将新的配置和指标按 ShapeNetCore 单独汇入报告，原始网格按获批条款保存在本地。
