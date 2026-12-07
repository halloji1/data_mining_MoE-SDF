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

## ShapeNetCore 实验

12 月 5 日完成了五个类别各一个形状的配对实验。Vanilla 和完整 MoE 各训练 100 轮。完整 MoE 的平均测试 SDF MAE 下降 5.7%，优势主要来自包围盒内均匀采样的那一半测试点。Vanilla 在原始评估中五个形状的 Chamfer L1 都更低，其中瓶子和灯的微小差距会随表面重新采样而改变。 [结果与分析](REPORT.md#shapenetcore-v2-sample-runs) · [逐项指标](reports/shapenet_metrics.csv)

已获批的组员可按 README 用自己的类别 ZIP 重建参考网格并复跑。输入清单记录了类别、模型 ID、版本和校验值，转换后的网格及训练产物保存在本地。 [复跑命令](README.md#shapenetcore-v2-sample-runs) · [输入清单](reports/shapenet_inputs.csv)
