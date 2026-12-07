# 实验结果

`published/` 展开了三个归档中的 290 个文件。可以直接在 GitHub 查看每轮训练的 CSV、每次评估的 JSON 和配置，也可以单独下载模型权重与重建网格。

| 实验 | 指标 | 运行记录 |
|---|---|---|
| ShapeNetCore 五个形状 | [10 次拟合的指标](../reports/shapenet_metrics.csv) | [分析与复跑](../REPORT.md#shapenetcore-v2-sample-runs) |
| Thingi10K 三种架构对比 | [12 次拟合的测试误差、重建质量与耗时](published/optimized_thingi/metrics.csv) · [验证集选宽度](published/optimized_thingi/width_selection.csv) | [模型、训练曲线和预测网格](published/optimized_thingi/) |
| 几何消融 | [9 组完整 MoE、移除切平面项或移除距离惩罚的比较](published/geometry_ablation/metrics.csv) | [实验协议、训练日志和检查点](published/geometry_ablation/) |
| 原框架的 Thingi10K 基准 | [原测试点](../reports/thingi10k.csv) · [同一批新测试点上的复评](published/optimized_thingi/scaffold_fresh.csv) | [100 轮训练记录](published/thingi10k_scaffold_aligned/) |
| 球体架构与注意力速度 | [四种架构](../reports/sphere_architecture.csv) · [不同专家数的查询及缓存耗时](../reports/attention_scaling.csv) | [球体模型及其原始运行记录](published/final_sphere_study_v2/) |
| 采样与程序生成网格 | [球体锚点采样](../reports/sphere_sampling.csv) · [长方体重建](../reports/procedural_box.csv) | [采样实验](published/final_sampling_study/) · [长方体实验](published/procedural_box/) |

例如，齿轮网格 `100077` 在种子 42 下，紧凑型 MoE 的测试 MAE 为 0.00779，IoU 为 0.848。对应的单次运行同时保存了完整精度的分数、逐轮验证误差、训练权重和预测表面。[指标 JSON](published/optimized_thingi/100077-42-compact64/fresh_metrics.json) · [训练曲线 CSV](published/optimized_thingi/100077-42-compact64/training_history.csv) · [检查点](published/optimized_thingi/100077-42-compact64/checkpoint.pt) · [重建 PLY](published/optimized_thingi/100077-42-compact64/reconstructed_mesh.ply) · [实物网格对比图](../reports/figures/thingi_shapes.png)

球体架构表和注意力速度表使用修正缓存行为后的单 CPU 线程计时。早期球体拟合、线性注意力试验和 30 轮真实网格拟合也保存在 `published/`，可按目录核对历史结果。网格 `100075` 有自交，涉及内外判断的分数请结合报告解读。[全部实验目录](published/) · [最终报告](../REPORT.md)

按实验批量下载可使用下列 ZIP。清单中的路径以 `results/` 开头，对应本页的 `published/` 目录，每个文件都有 SHA-256 可供核对。[主要实验](../reports/artifacts/reported-runs.zip) · [几何消融](../reports/artifacts/geometry-ablation.zip) · [早期探索](../reports/artifacts/exploratory-runs.zip) · [逐文件清单](../reports/artifacts/FILES.csv) · [归档校验和](../reports/artifacts/SHA256SUMS) · [加载示例及网格作者署名](../reports/artifacts/README.md)
