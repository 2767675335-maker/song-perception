# 固定序列划分实验记录

三类检测继续使用按行驶序列隔离的 5,277／1,218／986 帧划分。每行新实验记录模型、初始化、配置、训练帧摘要、权重摘要、验证指标、验证工作点误检漏检及最终留出结果。

| 项目 | 记录要求 |
| --- | --- |
| 数据与模型 | 帧列表摘要、类别映射、网络配置和权重 SHA-256 |
| 训练 | 环境、batch、学习率、轮次、实际运行名和日志 |
| 验证 | 三类 Moderate AP_R40、行人 TP／FP／FN、召回率和精确率 |
| 决策 | 同口径对照、误检预算、类别回归和选定阈值 |
| 留出 | 最终方案确定后的一次评价及固定参数 |

早期单类序列实验的汽车 Moderate 3D AP_R40 为 80.0131%，其协议及原始报告保存在论文历史证据中。[历史报告](../writing/thesis/legacy_car_evidence/outputs/sequence_results/pointpillars_epoch80/report.md)

现行模型对照持续记入对应文档和论文资料。[三类实验](three_class_linux.md) · [终选记录](final_model_selection.md)
