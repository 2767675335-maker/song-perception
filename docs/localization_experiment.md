# 早期中心定位消融记录

该单类 Car 实验把中心残差损失权重从 1.0 改为 1.5。随机帧划分的 Moderate 3D AP_R40 从 88.5647% 变为 88.3701%，该配置曾作为中心定位的历史对照。

单类配置、训练和专用启动器已移入项目回收目录。方法、指标、训练日志和配置已写入论文资料。[历史证据](../writing/thesis/legacy_car_evidence/README.md)

现行三类行人定位研究使用对应三类权重、训练候选、验证集和融合评估入口。[三类报告](three_class_linux.md) · [模型终选](final_model_selection.md)
