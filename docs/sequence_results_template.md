# 序列隔离实验记录模板

状态：PointPillars第80轮训练与1218帧验证完成，结果已核对；新YOLO及保留测试待完成。未完成项统一填写“待测”，不要用旧随机划分结果填入此表。

## 固定实验条件

| 项目 | 计划值 | 完成后记录 |
| --- | --- | --- |
| 数据 | KITTI object，共7481帧 | 数据及来源摘要 |
| 分组 | drive完整分组，种子666 | experiment.json与划分SHA256 |
| train / val / holdout | 5277 / 1218 / 986帧 | 83 / 31 / 27条drive，交集0 |
| 类别 | Car | 实际模型类别 |
| PointPillars初始化 | 从头训练，原基线网络与损失 | 归档有效配置与初始状态 |
| YOLO初始化 | 原始COCO yolov8n.pt | 实际预训练权重SHA256 |
| 训练 | 各80轮，种子666 | 开始、结束时间，是否中断/恢复 |
| 模型选择 | 固定第80轮 | 权重路径及SHA256 |
| PP / YOLO batch | 1 / 4，workers0 | 实际值 |
| 环境 | song / song-yolo | Python、torch、CUDA、库版本及显卡 |

## 验证集结果（1218帧）

Car IoU=0.7，KITTI AP_R40，单位%。

| 模型与指标 | Easy | Moderate | Hard | 报告及权重来源 |
| --- | --- | --- | --- | --- |
| PointPillars 3D | 88.1747 | 80.0131 | 72.7521 | outputs/sequence_results/pointpillars_epoch80/report.json |
| PointPillars BEV | 95.5745 | 90.5356 | 85.0584 | outputs/sequence_results/pointpillars_epoch80/report.json |
| PointPillars投影二维 | 95.9941 | 91.9217 | 88.3868 | outputs/sequence_results/pointpillars_epoch80/report.json |
| YOLOv8n统一KITTI二维 | 待测 | 待测 | 待测 | 待测 |

标准YOLO Precision、Recall、mAP50、mAP50–95另表记录，不与KITTI指标混用。完整预测覆盖应与val.txt一致，GT、忽略规则及评价代码摘要需要核对。

## 保留测试结果（986帧）

实验选择冻结后填写：冻结日期、两套权重SHA256、评价配置和代码摘要。保留测试不用于选择轮次、模型、阈值或进一步调参。

| 模型与指标 | Easy | Moderate | Hard | 报告来源 |
| --- | --- | --- | --- | --- |
| PointPillars 3D | 待测 | 待测 | 待测 | 待测 |
| PointPillars BEV | 待测 | 待测 | 待测 | 待测 |
| PointPillars投影二维 | 待测 | 待测 | 待测 | 待测 |
| YOLOv8n统一KITTI二维 | 待测 | 待测 | 待测 | 待测 |

如果根据保留测试表现继续调整实验，需标记测试集参与开发，不能继续将其称为未参与选择的测试结果。

## 新权重测速与展示

测速计划沿用batch1 FP32、同100帧、预热10次、重复3次。填入实际选帧、GPU、输入尺寸、预处理路径和计时边界；本实验未测速前，不能复用旧权重测速数字。

| 模型 | pipeline均值ms | 中位数ms | P95 ms | 串行FPS | PyTorch峰值已分配MiB |
| --- | --- | --- | --- | --- | --- |
| 新PointPillars | 待测 | 待测 | 待测 | 待测 | 待测 |
| 新YOLOv8n | 待测 | 待测 | 待测 | 待测 | 待测 |

展示记录包括：预测来源、阈值、帧ID、选样方法和图像路径。普通演示日志不作为规范测速；诊断案例需说明是否按误差筛选。

## 结论填写原则

描述新协议内部的验证及保留测试表现、误检漏检类型与当前计算开销。新旧划分同时改变训练数量和序列分布，不把AP差值归因于网络改进。drive隔离不等于地理隔离；新holdout已在过去基线开发中出现，不是外部盲测。若无法得到某项有效结果，保留待测和原因，不代填。
