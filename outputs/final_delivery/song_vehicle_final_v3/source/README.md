# Song：汽车二维与三维检测

使用 PointPillars 检测 LiDAR 点云中的三维 Car，使用 YOLOv8n 检测图像中的二维 Car。两套模型均已在 Ubuntu 20.04 / GTX 1060 6GB 上完成80轮训练，完成统一二维评价与同机GPU测速，支持推理、可视化和本地数据审计。最终归档、离线展示及统一演示命令见 [最终交付说明](docs/final_delivery.md)。

## 当前基线

| 指标（Car，IoU=0.7） | Easy | Moderate | Hard |
| --- | --- | --- | --- |
| 3D AP_R40（%） | 96.2541 | 88.5647 | 85.7122 |
| BEV AP_R40（%） | 97.0842 | 94.4885 | 92.2618 |

训练5984帧、验证1497帧，来自KITTI 7481帧的固定随机80/20帧划分。帧ID无交叉，增强数据库只含训练帧；尚未确认场景/采集序列独立性。成绩不是官方测试榜成绩，不能直接与采用其他划分的论文比较。

权重：`external/OpenPCDet/output/custom_models/song_pointpillar_car/thesis_pp_car/ckpt/checkpoint_epoch_80.pth`。这是最终轮，尚未证明是最佳轮。只支持Car，不含行人、车道线、路面箭头。

## 使用已有模型

在项目根目录、可访问显卡的普通终端执行：

```bash
source scripts/activate_song.sh
# 检查输入，不运行GPU推理
python scripts/predict_pointcloud.py --input data/processed/kitti_format/training/velodyne/000003.bin --dry-run
# 检测一帧，不需要真实标签和相机图像
python scripts/predict_pointcloud.py --input data/processed/kitti_format/training/velodyne/000003.bin --score-thresh 0.5
# 本地训练数据与已保存结果的CPU审计
python tools/audit_vehicle_project.py
# 独立重新评估；默认新建带时间戳的评估子目录
python scripts/eval_pointpillars.py --workers 0 --execute
```

推理输入为KITTI风格的非空float32 N×4 `.bin` 或浮点N×4 `.npy`，单位米，x前、y左、z上，第四列强度。输出JSON三维框位于LiDAR坐标系。不同传感器必须先确认坐标、强度与训练数据相符。完整用法、输出格式及验证边界见 [车辆检测使用说明](docs/vehicle_detection.md)。

## 查看已有分析

- `outputs/vehicle_analysis/`：训练曲线、误检漏检统计与案例。
- `outputs/detection_visualization_epoch80/`：相机投影与鸟瞰图。
- `outputs/project_audit/audit.json`：完整性检查与权重SHA256。

可用CPU重新生成已有预测的分析和可视化：

```bash
python tools/analyze_vehicle_results.py
python tools/visualize_predictions.py --score-thresh 0.5
python -m unittest discover -s tests -v
```

这里的分析与可视化读取保存结果，不会重新运行模型。

## 环境、训练和迁移

本机实际训练环境为Python 3.10、PyTorch 2.5.1+cu124、spconv-cu120 2.3.6，batch size=1、workers=0。环境与训练见 [本机训练说明](docs/local_training.md)。

Windows 11 / RTX 3050 6GB通过WSL2 Ubuntu 22.04使用，见 [Windows训练指南](docs/windows_training.md)。迁移工具 `tools/export_training_bundle.py` 默认面向重新训练，不包含已训练模型结果；不能将其误作包含权重的部署包。

后续改进与尚未验证的能力见 [项目改进记录](docs/project_improvements.md)。

## YOLOv8二维检测

两套模型使用同一帧划分。YOLOv8n 已完成80轮训练和1497帧评价，固定最终轮 last.pt。统一 KITTI 二维 Car IoU=0.7 AP_R40：PointPillars 99.4189 / 95.6789 / 95.2881%；YOLOv8n 98.9350 / 96.3647 / 93.5009%（Easy / Moderate / Hard）。标准YOLO mAP与KITTI 3D AP_R40不同。详见 [YOLOv8使用说明](docs/yolo_detection.md) 与 [统一KITTI二维评价说明](docs/unified_2d_evaluation.md)。

## 规范测速

已完成同100帧、预热10次、各重复3遍的GPU测速，batch1 FP32。PointPillars总处理均值68.294ms（14.64FPS），YOLOv8n 19.357ms（51.66FPS）。包括读入、预处理、网络和后处理，不含绘图、写盘与传感器采集。两种任务及计算量不同。计时边界与显存口径见 [测速说明](docs/benchmark_detection.md)。

## 同帧检测展示

已使用两套模型的真实预测生成8帧同帧对比：`outputs/yolo_pipeline/20261118-182601-197559/visual_comparison/index.html`。左为真实标签，中为PointPillars，右为YOLOv8n。详见 [同帧对比说明](docs/visual_comparison.md)。song 与 song-yolo 独立环境均已完成真实GPU训练和测速。

## 交互式点云查看器

已生成8帧离线三维点云及真实/预测框查看页面：`outputs/pointcloud_viewer/epoch80/index.html`，支持旋转缩放、平移、换帧、阈值和框开关、导出PNG。无模型推理、无需联网。实际浏览器显示待桌面验收；数据和交互脚本检查通过。见 [点云查看器说明](docs/pointcloud_viewer.md)。

项目数据范围已按用户确认统一为公开KITTI，不要求自行采集或标注点云。

统一入口端到端验收：在普通GPU终端运行 `python scripts/validate_demo.py`，依次执行同帧三维/二维推理、输出检查和对比图生成。2026-11-19已通过000003帧真实GPU验收，对比页面在 `outputs/demo_acceptance/1795055774730790333/index.html`；详见 [验收说明](docs/demo_acceptance.md)。
