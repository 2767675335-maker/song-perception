# Song：智能驾驶目标检测与车道线识别

> **当前正式版本（2026-12-26 统一口径）**  
> - **3 类 3D 检测**：**`5-Arch 16-Way` 3D WBF（新增 `Painted Part-A²-Free` `0.05m`）+ `Y11m+COCO_Y26m RescueUnion` 2D 软路由**，KITTI Val **`86.61%`** / 冻结 Holdout **`81.22%`**（`Ped 70.07%`），锁定配置见 [configs/ensemble_5arch_16way_lock.yaml](configs/ensemble_5arch_16way_lock.yaml)。  
> - **昼夜车道线识别**：白天论文新冠军 **Stage 10 六模型异构共识**（`0.7595 / 0.7692`），工程默认 `high_quality` 为 Stage 9（`0.7500`）；夜间为 **`CLRerNet DLA-34`**（`0.7532`）。  
> - **演示界面**：**FSD v15** 三维实景回放（`tools/reality_view.html`，离线合成预览位于 `outputs/preview_fsd_v15_synthetic.html`）。  
> - **最新总览**：[阶段交接记录](docs/HANDOFF_20261223.md) · [答辩总览](docs/defense_20270110_summary.md) · [论文实验汇总](writing/thesis/perception_experiments_summary.md) · [项目文件清单](docs/项目文件清单.md)。路面箭头检测暂停。

---

## 历史 Car 基线与旧说明（2026-11 存档）

使用 PointPillars 检测 LiDAR 点云中的三维 Car，使用 YOLOv8n 检测图像中的二维 Car。两套模型均已在 Ubuntu 20.04 / GTX 1060 6GB 上完成80轮训练，完成统一二维评价与同机GPU测速，支持推理、可视化和本地数据审计。最终归档、离线展示及统一演示命令见 [最终交付说明](docs/final_delivery.md)。

## 当前基线

当前车道线识别用涂装、局部对比度和透视提取可见线段，对新增短候选检查涂装宽度和双侧亮度。`bash scripts/open_road_report.sh` 在浏览器打开报告，其中包含 21 张固定开发图和新路段、KITTI 轨道误检复测的入口。[车道线结果](http://127.0.0.1:8765/lane_detection_current/index.html)

单图车道线入口为`python scripts/predict_lanes.py --input Song内图像路径`，输出原图坐标下的候选线、叠加图和相机参数。该方法无需模型权重，针对固定前视相机的可见直线标记，弯道与遮挡仍需专用模型和跨路段数据完善。下表记录既有 Car 基线。新增的三类别 YOLOv8n 与 PointPillars 均完成 80 轮训练，权重与验证指标见 [三类别实验结果](docs/three_class_linux.md)。

| 指标（Car，IoU=0.7） | Easy | Moderate | Hard |
| --- | --- | --- | --- |
| 3D AP_R40（%） | 96.2541 | 88.5647 | 85.7122 |
| BEV AP_R40（%） | 97.0842 | 94.4885 | 92.2618 |

训练5984帧、验证1497帧，来自KITTI 7481帧的固定随机80/20帧划分。帧ID无交叉，增强数据库只含训练帧。官方原始drive映射审计确认训练与验证共享100条序列，1489张验证帧来自训练已有drive，因此该划分不是序列独立划分。见 [序列审计报告](outputs/sequence_audit/current_split/report.md)。成绩不是官方测试榜成绩，不能直接与采用其他划分的论文比较。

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

三类别 PointPillars 已完成 batch 2 重训。单点云行人 Moderate 3D AP_R40 在验证集由 33.14% 提升至 43.96%，在项目留出集由 30.61% 提升至 35.29%。[三类别训练对照](docs/three_class_linux.md#本机-pointpillars-batch-2-从头重训)

三类别感知演示将 YOLOv8n 二维框、PointPillars 三维投影与激光雷达鸟瞰放在同一页面。可切换 20 帧 KITTI 留出集样例，筛选汽车／行人／骑行者。三维视图默认使用行人框质量评分和前景点云中心修正，可切换到原综合筛选、近距离行人补检和骑行者召回等模式。二维框由三类别 `best.pt` 在 CPU 上生成，三维框使用第 80 轮预测。车道线入口展示前视图识别结果。[在浏览器查看三类别感知演示](http://127.0.0.1:8765/perception_demo/index.html)

在桌面终端运行 `bash scripts/open_road_report.sh --demo` 可以启动本地服务并打开该页面。

二维画面可勾选「车道线候选」，查看同一 KITTI 帧上由图像几何方法生成的紫色线段。该图层默认关闭。KITTI 演示帧未核对车道线标注，可在独立车道线页面查看已有前视相机样例。

已使用两套模型的真实预测生成8帧同帧对比：`outputs/yolo_pipeline/20261118-182601-197559/visual_comparison/index.html`。左为真实标签，中为PointPillars，右为YOLOv8n。详见 [同帧对比说明](docs/visual_comparison.md)。song 与 song-yolo 独立环境均已完成真实GPU训练和测速。

## 交互式点云查看器

已生成8帧离线三维点云及真实/预测框查看页面：`outputs/pointcloud_viewer/epoch80/index.html`，支持旋转缩放、平移、换帧、阈值和框开关、导出PNG。无模型推理、无需联网。实际浏览器显示待桌面验收；数据和交互脚本检查通过。见 [点云查看器说明](docs/pointcloud_viewer.md)。

项目数据范围已按用户确认统一为公开KITTI，不要求自行采集或标注点云。

统一入口端到端验收：在普通GPU终端运行 `python scripts/validate_demo.py`，依次执行同帧三维/二维推理、输出检查和对比图生成。2026-11-19已通过000003帧真实GPU验收，对比页面在 `outputs/demo_acceptance/1795055774730790333/index.html`；详见 [验收说明](docs/demo_acceptance.md)。

已准备独立的[按drive隔离实验](docs/sequence_experiment.md)：5277帧训练、1218帧验证、986帧保留测试，drive互不共享。使用新训练数据库与独立输出，现有基线不变；默认只检查，不启动训练。

训练期间可使用[项目介绍](docs/project_introduction.md)和[展示说明](docs/demo_walkthrough.md)汇报已完成的基线工作；新成绩填入[序列隔离实验记录模板](docs/sequence_results_template.md)。介绍中的新训练进度为2026-11-20日志快照，基线指标不代表新实验成绩。
