# Song 智能驾驶感知项目介绍

> 毕业论文正式题目：**《面向智能驾驶的多模态融合环境感知方法研究与系统实现》**

项目面向智能驾驶前向环境感知任务，实现对**汽车（`Car`）、行人（`Pedestrian`）、骑行者（`Cyclist`）**的二维与三维检测，以及**昼夜自适应车道线识别**，并提供类似 Tesla FSD 的交互式三维实景可视化回放（路面箭头检测暂停）。

## 核心技术架构

1. **多架构点云-视觉融合 3D 目标检测**：融合 5 种异构三维检测器（`Painted Voxel R-CNN`、`Painted PV-RCNN`、`Painted PointPillars 0.12m`、`Painted CenterPoint`、`Painted Part-A²-Free 0.05m stride=1 UNet`）的 16 路 WBF 候选框，结合 `RescueUnion(YOLO11m + COCO_YOLO26m)` 二维软路由与 176 维点云精修器。按 KITTI 原始驾驶序列严格隔离划分（`train 5,277 / val 1,218 / holdout 986`），在 Val 达 **`86.61%`** mAP，冻结单次 Holdout 达 **`81.22%`** mAP（行人 **`70.07%`**）。
2. **昼夜自适应车道线识别与时序融合**：基于 `YCrCb` 亮度物理分区自动路由（`103/103 = 100%`）。白天论文冠军采用 CNN+Transformer **Stage 10 六模型异构共识**（`0.7595 / 0.7692`, `curb21_FP=12`），工程默认支持 Stage 9（`0.7500`）与轻量 `SegFormer-B4`；夜间路由至 **`CLRerNet DLA-34`**（`0.7532`）。视频流接入零显存开销的 `LaneTemporalSmoother`，有效抑制抖动与眩光断线。
3. **双模实时视频感知与 Tesla FSD v15 3D 实景系统**：支持上传任意行车视频，在 RTX 3050 4 GB 上以异步读写 + 间隔推理导出带标注 MP4 与离线 Three.js 3D 交互页面（`60fr` 基准 **`8.12 FPS`**，全长 `484fr` **`5.82 FPS`**），集成车头正中锚定引导带、黄/白/外侧车道线分级、2D-IoU 跟踪续接、防抖 CIPV/TTC 预警与真点云自动渲染。

详情见 [README.md](../README.md) · [开题答辩素材包](defense_20270110_summary.md) · [论文实验汇总](../writing/thesis/perception_experiments_summary.md)。
