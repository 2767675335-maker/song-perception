# 模型交付说明（2026-12-27 正式封板）

> 毕业论文题目：**《面向智能驾驶的多模态融合环境感知方法研究与系统实现》**

当前正式交付以以下锁定成果为准：

- **三类 3D 目标检测冠军**：**`5-Arch 16-Way` 3D WBF + `Y11m+COCO_Y26m RescueUnion` 2D 软路由**（锁定清单 [configs/ensemble_5arch_16way_lock.yaml](../configs/ensemble_5arch_16way_lock.yaml)，`17/17` SHA-256 已验证）。KITTI Val **`86.61%`** mAP（`Car 91.27 / Ped 79.30 / Cyc 89.27`），单次冻结 Holdout **`81.22%`** mAP（`Car 89.81 / Ped 70.07 / Cyc 83.77`, `Ped F1 0.7079`）。
- **昼夜自适应车道线识别**：白天论文冠军 **Stage 10 六模型异构共识**（`0.7595 / 0.7692`, `curb21_FP=12`），工程默认 `high_quality` 为 Stage 9（`0.7500`），`realtime` 为 `SegFormer-B4` FP16；夜间为 **`CLRerNet DLA-34`**（`0.7532`，物理路由 `103/103 = 100%`）。
- **实时双模感知与 Tesla FSD v15 三维实景回放**：`src/models/video_perception_engine.py`（异步读写 + `lane_interval=2` + `LaneTemporalSmoother` + `polish_replay_frames`）与 `tools/reality_view.html`；全部 `10/10` 演示页面已统一至最新版 FSD 模板（主演示位于 `outputs/defense_demos/` 与 `outputs/video_perception/`）。

相关入口：[项目总览](../README.md) · [答辩总览](defense_20270110_summary.md) · [验收记录](final_acceptance.md) · [项目文件清单](项目文件清单.md)。
