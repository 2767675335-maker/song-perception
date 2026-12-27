# 项目完成情况（2026-12-27 封板状态）

> 毕业论文题目：**《面向智能驾驶的多模态融合环境感知方法研究与系统实现》**  
> 当前主任务：汽车（`Car`）、行人（`Pedestrian`）、骑行者（`Cyclist`）二维/三维检测，以及昼夜自适应车道线识别（路面箭头检测暂停）。

---

## 1. 核心模块完成度与实测指标

| 模块 | 状态 | 正式方案 | 实测指标 / 证据 |
|---|---|---|---|
| **3 类 3D 目标检测** | 已锁定 | **`5-Arch 16-Way` 3D WBF + `RescueUnion(Y11m + COCO_Y26m >= 0.20)`** | Val **`86.61%`** (`91.27 / 79.30 / 89.27`, Ped `F1 0.7959`)；冻结 Holdout **`81.22%`** (`89.81 / 70.07 / 83.77`, Ped `F1 0.7079`)；`17/17` SHA-256 锁定 |
| **3D 元融合负向消融** | 已归档 | `GatedCrossModalRescorer`（`exp/learned-gated-meta-fusion @ 71c440c`，不合入 `main`） | Val 5-Fold Drive-GroupKFold OOF：`Ped-only 86.56% / All-3 85.48%`（未超 `86.61%`），证据见 [kitti_5arch_meta_fusion_negative_ablation.json](kitti_5arch_meta_fusion_negative_ablation.json) |
| **白天车道线识别** | 已锁定 | 论文新冠军 **Stage 10 六模型异构共识**；工程默认 `high_quality` **Stage 9**；`realtime` **`SegFormer-B4` FP16** | Stage 10：`AGG_22FR = 0.7595` / `ind12_codex = 0.7692` / `curb21_FP = 12`；Stage 9：`0.7500 / 0.7500 / FP=12` |
| **夜间车道线识别** | 已锁定 | **`CLRerNet DLA-34`**（物理亮度路由 `103/103 = 100%`） | CULane `night 60fr = 0.7532`（`P 84.4% / R 68.0%`） |
| **车道线时序融合** | 已合入 | 零额外显存 **`LaneTemporalSmoother`** | 高速 200fr `Δx_std -14.5%`、北京夜间 `-22.4%`、眩光黑屏零线帧 **`14 → 0`** |
| **实时双模视频引擎** | 已合入 | 异步读写 + `lane_interval=2` + ROI 绘制 + 2D-IoU 跟踪续接 + 滑窗防抖 CIPV + `polish_replay_frames` | `udacity_challenge.mp4` (`60fr`): **`8.12 FPS`**（vs `3.43 FPS`）；全长 `484fr` (`16.15s`): **`5.82 FPS`**、`960.1 MB`；`0` 单帧残影 / `0` 假 `WARNING` / `0` 反向对向车 |
| **Tesla FSD v15 3D UI** | 已合入 | `tools/reality_view.html`（`46 m` 羽化路面、黄/白/外侧车道线分级、车头正中连续蓝带、LiDAR 真点云自动识别） | 全部 **`10/10`** 演示 HTML 已同步更新，[kitti_5arch_champion](file:///c:/Users/27676/OneDrive/桌面/Song-Windows-Training/outputs/defense_demos/kitti_5arch_champion/reality_view_fsd_v15.html) 已替代旧 4-Arch 演示 |
| **工程回归与仓库清理** | 已验证 | `6` 套核心测试 + `17/17` 锁死校验 + 清理旧目录/旧缓存/旧锁定配置 | **`60/60 PASSED`**；累计安全回收 > `890 MB` 无用旧缓存与废旧文件 |

---

## 2. 剩余可选推进项

1. **答辩前实拍演示**：使用真实连续中文昼夜行车视频（含夜间对向远光灯、隧道与匝道弯道）通过当前实时引擎导出完整 FSD v15 演示并录屏。
2. **进一步推理加速（可选）**：在 WSL2 环境安装 `onnxruntime-gpu` 或 `tensorrt`，将 `YOLO26s`、`SegFormer-B4`、`DA2-Metric-S` 导出为 FP16 引擎，目标 `15–25 FPS`。
3. **毕业论文正文撰写**：基于 [writing/thesis/perception_experiments_summary.md](../writing/thesis/perception_experiments_summary.md) 与 [docs/defense_20270110_summary.md](defense_20270110_summary.md) 完成各章节定稿。
