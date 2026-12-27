# Song 智能驾驶感知项目验收结果（2026-12-27）

> 毕业论文正式题目：**《面向智能驾驶的多模态融合环境感知方法研究与系统实现》**

## 1. 算法精度验收

| 任务板块 | 正式锁定方案 | 评估集与口径 | 实测指标 |
|---|---|---|---|
| **KITTI 3D 检测（Val）** | `5-Arch 16-Way` + `RescueUnion` | `1,218` fr（drive-disjoint, `FP ≤ 244`） | **`86.61%`** mAP（`Car 91.27 / Ped 79.30 / Cyc 89.27`, Ped `F1 0.7959`, `967/241/255`） |
| **KITTI 3D 检测（Holdout）** | 同上（100% 冻结单次验证） | `986` fr | **`81.22%`** mAP（`Car 89.81 /` **`Ped 70.07`** `/ Cyc 83.77`, Ped `F1 0.7079`, `664/237/311`） |
| **白天车道线（论文冠军）** | Stage 10 六模型异构共识 | `AGG_22FR` / `ind12_codex` / `curb21` | **`0.7595`** (`30/6/13`) / **`0.7692`** / `FP=12` |
| **夜间车道线** | `CLRerNet DLA-34` | CULane `night 60fr` | **`0.7532`**（`P 84.4% / R 68.0%`, `119/22/56`，亮度路由 `103/103 = 100%`） |

## 2. 工程、实时性与完整性验收

| 验收项目 | 结果 |
|---|---|
| 正式冠军 SHA-256 锁定校验 (`configs/ensemble_5arch_16way_lock.yaml`) | **`17 / 17 VERIFIED`** |
| 核心回归测试（6 套独立运行） | **`60 / 60 PASSED`**（`test_video_reality_view 33` + `test_painted_voxel_rcnn 6` + `test_pointpainting_u1 6` + `test_demo 3` + `test_export_champion_demo 9` + `test_kitti_raw_5arch_video 3`） |
| 实时视频引擎基准（RTX 3050 4 GB，`udacity_challenge.mp4`） | `60fr`: **`8.12 FPS`**（`834.8 MB`）；全长 `484fr`: **`5.82 FPS`**（`960.1 MB`）；`1-frame blips = 0`、`warning_frames = 0`、`backward_left_oncoming = 0`、`ego_intrusion = 0` |
| 演示 HTML 模板统一 | 全部 **`10 / 10`** 演示页面已升级为最新 Tesla FSD v15 模板并保留真实帧数与 LiDAR 点云 |

*注：路面箭头检测按项目约定保持暂停。*
