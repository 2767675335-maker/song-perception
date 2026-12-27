# Song：《面向智能驾驶的多模态融合环境感知方法研究与系统实现》

> **当前正式封板版本（2026-12-27 统一口径）**  
> 主任务：汽车（`Car`）、行人（`Pedestrian`）、骑行者（`Cyclist`）二维与三维检测，以及昼夜自适应车道线识别（路面箭头检测暂停）。

---

## 1. 正式锁定冠军指标总览

| 任务模块 | 正式锁定冠军方案 | 评估集 | 实测指标 | 锁定/证据文件 |
|---|---|---|---|---|
| **3 类 3D 检测（Val）** | **`5-Arch 16-Way` 3D WBF + `Y11m+COCO_Y26m RescueUnion` 2D 软路由**（`cw=0.5, qw=0.35, dsh=-0.30, th=1.125`） | KITTI Val (`1,218` fr, drive-disjoint) | **`86.61%`** mAP (`Car 91.27 / Ped 79.30 / Cyc 89.27`), Ped `F1 0.7959` (`967/241/255`) | [ensemble_5arch_16way_lock.yaml](configs/ensemble_5arch_16way_lock.yaml) (`17/17` SHA-256) |
| **3 类 3D 检测（Holdout）** | 同上（**参数 100% 全冻结单次验证**，严禁复测调参） | KITTI Holdout (`986` fr) | **`81.22%`** mAP (`Car 89.81 /` **`Ped 70.07`** `/ Cyc 83.77`), Ped `F1 0.7079` (`664/237/311`) | [kitti_5arch_parta2_holdout_once.json](docs/kitti_5arch_parta2_holdout_once.json) |
| **白天车道线（论文冠军）** | **Stage 10 六模型异构共识**（`UPerNet-ConvNeXt-Base` + `SegFormer B2/B4/B5` + `Mask2Former`, `0.5*(avg45+CNX) >= 0.20`） | KITTI `22fr` / `ind12_codex` / `curb21` | **`0.7595`** (`30/6/13`) / **`0.7692`** / `FP=12` | [defense_20270110_summary.md](docs/defense_20270110_summary.md) |
| **白天车道线（工程默认）** | **Stage 9 五模型**（`high_quality`） / **`SegFormer-B4` FP16**（`realtime`） | 同上 | `0.7500 / 0.7500 / FP=12` | [lane_adaptive.py](src/models/lane_adaptive.py) |
| **夜间车道线** | **`CLRerNet DLA-34`**（物理亮度路由 `103/103 = 100%`） | CULane `night 60fr` | **`0.7532`** (`P 84.4% / R 68.0%`, `119/22/56`) | `checkpoints/clrernet/clrernet_culane_dla34.pth` |
| **实时双模视频 + FSD 3D** | `YOLO26s` + `SegFormer-B4/CLRerNet` + `DA2-Metric-S` + 异步读写 + `lane_interval=2` + `LaneTemporalSmoother` + FSD v15 精修 | `udacity_challenge.mp4` (RTX 3050 4 GB) | `60fr`: **`8.12 FPS`**（较 `3.43 FPS` **`2.37×`**）；完整 `484fr` (`16.15s`): **`5.82 FPS`**、`960.1 MB`；零单帧残影 / 零假 `WARNING` / 零反向对向车 | [video_perception_engine.py](src/models/video_perception_engine.py) · [reality_view.html](tools/reality_view.html) |

- **负向消融归档**：轻量门控跨模态残差重打分网络 `GatedCrossModalRescorer`（独立分支 `exp/learned-gated-meta-fusion @ 71c440c`，严格不合入 `main`）在 KITTI Val `5-Fold Drive-GroupKFold OOF` 中仅达 `Ped-only 86.56% / All-3 85.48%`（未超 `86.61%`），证据留档于 [kitti_5arch_meta_fusion_negative_ablation.json](docs/kitti_5arch_meta_fusion_negative_ablation.json)。

---

## 2. 常用入口与演示

### 2.1 文档与论文资料
- [开题答辩素材包（2027-01-10）](docs/defense_20270110_summary.md)
- [阶段交接记录](docs/HANDOFF_20261223.md) · [项目完成情况](docs/project_status.md) · [项目文件清单](docs/项目文件清单.md)
- [论文实验与消融汇总](writing/thesis/perception_experiments_summary.md)
- [答辩验收](docs/final_acceptance.md) · [最终交付说明](docs/final_delivery.md)

### 2.2 统一 FSD v15 三维演示页面（`10/10` 已同步最新模板）
- **实时单目视频全长演示（`484` 帧 / `16.15 s`）**：`outputs/video_perception/demo_udacity_fsd_v15_rt/reality_view.html`
- **KITTI 5-Arch 城市真点云冠军**：`outputs/defense_demos/kitti_5arch_champion/reality_view_fsd_v15.html`
- **KITTI 5-Arch 高速真点云**：`outputs/video_perception/demo_kitti_raw_1003_0042_highway_5arch_fsd_v15/reality_view_fsd_v15.html`
- **KITTI 5-Arch 盲测（`drive_0027`）**：`outputs/video_perception/demo_kitti_raw_0930_0027_5arch_blind/reality_view_fsd_v15.html`
- **国内多场景离线冠军演示**：`outputs/defense_demos/{beijing_champion_offline,highway_champion_offline_60fr,web_challenge_champion}/reality_view_fsd_v15.html`
- **高速 200 帧长时压测**：`outputs/video_perception/demo_highway_longrun_200fr/reality_view_fsd_v15.html`

### 2.3 常用运行命令（WSL2 `song` 环境）
```bash
# 运行实时双模视频感知并导出 FSD v15 交互网页
python tools/run_video_fsd_demo.py data/demo_videos/udacity_challenge.mp4 \
  --output outputs/video_perception/demo_out --mode realtime --detector-profile china_general --device cuda

# 启动本地 Web 视频感知工作台
python scripts/video_studio.py

# 核心回归测试（60/60 PASS）
python tests/test_video_reality_view.py
python tests/test_painted_voxel_rcnn.py
python tests/test_pointpainting_u1.py
python tests/test_demo.py
python tests/test_export_champion_demo.py
python tests/test_kitti_raw_5arch_video.py
```

---

## 3. 环境与维护约束

- **基线环境**：Windows 11 + NVIDIA GeForce RTX 3050 Laptop GPU (`4 GB` VRAM) + WSL2 `Ubuntu-22.04` (`/home/song/miniconda/envs/song/bin/python`, `torch 2.5.1+cu124`)。
- **数据隔离**：KITTI Object `7,481` 帧按原始驾驶序列严格隔离为 `train 5,277 / val 1,218 / holdout 986`（`seed666`）；禁止对已冻结 `Holdout` 重复调参。
- **维护规则**：见 [AGENTS.md](AGENTS.md)。
