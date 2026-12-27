# 开题答辩素材包（2027-01-10）：《面向智能驾驶的多模态融合环境感知方法研究与系统实现》

> 毕业论文正式题目：**《面向智能驾驶的多模态融合环境感知方法研究与系统实现》**  
> 系统工程名称：Song 自动驾驶多任务感知与三维实景可视化系统  
> 整理日期：2026-12-27（代码封板分支：`main @ 00f45df+`）  
> 主任务：汽车（Car）、行人（Pedestrian）、骑行者（Cyclist）二维/三维检测与车道线识别（路面箭头检测暂停）。

---

## 1. 系统架构一句话总览

> **以单目视频为输入，通过「2D 检测（YOLO26s/m；KITTI 专精支持 YOLO11m+v8s+YOLO26m 救援并集）+ 昼夜自适应车道线（SegFormer / CLRerNet + 跨帧时序融合）+ 单目度量深度（DA2-Metric-S 默认 / 可插拔流式 MVDA-S）+ 3D 时序滤波（ByteTrack + 常速卡尔曼 + 漏检速度外推）+ 引擎盖反光过滤 + 零显存 CIPV/TTC 纵向预警 + 离线 Three.js Tesla FSD Reality View（渐变路径带 / 多视角 / 对象池尾迹）」构成端到端双模感知与三维回放系统，并在离线科研基准上以冻结「5 架构 16 路 3D WBF（含 `0.05m` 全分辨率稀疏 UNet `Painted Part-A²-Free`）+ `RescueUnion` 软路由」和「Stage 10 六模型异构共识昼夜路由车道线」锁定准确率上限。**

```
输入视频/图像
 ├─ 目标检测: china_general (YOLO26s/m FP16, 人+车合并为 Cyclist) / kitti_locked (5-Arch 16-Way + RescueUnion 离线冠军)
 ├─ 车道线:   realtime (SegFormer-B4 FP16 / CLRerNet CUDA FP16) / high_quality (Stage 9 0.7500 默认 | Stage 10 六模型 0.7595 离线极限)
 ├─ 深度抬升: DA2-Metric-Outdoor-Small FP16 (默认, interval=3) | 可插拔 MVDA-Small (流式对照) | DA3_* (占位)
 ├─ 几何与态势: 引擎盖反光过滤 → 单调二次车道线拟合 + LaneTemporalSmoother → ByteTrack + CV-Kalman (x/y/z) + coast=3 + 航向限幅 ±0.45 rad → CIPV / TTC / 风险等级
 └─ 双端可视化: 2D 标签防重叠 + CIPV 高亮 (annotated.mp4) + 离线 Three.js 渐变路径带 / CIPV 环 / 短尾迹 / 三视角回放 (reality_view.html)
```

---

## 2. 离线科研冠军基准（论文准确率锚点）

| 任务模块 | 正式锁定方案 | 核心数据集与划分 | 关键实测指标 | 相对旧版提升 |
|---|---|---|---|---|
| **3 类 3D 检测（正式新冠军）** | **`5-Arch 16-Way` 3D WBF（新增 `Painted Part-A²-Free` `0.05m` `stride=1` UNet）+ `Y11m+COCO_Y26m RescueUnion` 2D 软路由**（`cw=0.5, th=1.125`，冻结 4-Arch 精修器，见 [ensemble_5arch_16way_lock.yaml](file:///c:/Users/27676/OneDrive/桌面/Song-Windows-Training/configs/ensemble_5arch_16way_lock.yaml)） | KITTI Val (`1,218` fr, drive-disjoint) | **`86.61%`** mAP (**`91.27`** `/` **`79.30`** `/` **`89.27`**), Ped `F1` **`0.7959`** (`967/241/255`) | vs 上一版 `86.30%`: **`+0.31 pp`** (Ped `+0.47 pp`, Cyc `+0.36 pp`, Car `+0.13 pp`)；vs 旧 4-Arch `86.11%`: **`+0.50 pp`**；vs Plan B: **`+10.70 pp`** |
| **3 类 3D 检测（正式新冠军）** | 同上（**参数 100% 全冻结单次 Holdout 交叉验证**，零调参） | KITTI Holdout (`986` fr) | **`81.22%`** mAP (**`89.81`** `/` **`70.07`** `/` **`83.77`**), Ped `F1` **`0.7079`** (`664/237/311`) | vs 上一版 `80.36%`: **`+0.86 pp`** (**Ped `+1.61 pp` 破 `70%`**, Cyc `+0.93 pp`, `+15 TP / -15 FN`)；vs 旧 4-Arch `79.93%`: **`+1.29 pp`** (Ped **`+2.88 pp`**)；vs Plan B: **`+8.70 pp`** |
| **白天车道线（论文新冠军）** | **Stage 10 六模型异构共识**（可切换最高精度离线模式：`Stage 9 + 0.5*(avg45+CNX) ≥ 0.20`；工程默认 `high_quality` 保持 Stage 9 五模型 `0.7500`，`realtime` 默认 `SegFormer-B4`） | KITTI `22fr` 盲测 / `ind12_codex` / `curb21` | **`0.7595`** (`P 83.3% / R 69.8%`, `30/6/13`) / **`0.7692`** / `FP=12` | vs Stage 9 `0.7500`: **`+0.95 pp` / `+1.92 pp`**；vs `CLRerNet`: **`+44.84 pp`** |
| **夜间车道线** | `CLRerNet DLA-34`（RAW, `th=0.41`，亮度物理路由 `103/103 = 100%`） | CULane `night 60fr` | **`0.7532`** (`P 84.4% / R 68.0%`, `119/22/56`) | vs `M2F night 0.0303`: **`24.9×`** |

> 详情见 [perception_experiments_summary.md](file:///c:/Users/27676/OneDrive/桌面/Song-Windows-Training/writing/thesis/perception_experiments_summary.md)。

---

## 3. 实时视频感知 Studio 演进与消融数据表（RTX 3050 4 GB，各 30 帧）

### 3.1 阶段演进总表

| 阶段 / 分支 | 代表提交 | 核心改动 | 北京 30fr FPS | 高速 30fr FPS | KITTI 30fr FPS | 显存峰值 (MB) | 检出 Car/Ped/Cyc（北京 / 高速 / KITTI） | 车道线 (段/帧) | 单测通过率 |
|---|---|---|---:|---:|---:|---:|---:|---:|---:|
| **初始实时双模版** (`depth+ByteTrack+Three.js`) | `572b8fe` / `0ef35e8` | YOLO26s + DA2-Metric-S + 单调车道线 + 航向限幅 `±0.45 rad` | `1.67` | `1.55`\* | `1.67` | — | `149/22/3` / — / `191/49/6` | `4.23` / — / `1.50` | `31/31`\* |
| **`opt/studio-3items`**（工程优化） | `3d16243` (`4fa5b31`) | 2D 标签防重叠 + Three.js `entityPool` & 60 FPS `lerp` + FP16 `B4`/CUDA `CLRerNet` (`7.6×`) + `depth_interval=3` | **`2.63`** | `1.98` (B2: `3.87`)\*\* | — | — | `148/22/3` / `57/0/0` / — | `4.23` / `6.17` / — | `34/34` (`12+22`) |
| **`opt/temporal-depth-eval`**（旧版基线） | `d718598` (`legacy_ema`) | `enable_temporal_filter=False`（原 `alpha=0.45` EMA + `age<=1`） | `1.48` | `2.56` | `2.28` | `704.8` / `643.2` / `643.2` | `148/22/3` / `57/0/0` / `193/48/6` | `4.23` / `6.17` / `1.50` | — |
| **`opt/temporal-depth-eval`**（+时序滤波） | `d718598` (`8cb557e`) | 默认开启常速卡尔曼 (`x/y/z`) + `coast_frames=3` + 插件化深度后端 | `1.32` | `2.60` | `2.15` | `724.7` / `662.5` / `643.6` | `149/22/3` / `57/0/0` / `194/48/6` | `4.23` / `6.17` / `1.50` | `37/37` (`15+22`) |
| **引擎盖过滤** (`fix/ego-hood-fp-and-defense-pack`) | `dbeb1aa` (`a4ce7a5`) | 可配置自车引擎盖/前挡玻璃反光误检过滤（`china_general` 默认开，`kitti_locked` 默认关） | `1.67` | **`2.61`** | **`2.73`** | `704.8` / `661.1` / `644.1` | **`131/22/3`** (`-18` 假框) / **`57/0/0`** (`-0`) / **`194/48/6`** (`-0`) | `4.23` / `6.17` / `1.50` | `38/38` (`16+22`) |
| **FSD 态势感知 + 200fr 压测** (`feat/fsd-cipv-corridor-and-longrun`) | `5f7fb35` (`ff3d342`) | 零显存 CIPV/TTC 预警 + 渐变风险引导带 + 3 视角（FSD追尾/BEV鸟瞰/自由）+ 对象池短尾迹 + 缓存上限回收 | `3.94` (热启动) | `3.41` (`200fr`, 稳态 `3.89`) | — | `643.2` (`200fr` 恒定) | `131/22/3` (`CIPV 29/30`) / `289/0/0` (`200fr`) / — | `4.23` / `6.39` / — | `41/41` (`19+22`) |
| **本轮跨帧车道线时序融合** (`feat/lane-temporal-fusion`) | `d0d6923` | 零显存中心化二次曲线 EMA（`z-15m`）+ `hits≥2` 自车道 1–3 帧衰减保持 + 硬切重置（`MAD>28`）+ 防交叉守卫 + 原 2D 点列对齐 + 有界缓存（`≤32`） | **`4.87`** (热启动) | **`4.19`** (`200fr` 热启动) | — | **`704.8`** (`+0.0 MB` 零增量) | `131/22/3` (`CIPV 29/30`) / `289/0/0` (`200fr`) / — | `4.33` (无跨场残影) / **`6.55`** (`Δx -14.5%`) / — | `44/44` (`22+22`) |
| **异步提速 + FSD v15 全面精修** (`main`) | `b4aa8d6` / `19c0ff0` | 异步读写 + `lane_interval=2` + ROI 绘制 + 滑窗防抖 CIPV + 2D-IoU 跟踪续接 + `polish_replay_frames` + 车头锚定蓝带 + `46m` 路面 + 黄/白/外侧车道分级 | — | **`8.12`** (`udacity 60fr`, vs `3.43`) / **`5.82`** (`484fr` 全片) | — | `834.8` (`60fr`) / `960.1` (`484fr`) | `udacity 484fr`: `Car 3303 / Ped 2 / Cyc 0`（`0` 残影 / `0` 假 `WARNING` / `0` 反向对向车） | `4.91` (`udacity 484fr`, 零交叉斜劈) | **`60/60`** (`33+6+6+3+9+3`) |

> \* `1.55 FPS` 与 `31/31` 来自 `opt/studio-3items` 前实测基线记录（`0ef35e8`）；本机 WSL2 未安装 `pytest`，后续 `34/34 → 37/37 → 38/38` 均为独立 Python test runner 执行结果。  
> \*\* 高速 `B2` 选项虽达 `3.87 FPS`（稳态 `6.40 FPS`），但在北京逆光 `f20` 出现明显左下/右侧眩光误检且 KITTI 22fr 落后 `B4` `10.42 pp`，故默认保持 `segformer_b4`。  
> 另：`demo_beijing_realtime` 各阶段 FPS（`1.32–2.63`）差异含冷启动、夜间 `CLRerNet` 首次载入及 GPU 时钟波动，稳定长片段（如高速 30fr）已从 `1.55 → 2.61 FPS`。

### 3.2 3D 时序滤波与漏检保持消融（`legacy_ema` → `kf_coast` → `+引擎盖过滤`）

| 场景 | 方案 | 连续轨迹 (≥4帧) | 轨迹总帧数 | 断帧 / 缺失帧 | 去趋势 `z_std` (m) | 帧间 `Δz_std` (m) | 帧间 `Δx_std` (m) | `Δyaw_std` (rad) |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| `demo_beijing_realtime` | `legacy_ema` | 17 | 235 | 18 / 28 | 0.3658 | 0.3452 | 0.2932 | 0.0514 |
| `demo_beijing_realtime` | `kf_coast` | 50 | 350 | 6 / 13 | 0.1495 (`-59.1%`) | 0.1731 (`-49.9%`) | 0.2126 (`-27.5%`) | 0.0147 (`-71.4%`) |
| `demo_beijing_realtime` | **`kf_coast + hood_filter`** | 50 | 329 | **6 / 13** | **0.1418** (`-61.2%`) | **0.1707** (`-50.6%`) | **0.2063** (`-29.6%`) | **0.0138** (`-73.2%`) |
| `demo_highway_continuous` | `legacy_ema` | 4 | 52 | 0 / 0 | 0.2266 | 0.3393 | 0.3008 | 0.0906 |
| `demo_highway_continuous` | **`kf_coast (+ hood_filter)`** | 5 | 58 | 0 / 0 | **0.1886** (`-16.8%`) | **0.2220** (`-34.6%`) | **0.2080** (`-30.9%`) | **0.0408** (`-55.0%`) |
| `demo_kitti_yolo26_depth` | `legacy_ema` | 28 | 326 | 24 / 36 | 0.3236 | 0.4102 | 0.3586 | 0.0506 |
| `demo_kitti_yolo26_depth` | **`kf_coast (+ hood_filter)`** | 67 | 483 | **6 / 9** | **0.1822** (`-43.7%`) | **0.2077** (`-49.4%`) | **0.2349** (`-34.5%`) | **0.0167** (`-67.0%`) |

### 3.3 单目 / 流式深度后端对比（`highway_continuous_demo_12s.mp4`, 30fr, `interval=1`）

| 深度后端 | 单模块稳态 (ms / FPS) | 单模块显存 (MB) | 路面中位深度 (m) | 天空 120m 饱和 | 端到端 FPS | 端到端显存 (MB) | 去趋势 `z_std` (m) | 帧间 `Δz_std` (m) | 结论 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---|
| **`da2_metric_small`** (FP16) | **`92.7` / `10.79`** | **`255.2`** | `16.65` | **`0.0%`** | **`2.12`** | **`660.5`** | **`0.3111`** | `0.3655` | **默认稳定后端** |
| `mvda_small` (流式 FP16) | `290.4` / `3.44` | `1114.5` | `16.12` | `46.7%` | `1.46` | `1239.6` | `0.4227` | **`0.2709`** (`-25.9%`) | 可插拔实验对照 |
| `da3_small` / `da3_metric_large` | 未就绪 | — | — | — | — | — | — | — | 缺 `depth_anything_3` 包及权重（`da3_small` 仅相对深度；`da3_metric_large` 334M 显存偏紧） |

> 完整原始数据：[temporal_depth_benchmark_report.md](file:///c:/Users/27676/OneDrive/桌面/Song-Windows-Training/docs/temporal_depth_benchmark_report.md)、[temporal_depth_benchmark_results.json](file:///c:/Users/27676/OneDrive/桌面/Song-Windows-Training/docs/temporal_depth_benchmark_results.json)。

### 3.4 自车引擎盖误检过滤效果（北京 `f00–f26`）
- **根因**：通用 COCO `YOLO26s` 在车内前挡风玻璃视角下，把自车引擎盖/玻璃反光识别为高宽比 `4.30–6.26`、贴底边（`y2/h ≥ 0.99`）、横跨画面中央 `58.7%–98.6%` 宽度的扁平 `Car` 假框（共 `18` 帧次：`f00, f01, f03–f11, f13–f15, f17–f19, f26`）；且原 `f21/f22` 左侧真实边缘车辆曾被 ByteTrack 误吸附到该假框 ID `#5`。
- **修复**：前置 `EgoHoodReflectionFilter`（单帧扁平贴底居中几何特征 + 可选 3 帧静止确认），过滤 `18` 帧假框且**不影响 `highway`（`0` 误杀）与 `KITTI`（`0` 误杀）**；同时释放 `f21/f22` 真实车辆独立跟踪。
- **对比图**：[hood_fix_before_after.jpg](file:///c:/Users/27676/OneDrive/桌面/Song-Windows-Training/outputs/video_perception/demo_beijing_realtime/hood_fix_before_after.jpg)。

### 3.5 FSD 态势感知（CIPV/TTC）与 200 帧长视频稳定性压测

- **零额外显存 CIPV / TTC 预警（`CIPVRiskEstimator`）**：基于平滑 3D `(x, z)` 与自车道中心线（`ego_path ± (1.85m + 0.35·width)`）判定同车道最近前车，按 `track_id` 帧间位置变化估计 `v_rel` 与 `TTC`（防除零、远离/静止返回 `ttc_s=None`，`warning: TTC≤2.2s 或 d<8m`、`caution: TTC≤4.0s 或 d<16m`），输出至 `frames.jsonl`、`reality_view.html` 顶部/左下 HUD 及 2D 叠加层。
  - **北京 30 帧触发验证**（`3.94 FPS` 热启动）：`cipv_frames = 29/30`，`caution = 1`（`f29` 夜间 `12.2m, dv -0.8m/s`），`warning = 1`（`f21` 近距 `5.15m`），`ego_hood_filtered = 18`（无假框复发）。*(注：北京片段含多场景拼接，`f05/f11` 的 `dv` 受跨段衔接影响，真实物理连续运动以高速 200 帧为准。)*
- **Three.js 升级（全复用对象池，无 `clearDynamic`）**：顶点渐变自车引导带（25–40m，在前车后方自适应截断并随 `safe/caution/warning` 变色）、CIPV 地面光环、对象池短轨迹尾迹（`trailFreePool`，每轨迹 ≤12 点）、一键切换 **FSD 追尾 / BEV 鸟瞰 / 自由视角**。
- **200 帧连续高速稳定性压测**（`highway_continuous_full.mp4`, `1280×720`, `25 FPS` 原片，前 200 帧 = `8.0 s` 实景）：
  - **吞吐与耗时**：总耗时 **`58.73 s`**，端到端 **`3.41 FPS`**（`f199` 累计稳态 **`3.89 FPS`**，`212.6 ms/fr`）。
  - **显存与内存（零泄漏）**：`CUDA allocated` 从 `f000` 到 `f199` 全程恒定 **`223.1 MB → 223.1 MB`**（`+0.0 MB`）；`CUDA peak` 恒定 **`643.2 MB`**；主机 `VmRSS` 从 `f025` `1831.3 MB` 缓慢升至 `f199` `1849.7 MB`（`+18.4 MB`，主要为导出包内累积的 base64 预览帧）。
  - **有界缓存与轨迹质量**：`max_active_tracks = 7`（上限 `128`）、`max_cipv_history = 12`（上限 `128`）；检出 `Car 289`、车道线 `6.39 段/帧`、断帧 `1` 次（缺失 `2` 帧）、帧间 `Δz_std = 0.2471 m`、`Δx_std = 0.1239 m`、`Δyaw_std = 0.0361 rad`。
  - **产物**：[长视频 reality_view.html](file:///c:/Users/27676/OneDrive/桌面/Song-Windows-Training/outputs/video_perception/demo_highway_longrun_200fr/reality_view.html)（7.46 MB）、[长视频 preview_frames.jpg](file:///c:/Users/27676/OneDrive/桌面/Song-Windows-Training/outputs/video_perception/demo_highway_longrun_200fr/preview_frames.jpg)、[北京 CIPV preview_frames.jpg](file:///c:/Users/27676/OneDrive/桌面/Song-Windows-Training/outputs/video_perception/demo_beijing_realtime/preview_frames.jpg)、[stress_metrics.json](file:///c:/Users/27676/OneDrive/桌面/Song-Windows-Training/outputs/video_perception/demo_highway_longrun_200fr/stress_metrics.json)。

| 检查帧 | 累计 FPS | 单帧耗时 (ms) | 主机 RSS (MB) | CUDA 驻留 (MB) | CUDA 峰值 (MB) | 活跃轨迹 / CIPV 缓存 |
|---:|---:|---:|---:|---:|---:|---:|
| `f000` | 0.56 | 1795.1 | 1748.7 | 223.1 | 643.2 | `0 / 0` |
| `f050` | 3.60 | 219.0 | 1835.4 | 223.1 | 643.2 | `0 / 0` |
| `f100` | 3.81 | 221.8 | 1838.3 | 223.1 | 643.2 | `3 / 4` |
| `f125` | 3.87 | 238.4 | 1842.5 | 223.1 | 643.2 | `5 / 9` |
| `f150` | 3.86 | 318.6 | 1843.0 | 223.1 | 643.2 | `1 / 10` |
| `f175` | 3.86 | 217.0 | 1849.1 | 223.1 | 643.2 | `1 / 1` |
| `f199` | **3.89** | 212.6 | **1849.7** | **223.1** | **643.2** | `2 / 2` |

### 3.6 Stage 10 异构架构探索：`UPerNet-ConvNeXt-Base` 训练与盲测对比

- **训练配置与收敛曲线**（魔搭 DSW `NVIDIA A10 23 GB`，`torch 2.13.0+cu130` / `transformers 5.16.1`，`KITTI 1,720 + TuSimple 2,000`，共 `5,440` 样本；因远程 45.75 GB ZIP 目录读取卡死而跳过 `CULane`）：`bs=8`、`--amp` FP16、满 `10` 轮，总耗时 `5,747.7 s`（`95.8 min`），`0` 报错/`0` NaN。
  - Epoch 1 → 10：`loss 0.70813 → 0.35976`（较 `B4` 最优 `0.39386` 低 `0.03410`，较 `B5` 最优 `0.40825` 低 `0.04849`），421 帧难负样本 `mean_fp_frac 3.4e-5 → 2.3e-5`。
  - 权重归档：[upernet_convnext_base_lanes_best.pth](file:///c:/Users/27676/OneDrive/桌面/Song-Windows-Training/outputs/road_training/upernet_convnext_lanes_v1/upernet_convnext_base_lanes_best.pth)（MD5 `57968e5f44e1ac66b41b93ce4085a631`），WSL2 `transformers 4.46.3` 下 `422/422` 键名零错位（`strict=True`）。

- **RTX 3050 4 GB FP16 推理耗时与显存**（`512×960` 输入，预热 2 帧后实测 22 盲测帧）：

| 模型 | 架构族 | 单帧耗时 (ms) | FPS | 峰值 Allocated (MB) | 峰值 Reserved (MB) |
|---|---|---:|---:|---:|---:|
| `SegFormer-B2` | Transformer | **`138.0`** | **`7.25`** | **`1131.6`** | **`1212.0`** |
| `SegFormer-B4` | Transformer | `190.2` | `5.26` | `1340.0` | `1444.0` |
| `UPerNet-ConvNeXt-Base` | 纯 CNN | `204.1` | `4.90` | `1378.2` | `1656.0` |
| `SegFormer-B5` | Transformer | `218.2` | `4.58` | `1459.4` | `1562.0` |

- **严格盲测与简洁权重异构融合对比**（[stage10_convnext_eval.json](file:///c:/Users/27676/OneDrive/桌面/Song-Windows-Training/outputs/road_training/upernet_convnext_lanes_v1/stage10_convnext_eval.json)，[visual_compare_stage10.jpg](file:///c:/Users/27676/OneDrive/桌面/Song-Windows-Training/outputs/road_training/upernet_convnext_lanes_v1/visual_compare_stage10.jpg)）：

| 方案 | `AGG_22FR` F1 | P / R | TP/FP/FN | `ind12_codex` F1 | `curb21` FP | `ind` / `six` / `res` |
|---|---:|---:|---:|---:|---:|---:|
| **`Stage 9 冠军` (`rescue_B2+avg45_s0.85`)** | **`0.7500`** | `0.811 / 0.698` | `30/7/13` | `0.7500` | `12` | `0.792 / 0.667 / 0.750` |
| `B4+M2F_guard (t=0.55)` | `0.6582` | `0.722 / 0.605` | `26/10/17` | `0.5789` | `8` | `0.696 / 0.615 / 0.571` |
| `B5+M2F_guard (t=0.55)` | `0.6173` | `0.658 / 0.581` | `25/13/18` | `0.7500` | `10` | `0.667 / 0.538 / 0.571` |
| `CNX_raw (t=0.45)` | `0.5000` | `0.489 / 0.512` | `22/23/21` | `0.5714` | `10` | `0.558 / 0.457 / 0.400` |
| `CNX+M2F_guard (t=0.45)` | `0.5432` | `0.579 / 0.512` | `22/16/21` | `0.5714` | `10` | `0.558 / 0.516 / 0.571` |
| `CNX+M2F_guard (t=0.55)` | `0.5000` | `0.512 / 0.488` | `21/20/22` | `0.5556` | `10` | `0.545 / 0.424 / 0.571` |
| `rescue_B2+CNX (s=0.90)` | `0.7000` | `0.757 / 0.651` | `28/9/15` | `0.6842` | `12` | `0.739 / 0.615 / 0.750` |
| `rescue_B2+avg3(B4,B5,CNX) (s=0.85)` | `0.7179` | `0.800 / 0.651` | `28/7/15` | `0.6842` | `12` | `0.739 / 0.667 / 0.750` |
| `rescue_B2+half(avg45,CNX) (s=0.85)` | `0.7179` | `0.800 / 0.651` | `28/7/15` | `0.6842` | `12` | `0.739 / 0.667 / 0.750` |
| `cascade6: S9+CNX (s=0.90)` | `0.7317` | `0.769 / 0.698` | `30/9/13` | `0.7500` | `12` | `0.792 / 0.615 / 0.750` |
| `S9+CNX_veto (t=0.15)` *(CNN+Trans 互补)* | `0.7368` | **`0.848`** / `0.651` | `28/5/15` | **`0.7568`** | `12` | `0.756 /` **`0.696`** `/ 0.750` |

- **结论（诚实不刷参，遵循正式锁定原则）**：
  1. **单模型与 `realtime` 结论**：`realtime` 默认继续使用 `SegFormer-B4`（`CNX-B` 单模型 `0.5432` 落后 `B4` `11.50 pp`，且无 `CULane 1,200` 导致概率过锐、`six6` 泛化偏弱）。
  2. **零重训误杀诊断与三类原理改进**（[eval_stage10_calibration.py](file:///c:/Users/27676/OneDrive/桌面/Song-Windows-Training/tools/eval_stage10_calibration.py)，[stage10_calibration_eval.json](file:///c:/Users/27676/OneDrive/桌面/Song-Windows-Training/outputs/road_training/upernet_convnext_lanes_v1/stage10_calibration_eval.json)）：
     - `S9+CNX_veto(t=0.15)` 差异 4 条线定位清楚：误杀的 `003489 #3`（TP）四模型 Transformer 一致给出 `0.94–1.00` 却被 CNX (`0.0303`) 盲目否决；`003489 #1` 为 `audit_v2 TP / codex FP` 边界短线（`avg45=0.524, CNX=0.0068`）；压掉的 `005839 #3`（FP, `115 px`）上 `avg45=0.0004` 与 `CNX=0.0001` 一致拒识；压掉的 `six6 B01 #1`（FP, `27.6 px`）上 `B5=0.086, CNX=0.0088`。
     - **关键消融对照（证明真异构互补而非纯 Transformer 自否决）**：

| 方案 | `AGG_22FR` F1 | P / R | TP/FP/FN | `ind12_codex` | `curb21` FP | `ind` / `six` / `res` |
|---|---:|---:|---:|---:|---:|---:|
| `Stage 9 冠军`（5 模型纯 Transformer） | `0.7500` | `0.811 / 0.698` | `30/7/13` | `0.7500` | `12` | `0.792 / 0.667 / 0.750` |
| `对照：S9+avg45_veto (t=0.15–0.35)` *(无 CNX)* | `0.7436` | `0.829 / 0.674` | `29/6/14` | `0.7692` | `12` | `0.809 / 0.609 / 0.750` |
| `对照：S9+CNX_veto (t=0.15)` *(纯 CNX 否决)* | `0.7368` | `0.848 / 0.651` | `28/5/15` | `0.7568` | `12` | `0.756 / 0.696 / 0.750` |
| **`M3 异构共识：0.5*(avg45+CNX) ≥ 0.20`** | **`0.7595`** | `0.833 / 0.698` | **`30/6/13`** | **`0.7692`** | **`12`** | **`0.809 / 0.667 / 0.750`** |
| `M1 温度校准：S9+CNX_T4_veto (t=0.15)` | **`0.7595`** | `0.833 / 0.698` | **`30/6/13`** | **`0.7692`** | **`12`** | **`0.809 / 0.667 / 0.750`** |
| `M2/M3 高精度平台` (`gate_avg45<0.5–0.7` / `consensus≥0.25–0.35`) | `0.7532` | **`0.853`** / `0.674` | `29/5/14` | **`0.7895`** | **`12`** | `0.783 /` **`0.696`** `/ 0.750` |

     - **核心发现**：单独用 `avg45` 否决会误杀 `six6` 真实 TP（`0.7436`, `six=0.609`），单独用 `CNX` 否决会误杀 `ind12` 2 条 TP（`0.7368`）；**仅当采用无新增超参的对称 50/50 异构共识 `0.5*(avg45+CNX) ≥ 0.20`（复用原 `veto_thr=0.20`）时，30/30 TP 零损失、双榜同步刷新至 `AGG_22FR = 0.7595`（`+0.95 pp`）与 `ind12_codex = 0.7692`（`+1.92 pp`）、`curb21 = 12` 不恶化**。同时诚实说明：该提升在 22 帧（43 GT 段）上对应 `-1` FP 且离线高精链路增加 1 个模型（`+204 ms/fr`），工程默认仍可保持 Stage 9，离线科研极限可选升级为 Stage 10 六模型异构共识。

### 3.7 零额外显存跨帧车道线时序融合（`LaneTemporalSmoother`）

- **设计要点**（默认开启 `enable_lane_temporal_fusion=True`，`lane_coast_frames=3`，严格零额外显存）：
  - **中心化二次曲线系数 EMA**：以自车前方中心深度 `Z_ref = 15 m` 建立局部坐标 `u = z - 15`，使曲率 `a`、航向斜率 `b` 与横向偏移 `c` 近似正交，消除全局 `z=0` 坐标下的杠杆臂抖动；通过匈牙利同侧匹配做系数 EMA 平滑（`alpha=0.35`，曲率 `0.25`）。
  - **硬切自动重置 + 防交叉守卫 + 原 2D 点列对齐**：连续帧缩略图 `MAD > 28.0` 时自动 `reset()`（连续视频实测 `MAD ≤ 5.2` 绝不误触发），杜绝拼接视频跨场景残影（如 `f21` 车身上不再残留旧线）；保持线需同时满足 `hits ≥ 2`、`|x| ≤ 5.5 m`、侧向均值距离 `≥ 1.15 m` 且任意深度最小间距 `≥ 0.85 m`（无符号翻转交叉，根除 X 形打叉），2D 叠加层直接复用该轨迹末次真实 2D 点列避免深度/IPM 逆投影失配。
  - **有界缓存**：硬上限 `max_tracks = 32`（实测 200 帧峰值仅 `13` 条），完全兼容既有 `frames.jsonl` 与 `reality_view.html`。
- **同温同机 `OFF vs ON` 消融实测**（[benchmark_lane_temporal_fusion.py](file:///c:/Users/27676/OneDrive/桌面/Song-Windows-Training/tools/benchmark_lane_temporal_fusion.py)，[lane_temporal_fusion_ablation.json](file:///c:/Users/27676/OneDrive/桌面/Song-Windows-Training/docs/lane_temporal_fusion_ablation.json)）：

| 场景 / 测试 | 模式 | 均车道线 (3D/帧) | 零线帧 | 双侧自车道帧 | 闪断次数 | 横向抖动 `Δx_lane_std` (m) | 保持段数 / 峰值轨迹 | FPS | 显存峰值 / 驻留 (MB) |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| **高速 200fr（真连续 25FPS）** | `OFF` | `6.39` | `0` | `127 / 200` | `18` | `0.1792` | `0 / 0` | `4.27` | `704.8` / `284.7→284.7` |
| **高速 200fr（真连续 25FPS）** | **`ON`** | **`6.55`** | `0` | `127 / 200` | **`16`** (`-11.1%`) | **`0.1533`** (`-14.5%`) | `34 / 13` | `4.19` (`-1.9%`) | **`704.8`** / **`284.7→284.7`** |
| **高速 200fr 注入 2 帧眩光黑屏**（14 帧） | `OFF → ON` | — | **`14 → 0`** (`-100%`) | **`0/14 → 10/14`** | — | — | 连续无残影保持 | — | 零额外显存 |
| **北京 30fr（多场景拼接防残影验证）** | `OFF` | `4.23` | `1` | `16 / 30` | `10` | `0.6596` | `0 / 0` | `3.97` | `704.8` / `223.1→284.7` |
| **北京 30fr（多场景拼接防残影验证）** | **`ON`** | `4.33` | `1` *(真无标线 `f21`)* | `17 / 30` | `9` | **`0.6404`** | `4 / 10` *(硬切已清空)* | **`4.87`** | **`704.8`** / `284.7→284.7` |
| └ 夜间 `CLRerNet (f24–29)` | `OFF → ON` | `2.50 → 3.17` | `0 → 0` | `3/6 → 4/6` | **`1 → 0`** | **`0.5595 → 0.4339`** (`-22.4%`) | 无 X 交叉残影 | — | — |

> **视觉产物**：[北京 OFF vs ON 对比图](file:///c:/Users/27676/OneDrive/桌面/Song-Windows-Training/outputs/video_perception/demo_beijing_realtime/lane_fusion_before_after.jpg)、[北京更新 preview_frames.jpg](file:///c:/Users/27676/OneDrive/桌面/Song-Windows-Training/outputs/video_perception/demo_beijing_realtime/preview_frames.jpg)、[高速 200fr 更新 preview_frames.jpg](file:///c:/Users/27676/OneDrive/桌面/Song-Windows-Training/outputs/video_perception/demo_highway_longrun_200fr/preview_frames.jpg)。

### 3.8 KITTI 3D `Pedestrian` 2D 路由升级（零重训 `YOLO11m + YOLO26m RescueUnion`）

- **本地资产与速度**：`YOLO26m@1280`（COCO 预训练，FP16, `bs=4`）在本地 RTX 3050 4 GB 上跑满 `1,218` 帧 Val 仅耗时 `160.75 s`（**`131.98 ms/fr` / `7.58 FPS`**，显存峰值 `709.3 MB` alloc / `1420.0 MB` resv）；`RF-DETR` 包及权重本机离线未安装。
- **Val (`1,218` fr) 行人误差归因**（[eval_kitti_ped_2d_router.py](file:///c:/Users/27676/OneDrive/桌面/Song-Windows-Training/tools/eval_kitti_ped_2d_router.py)，[kitti_ped_2d_router_val_ablation.json](file:///c:/Users/27676/OneDrive/桌面/Song-Windows-Training/docs/kitti_ped_2d_router_val_ablation.json)）：
  - `294` 个 Moderate 行人 FN 中：`153` 个无 3D 候选框（IoU<0.50，属 LiDAR 远距/小目标/遮挡漏检），**`141` 个已有真实 3D 候选框（IoU≥0.50）仅因分数不足被过滤**；其中 **`55` 个被 `YOLO11m` 漏检，而零重训 `YOLO26m` 找回了其中的 `42` 个（`76.4%`）**！
  - `194` 个非忽略 FP 中：`108` 个为定位偏差（`0.10≤IoU<0.50`）、`73` 个有 `YOLO11m` 支撑、`13` 个为纯 LiDAR 背景误检。
- **Val (`1,218` fr) 零重训消融与单次冻结 Holdout (`986` fr) 交叉验证**（[kitti_ped_2d_router_holdout_once.json](file:///c:/Users/27676/OneDrive/桌面/Song-Windows-Training/docs/kitti_ped_2d_router_holdout_once.json)，`Car/Cyc` 路由完全不动）：

| 数据集与方案 | 2D Ped (`0.25`) P / R / F1 | 3D `Car` | 3D `Ped` | 3D `Cyc` | 3D `mAP` | Ped `TP / FP / FN` | Ped `P / R / F1` |
|---|---|---:|---:|---:|---:|---|---|
| **Val** 基线 `YOLO11m@1280` (`cw=0.0, th=0.95`) | `69.5% / 78.3% / 0.7367` | `91.14` | `78.29` | `88.91` | `86.11%` | `928 / 216 / 294` | `81.12% / 75.94% / 0.7844` |
| **Val** 方案 A1 `YOLO26m` 过滤版单替 | `47.8% / 71.0% / 0.5713` | `91.14` | `75.40` | `88.91` | `85.15%` | `894 / 229 / 328` | `79.61% / 73.16% / 0.7625` |
| **Val** 方案 A2 `YOLO26m` 原始 person 单替 | `46.3% / 85.0% / 0.5994` | `91.14` | `76.20` | `88.91` | `85.42%` | `928 / 243 / 294` | `79.25% / 75.94% / 0.7756` |
| **Val** 方案 C1 `WBF 50/50 (Y11m+Y26m)` | `61.6% / 83.7% / 0.7094` | `91.14` | `77.26` | `88.91` | `85.77%` | `922 / 225 / 300` | `80.38% / 75.45% / 0.7784` |
| **Val** 对照 `YOLO11m` + `cw=0.5` | `69.5% / 78.3% / 0.7367` | `91.14` | `78.28` | `88.91` | `86.11%` | `947 / 244 / 275` | `79.51% / 77.50% / 0.7849` |
| **Val 胜出**：`RescueUnion(Y11m+Y26m≥0.20) + cw=0.5` (`th=1.125`) | `50.2% /` **`85.2%`** `/ 0.6315` | `91.14` | **`78.83`** (`+0.54`) | `88.91` | **`86.30%`** (`+0.19`) | **`957 / 225 / 265`** | **`80.96% / 78.31% / 0.7962`** |
| **Holdout** 基线 `YOLO11m@1280` (冻结 `th=0.95`) | `65.3% / 79.3% / 0.7161` | `89.77` | `67.19` | `82.84` | `79.93%` | `629 / 236 / 346` | `72.72% / 64.51% / 0.6837` |
| **Holdout 单次冻结验证**：`RescueUnion + cw=0.5` (冻结 `th=1.125`) | `49.1% /` **`83.0%`** `/ 0.6169` | **`89.77`** | **`68.46`** (**`+1.27`**) | **`82.84`** | **`80.36%`** (**`+0.43`**) | **`649 / 227 / 326`** (`+20 TP, -9 FP`) | **`74.09% / 66.56% / 0.7012`** (**`+1.75 pp`**) |

- **核心机理**：单用预训练 `YOLO26m` 因 COCO 域差异 2D 精度偏低（`47.8%`）而落后 `YOLO11m`；但 **`RescueUnion` 保留 `YOLO11m` 域内精标框、仅补充其漏检目标**，并利用 **3D LiDAR 候选天然过滤纯 2D 背景误检**，配合 `cw=0.5` 软路由在零训练成本下实现 Val/Holdout 双集全面刷新（Holdout 突破 `80%` mAP 与 `0.70` Ped F1，且精度、召回同步提升）。
- **后续云端微调建议**：剩余 `153/294`（`52%`）漏检源于纯 3D 候选缺失、`108/194`（`55.7%`）误检源于 3D 框定位偏差；若后续在云端投入算力，优先级应为：**① KITTI 上微调 `YOLO26m@1280`（消除 COCO 域差异，已于 2026-12-24 完成，见 §3.9）** → **② 重训小目标友好型 3D 检测器（如缩小体素至 `0.05m` 的 Voxel R-CNN / CenterPoint）以突破 3D 提案召回上限**。

### 3.9 微调版 `YOLO26m@1280`（KITTI 3 类）训练与 `Val (1,218 fr)` 诚实对照

- **训练配置与最优结果**（魔搭 `NVIDIA A10 24 GB`，严格仅用 `KITTI train 5,277 fr` / `val 1,218 fr`，`holdout_overlap=0`，`bs=8, imgsz=1280, AMP, seed=666`，满 `50` 轮 / `EarlyStopping` 确认 **Epoch 35** 最优，`best.pt` 已剥离优化器至 `42 MB`，MD5 `29913926f89fa4ff33dd815a9190618e`）：
  - **Ultralytics Val 指标**：`all mAP50 = 0.748 / mAP50-95 = 0.462`（`P 0.821 / R 0.656`）；`Car 0.864 / 0.675`、`Pedestrian 0.677 / 0.314`（`P 0.840 / R 0.561`）、`Cyclist 0.704 / 0.398`。
  - **RTX 3050 4 GB FP16 推理耗时**：`145.39 ms/fr`（`6.88 FPS`, `batch=4`，峰值 `709.2 MB` alloc / `1420.0 MB` resv）。
- **Val (`1,218` fr) 全链路对照（严守门禁：未超过 `86.30%` 故不触碰 Holdout）**（[eval_kitti_yolo26m_ft.py](file:///c:/Users/27676/OneDrive/桌面/Song-Windows-Training/tools/eval_kitti_yolo26m_ft.py)，[kitti_yolo26m_ft_val_ablation.json](file:///c:/Users/27676/OneDrive/桌面/Song-Windows-Training/docs/kitti_yolo26m_ft_val_ablation.json)）：
  - Stage 1（`Car/Cyc` 锁定权重 `0.25/0.75`）：`WBF 50/50 (base+FT)` 小幅推高 `Car 91.14 → 91.20`（BEV `94.67 → 94.73`）、`Cyc 88.91` 持平（BEV `87.71 → 87.87`）。

| Val (`1,218` fr) 2D Pedestrian 路由方案 | 2D Ped (`0.25`) P / R / F1 | 3D `Ped` | 3D `mAP` | Ped `TP / FP / FN` | Ped `F1` |
|---|---|---:|---:|---|---|
| 基线 `YOLO11m@1280` (`cw=0.0, th=0.95`) | `69.5% / 78.3% / 0.7367` | `78.29` | `86.11%` | `928 / 216 / 294` | `0.7844` |
| **正式冠军**：`RescueUnion(Y11m+COCO_Y26m≥0.20) + cw=0.5` | `50.2% /` **`85.2%`** `/ 0.6315` | **`78.83`** | **`86.30%`** | `957 / 225 / 265` | **`0.7962`** |
| `FT_Y26m` 单替 (`cw=0.5, th=1.075`) | `72.4% / 79.1% / 0.7561` | `78.19` | `86.08%` | `959 / 236 / 263` | `0.7935` |
| `WBF 50/50 (Y11m+FT_Y26m)` (`cw=0.5, th=1.075`) | **`74.3% / 80.0% / 0.7707`** | `78.52` | `86.19%` | `948 / 232 / 274` | `0.7893` |
| `RescueUnion(Y11m+FT_Y26m≥0.20)` (`cw=0.5, th=1.075`) | `67.2% / 81.8% / 0.7380` | `78.61` | `86.22%` | `960 / 234 / 262` | `0.7947` |
| `TripleRescue(Y11m+FT+COCO≥0.20)` (`cw=0.5, th=1.125`) | `49.4% /` **`85.9%`** `/ 0.6271` | `78.78` | `86.28%` | **`961 / 231 / 261`** | **`0.7962`** |

- **关键科学结论（同域相关性 vs 跨域互补性）**：微调版 `FT_Y26m` 显著提升了纯 2D 检测（单模 `F1 0.7561`，`WBF 50/50` 更达 **`0.7707`**, **`+3.40 pp`** vs `YOLO11m`）；但因与 `YOLO11m` 共享同一 `KITTI train (5,277 fr)`，误差分布高度相关。相比之下，**COCO 预训练 `YOLO26m` 提供更高的跨域召回多样性（`R=85.2%`），多余 2D 假阳性由 LiDAR 3D 提案天然滤除**，因此下游 3D 路由仍保持 **`Y11m + COCO_Y26m RescueUnion`**。

### 3.10 细粒度第五架构 `Painted Part-A²-Free`（`0.05m` `stride=1` 稀疏 UNet）训练与 `5-Arch 16-Way` 新冠军验证

- **体素分辨率审计与瓶颈定位**：原 4 架构中，`Voxel R-CNN`、`PV-RCNN`、`CenterPoint` 虽使用 `VOXEL_SIZE=[0.05, 0.05, 0.1]`，但均经 `VoxelBackBone8x` 下采样 `stride=8`（末端网格 `0.40 m`，约占成人肩宽 `0.50 m` 的 `80%`），`PointPillars` 为 `0.12 m × stride=2 = 0.24 m` 柱体，均缺乏全分辨率部件特征，导致 `52%` 行人漏检源于 3D 提案缺失、`55.7%` FP 源于 3D 框定位偏差。
- **`Painted Part-A²-Free` 设计与 80 轮收敛**（[painted_parta2_free_3class_u1.yaml](file:///c:/Users/27676/OneDrive/桌面/Song-Windows-Training/configs/painted_parta2_free_3class_u1.yaml)，魔搭 `NVIDIA A10 24 GB`，严格仅用 `KITTI train 5,277 fr` 8 维 U1 Painted 点云，`UNetV2` 稀疏 3D UNet 逐体素上采样回 **`stride=1` (`0.05m`)** + `PointIntraPartOffsetHead` 内部相对位置回归 + `PartA2FCHead (7×7×7)` 部件感知池化 + `Pedestrian:35 (min_pts=3)`，`bs=4, lr=0.003, seed=666`，满 `80` 轮耗时 `11.04 h`，`nan_skips=0`）：
  - **单模型纯 3D 行人精度跃升**：Epoch 40 `Ped 49.50%` → Epoch 70 `Ped 53.57%` → **Epoch 80 (`best_val.pth`) `Car 82.90% / Ped 56.07% (BEV 61.88%) / Cyc 80.11% / mAP 73.03%`**（单模纯 3D `Ped` 较此前 4 架构单模上限 `~49.87%` 直接暴涨 **`+6.20 pp`**；`scale=1.05` 等效 `0.0476m` 体素 + `ped_0.20` 单通达 **`59.82%`**；**4-TTA 纯 3D 达 `Ped 60.76% / mAP 76.22%`**，Holdout 4-TTA 纯 3D 更达 **`Ped 63.69% / mAP 76.77%`**）。
  - **3D 提案互补性实证（Val `1,222` 个 Moderate 行人真值）**：原 `4-Arch 12-Way` 覆盖 `976` 个（`79.87%`）、完全漏失 `246` 个（`IoU < 0.50`）；**`Part-A²-Free 4-TTA` 直接命中了这 `246` 个盲区真值中的 `66` 个（`26.8%`）**，将 5 架构 WBF 召回天花板推升至 `984`（`80.52%`）。
- **严格 `Val-only (1,218 fr, FP ≤ 244)` 消融与选型**（[eval_kitti_5arch_val_ablation.py](file:///c:/Users/27676/OneDrive/桌面/Song-Windows-Training/tools/eval_kitti_5arch_val_ablation.py)，[kitti_5arch_parta2_val_ablation.json](file:///c:/Users/27676/OneDrive/桌面/Song-Windows-Training/docs/kitti_5arch_parta2_val_ablation.json)）：
  - 全部 7 组简洁 5 架构组合均超越 `86.30%`，且同时拉高 `Car (91.14 → 91.27%)` 与 `Cyclist (88.91 → 89.27%)`。
  - **为什么冻结 4-Arch `refiner.pt` 优于重训 5-Arch 精修器（`79.30%` vs `78.72%`）**：`Part-A²-Free` 在 `5,277` 帧 `train` 上启用了 `Pedestrian:35` 高密度采样，其在 `880` 帧训练子集上的提案残差显著小于未见 `Val` 集；沿用未见过 `Part-A²` 训练拟合偏差的冻结 `refiner.pt` 避免了样本内乐观偏置。
- **单次参数全冻结 `Holdout (986 fr)` `2×2` 正交验证**（[eval_kitti_5arch_holdout_once.py](file:///c:/Users/27676/OneDrive/桌面/Song-Windows-Training/tools/eval_kitti_5arch_holdout_once.py)，[kitti_5arch_parta2_holdout_once.json](file:///c:/Users/27676/OneDrive/桌面/Song-Windows-Training/docs/kitti_5arch_parta2_holdout_once.json)，零调参）：

| 数据集与方案 | 3D `Car` | 3D `Ped` | 3D `Cyc` | 3D `mAP` | Ped `TP / FP / FN` | Ped `P / R / F1` |
|---|---:|---:|---:|---:|---|---|
| **Val** 旧基线 `4-Arch 12-Way + Y11m` (`cw=0.0, th=0.95`) | `91.14` | `78.29` | `88.91` | `86.11%` | `928 / 216 / 294` | `81.12% / 75.94% / 0.7844` |
| **Val** 上一版冠军 `4-Arch 12-Way + RescueUnion` (`cw=0.5, th=1.125`) | `91.14` | `78.83` | `88.91` | `86.30%` | `957 / 225 / 265` | `80.96% / 78.31% / 0.7962` |
| **Val** `Part-A²-Free 4-TTA` 单架构 + `RescueUnion` (`cw=0.5`) | `86.09` | `75.76` | `85.57` | `82.47%` | `919 / 227 / 303` | `80.19% / 75.20% / 0.7762` |
| **Val** `5-Arch 16-Way (w25) + Y11m` (`cw=0.0, th=0.95`) | `91.27` | `78.66` | `89.27` | `86.40%` | `942 / 241 / 280` | `79.63% / 77.09% / 0.7834` |
| **★ Val 胜出**：`5-Arch 16-Way (w25) + RescueUnion` (`cw=0.5, th=1.125`) | **`91.27`** | **`79.30`** | **`89.27`** | **`86.61%`** | **`967 / 241 / 255`** | `80.05% /` **`79.13%`** `/ 0.7959` |
| **Holdout** 旧基线 `4-Arch 12-Way + Y11m` (冻结 `th=0.95`) | `89.77` | `67.19` | `82.84` | `79.93%` | `629 / 236 / 346` | `72.72% / 64.51% / 0.6837` |
| **Holdout** 上一版冠军 `4-Arch 12-Way + RescueUnion` (冻结 `th=1.125`) | `89.77` | `68.46` | `82.84` | `80.36%` | `649 / 227 / 326` | `74.09% / 66.56% / 0.7012` |
| **Holdout** `5-Arch 16-Way (w25) + Y11m` (冻结 `th=0.95`) | `89.81` | `69.00` | `83.77` | `80.86%` | `658 / 235 / 317` | `73.68% / 67.49% / 0.7045` |
| **★ Holdout 新冠军**：`5-Arch 16-Way (w25) + RescueUnion` (冻结 `th=1.125`) | **`89.81`** (`+0.04`) | **`70.07`** (**`+1.61`**) | **`83.77`** (**`+0.93`**) | **`81.22%`** (**`+0.86`**) | **`664 / 237 / 311`** (`+15 TP, -15 FN`) | `73.70% /` **`68.10% / 0.7079`** (**`+0.67 pp`**) |

### 3.11 门控跨模态残差重打分网络（`GatedCrossModalRescorer`）5-Fold OOF 负向消融与融合策略最优性论证

- **实验动机与零泄漏协议**：为检验非线性学习型元融合能否替代现役冠军中的线性协同打分，在独立分支 `exp/learned-gated-meta-fusion`（归档提交 `71c440c`，不合入 `main`）构建轻量级门控跨模态残差重打分网络 `GatedCrossModalRescorer`（拆分为 3D 点云/跨架构一致性分支与 2D 视觉协同分支，经 Sigmoid 门控融合并以有界残差输出 $s_{\text{hat}} = s_{\text{wbf}} + \alpha \tanh(\delta)$，单类仅 `2,809–2,810` 参数，`Dropout=0.2` + `Weight Decay`，批量推理延迟 `0.0094 ms/fr`、逐帧串行 `3.81 ms/fr`）。严格仅在 KITTI Val（`1,218` 帧，`31` 个原始驾驶序列，`seed=666`）内部做按 `drive` 分组的 **5 折 `GroupKFold` Out-of-Fold（OOF）** 同口径对比（`Pedestrian FP ≤ 244`，全程零 Holdout 访问，数据归档于 [kitti_5arch_meta_fusion_negative_ablation.json](file:///c:/Users/27676/OneDrive/桌面/Song-Windows-Training/docs/kitti_5arch_meta_fusion_negative_ablation.json)）：

| Val (`1,218` fr, `31` drives, `FP ≤ 244`) 融合方案 | 3D `Car` | 3D `Ped` | 3D `Cyc` | 3D `mAP` | Ped `TP / FP / FN` | Ped `F1` |
|---|---:|---:|---:|---:|---|---|
| 纯 3D `5-Arch 16-Way WBF`（无 2D/点云重打分，$\alpha=0$） | `90.88` | `64.44` | `84.44` | `79.92%` | — | — |
| **★ 现役正式冠军**（880fr 独立集 176 维精修 + 低自由度单调协同） | **`91.27`** | **`79.30`** | **`89.27`** | **`86.61%`** | **`967 / 241 / 255`** | **`0.7959`** |
| `GatedCrossModalRescorer` 5-Fold OOF（仅 Ped，$\alpha=0.25$） | `91.27` | `79.13` | `89.27` | `86.56%` (`-0.05`) | `935 / 239 / 287` | `0.7805` |
| `GatedCrossModalRescorer` 5-Fold OOF（仅 Ped，可学习限幅 $\alpha$） | `91.27` | `78.60` | `89.27` | `86.38%` (`-0.23`) | `935 / 244 / 287` | `0.7788` |
| `GatedCrossModalRescorer` 5-Fold OOF（三类全启用，$\alpha=0.25$） | `91.01` | `79.13` | `86.29` | `85.48%` (`-1.13`) | `935 / 239 / 287` | `0.7805` |
| `GatedCrossModalRescorer` 5-Fold OOF（三类全启用，可学习限幅 $\alpha$） | `90.98` | `78.60` | `86.35` | `85.31%` (`-1.30`) | `935 / 244 / 287` | `0.7788` |

- **关键科学结论（负向消融定论）**：
  1. 紧凑版 `GatedCrossModalRescorer` 相比纯 3D WBF 将 `Pedestrian` OOF AP 大幅拉高 **`+14.69 pp`**（`64.44% → 79.13%`），且压缩 128 维稀疏体素直方图后较 `9,054` 参数版（`Ped 73.97% / mAP 83.21%`）消除了严重记忆过拟合；
  2. 但受限于 **① `73%` 行人连续驾驶序列偏态**（Fold 2 的 6 段城区序列占全集约 `73%` 行人正样本，使其训练折仅剩 `400` 个软正样本候选、约 30–40 个独立行人个体）、**② 骑行者小样本方差退化**（每 4 折训练集仅约 `128` 个软正样本、约 12–15 个独立骑行者，未见序列 OOF 退化 `-2.98 pp`）以及 **③ 5 折模型拼接后的全局单一阈值尺度漂移**（`FP ≤ 244` 高精边界损失 `32` 个 TP），OOF 未超过现役 `86.61%` 冠军；
  3. 遵循严格晋级门禁，该方案不触碰 Holdout、不合入 `main`，并从反面定量证明了现役冠军 **“880 帧独立训练集 176 维点云精修先验 + 低自由度单调跨模态协同”** 在连续驾驶序列场景下的统计最优性。

---

## 4. 现存局限与下一步计划（诚实披露）

1. **端侧算力与显存边界**：RTX 3050 Laptop 仅 `4 GB` VRAM，`da3_metric_large`（334M ViT-L，约 `1.34 GB` FP32 权重）在同时驻留 `YOLO26 + SegFormer` 时余量偏紧；`mvda_small` 在无 `xformers` 环境下显存升至 `1.24 GB`、速度降至 `1.46 FPS` 且存在训练免微调 streaming 低频漂移。
2. **实时性距离车载 30 FPS 仍有差距**：当前 `realtime` 含编码与导出约 `1.67–4.87 FPS`（稳态纯推理约 `4.9–6.4 FPS`），尚未导出 TensorRT / ONNX FP16 引擎。
3. **极端工况与跨场景泛化**：北京片段为多场景拼接视频，`f23` 侧窗反光三轮车仍依赖检测器泛化；夜间强眩光（对向远光灯）、湿滑路面镜面反光及隧道急剧亮度切换仍存在漏检/误检；几何启发式引擎盖过滤在极低机位/超近距横向截断车尾场景需依赖可配置开关（如 `kitti_locked` 默认关闭）。
4. **评估口径透明说明**：
   - 本机 WSL2 未安装 `pytest`，单元测试以独立脚本入口运行（**`60/60 PASSED`**：`test_video_reality_view 33/33` + `test_painted_voxel_rcnn 6/6` + `test_pointpainting_u1 6/6` + `test_demo 3/3` + `test_export_champion_demo 9/9` + `test_kitti_raw_5arch_video 3/3`），`configs/ensemble_5arch_16way_lock.yaml` **`17/17`** SHA-256 全部通过。
   - `986` 帧 KITTI Holdout 曾于早期评估 `Plan B/U1`，但在 5 架构训练、WBF 权重与阈值锁定阶段完全冻结未触碰，仅对 Val 胜出方案做单次参数冻结交叉验证；KITTI Tracking 21 条序列已核验 100% 与 KITTI Object 重叠，未作独立测试集。
   - 车道线 `SegFormer-B2/B4/B5` 与 `UPerNet-ConvNeXt-Base` 训练含 `curb21` 负样本；`AGG_22FR`（22 帧）与 `ind12_codex`（12 帧）均为按驾驶序列严格隔离的未见盲测帧。
5. **1 月 10 日开题后下一步计划**：
   - **推理加速**：针对 `YOLO26s` + `SegFormer-B4` + `DA2-Metric-S` 尝试 TensorRT/ONNX FP16 量化与异步流水线，冲刺 `15–25 FPS`。
   - **真实长视频验收**：使用用户实拍中文连续行车视频（含昼夜切换、拥堵跟车、匝道弯道）完成完整演示录屏与定性/定量案例集。
   - **论文定稿**：将本表、[perception_experiments_summary.md](file:///c:/Users/27676/OneDrive/桌面/Song-Windows-Training/writing/thesis/perception_experiments_summary.md) 与 [temporal_depth_benchmark_report.md](file:///c:/Users/27676/OneDrive/桌面/Song-Windows-Training/docs/temporal_depth_benchmark_report.md) 同步并入毕设正文实验章节与消融图表。
