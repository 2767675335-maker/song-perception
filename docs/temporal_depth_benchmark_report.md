# 时序滤波与深度后端量化对比基准报告

- **环境**: RTX 3050 Laptop GPU (4 GB VRAM) / WSL2 Ubuntu-22.04 / `torch 2.5.1+cu124` / Branch `opt/temporal-depth-eval`
- **配置**: `mode=realtime`, `detector_profile=china_general (YOLO26s@640 FP16)`, `lane=segformer_b4 (day FP16) / CLRerNet (night CUDA FP16)`, `max_frames=30`
- **对照定义**: `legacy_ema`（`enable_temporal_filter=False`，原 `alpha=0.45` EMA + `age<=1` 无外推）vs `kf_coast`（`enable_temporal_filter=True`，常速卡尔曼滤波 + `coast_frames=3` 速度外推漏检保持）

## 1. 三场景 30 帧消融对比（旧版 vs +时序滤波）

| 场景 | 方案 | FPS | 端到端耗时 (s) | 显存峰值 (MB) | 检出 Car/Ped/Cyc | 车道线 (段/帧) | 连续轨迹数 (≥4帧) | 轨迹总帧数 | 断帧次数 / 缺失帧 | 原始 `z_std` (m) | 去趋势 `z_std` (m) | 帧间 `Δz_std` (m) | 帧间 `Δx_std` (m) | `Δyaw_std` (rad) |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `demo_beijing_realtime` | `legacy_ema` | 1.48 | 20.33 | 704.8 | 148/22/3 | 4.23 | 17 | 235 | 18 / 28 | 0.5441 | 0.3658 | 0.3452 | 0.2932 | 0.0514 |
| `demo_beijing_realtime` | `kf_coast` | 1.32 | 22.67 | 724.7 | 149/22/3 | 4.23 | 50 | 350 | 6 / 13 | 0.3932 | 0.1495 | 0.1731 | 0.2126 | 0.0147 |
| `demo_highway_continuous` | `legacy_ema` | 2.56 | 11.72 | 643.2 | 57/0/0 | 6.17 | 4 | 52 | 0 / 0 | 0.7518 | 0.2266 | 0.3393 | 0.3008 | 0.0906 |
| `demo_highway_continuous` | `kf_coast` | 2.60 | 11.55 | 662.5 | 57/0/0 | 6.17 | 5 | 58 | 0 / 0 | 0.8842 | 0.1886 | 0.222 | 0.208 | 0.0408 |
| `demo_kitti_yolo26_depth` | `legacy_ema` | 2.28 | 13.18 | 643.2 | 193/48/6 | 1.50 | 28 | 326 | 24 / 36 | 0.6274 | 0.3236 | 0.4102 | 0.3586 | 0.0506 |
| `demo_kitti_yolo26_depth` | `kf_coast` | 2.15 | 13.95 | 643.6 | 194/48/6 | 1.50 | 67 | 483 | 6 / 9 | 0.5279 | 0.1822 | 0.2077 | 0.2349 | 0.0167 |

### 抖动变化汇总（`kf_coast` 相对 `legacy_ema`）

- **`demo_beijing_realtime`**: 去趋势 `z_std` 0.3658 -> 0.1495 m (-59.1%), 帧间 `Δz_std` 0.3452 -> 0.1731 m (-49.9%), 帧间 `Δx_std` 0.2932 -> 0.2126 m (-27.5%), 轨迹覆盖帧数 235 -> 350。
- **`demo_highway_continuous`**: 去趋势 `z_std` 0.2266 -> 0.1886 m (-16.8%), 帧间 `Δz_std` 0.3393 -> 0.222 m (-34.6%), 帧间 `Δx_std` 0.3008 -> 0.208 m (-30.9%), 轨迹覆盖帧数 52 -> 58。
- **`demo_kitti_yolo26_depth`**: 去趋势 `z_std` 0.3236 -> 0.1822 m (-43.7%), 帧间 `Δz_std` 0.4102 -> 0.2077 m (-49.4%), 帧间 `Δx_std` 0.3586 -> 0.2349 m (-34.5%), 轨迹覆盖帧数 326 -> 483。

## 2. 深度后端 30 帧对比（`highway_continuous_demo_12s.mp4`）

### 2.1 单模块独立测速与路面时序抖动（`depth_interval=1`）

| 深度后端 | 可用 | 冷启动 (ms) | 稳态均值 (ms) | 稳态 FPS | 显存峰值 (MB) | 路面中位深度 (m) | 路面帧间 `diff_std` (m) | 120m 饱和占比 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `da2_metric_small` | 是 | 99.9 | 92.7 | 10.79 | 255.2 | 16.65 | 0.2922 | 0.0% |
| `mvda_small` | 是 | 384.5 | 290.4 | 3.44 | 1114.5 | 16.12 | 0.5943 | 46.7% |

### 2.2 端到端 30 帧对比（均开启 `kf_coast`）

| 深度后端 | `depth_interval` | FPS | 端到端耗时 (s) | 显存峰值 (MB) | 检出 Car | 连续轨迹 `z_std` 去趋势 (m) | 帧间 `Δz_std` (m) | 帧间 `Δx_std` (m) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `da2_metric_small` | 1 | 2.12 | 14.14 | 660.5 | 57 | 0.3111 | 0.3655 | 0.2336 |
| `mvda_small` | 1 | 1.46 | 20.50 | 1239.6 | 57 | 0.4227 | 0.2709 | 0.2139 |

## 3. 未接入后端与缺失依赖记录

- **`da2_metric_small`**: 已就绪 — Default stable outdoor metric depth (Depth-Anything-V2-Metric-Outdoor-Small)
- **`mvda_small`**: 已就绪 — Streaming Metric-Video-Depth-Anything-Small (28.4M, VKITTI+IRS, ~116 MB)
- **`da3_small`**: 未就绪（缺失：`python:depth_anything_3, weights:/mnt/c/Users/27676/AI/hf_cache/da3-small`） — Relative depth + pose only (34.3M); requires depth_anything_3 package
- **`da3_metric_large`**: 未就绪（缺失：`python:depth_anything_3, weights:/mnt/c/Users/27676/AI/hf_cache/da3metric-large`） — Metric ViT-L (334M, ~1.34 GB FP32); tight on 4 GB VRAM alongside YOLO26+SegFormer

## 4. 选型结论与建议

- **默认深度后端继续保持 `da2_metric_small` (`Depth-Anything-V2-Metric-Outdoor-Small`, FP16)**：在 RTX 3050 4 GB 上单模块稳态耗时快 **3.13×**（`92.7 ms` vs `290.4 ms`）、显存仅为 **22.9%**（`255.2 MB` vs `1114.5 MB`），天空无 `120 m` 截断饱和（`0.0%` vs `46.7%`）；路面近中景绝对尺度两者接近（`16.65 m` vs `16.12 m`）。端到端 `interval=1` 下 `mvda_small` 虽降低了车辆帧间 `Δz_std`（`0.3655 -> 0.2709 m`, `-25.9%`），但去趋势低频漂移 `z_std` 更高（`0.3111 -> 0.4227 m`, `+35.9%`）、FPS 下降 `-31.1%`（`2.12 -> 1.46`）且显存峰值升至 `1239.6 MB`（`+87.7%`），因此仅保留为可插拔实验对照后端。
- **3D 时序滤波（`kf_coast`）默认开启**：在三个 30 帧基准场景下将去趋势 `z_std` 降低 **16.8%–59.1%**、帧间 `Δz_std` 降低 **34.6%–49.9%**、帧间 `Δx_std` 降低 **27.5%–34.5%**、`Δyaw_std` 降低 **55.0%–71.4%**，并将北京/KITTI 场景轨迹断帧次数分别从 `18 -> 6`（`-66.7%`）和 `24 -> 6`（`-75.0%`）；原始 `legacy_ema` 开关（`--no-temporal-filter`）保留用于论文消融复现。
- **说明（检测数与环境细节）**：北京/KITTI 场景 `Car` 计数各差 `+1`（`148->149`、`193->194`），来自卡尔曼预测位置多匹配到 1 帧低置信度框（`0.18–0.24`）使其获得 `track_id` 后进入可见输出；`demo_beijing_realtime` 端到端 FPS `1.48 -> 1.32` 含夜间模型加载与 GPU 时钟波动，高速连续场景为 `2.56 -> 2.60`。本机 WSL2 未安装 `pytest`，单测通过独立 runner 执行（`test_video_reality_view 15/15` + 4 套车道线回归 `22/22` = **`37/37 PASSED`**）。
- **可视化产物**（本地 `outputs/video_perception/`）：每个 `+时序滤波` 场景均已更新 `preview_frames.jpg`、`annotated.mp4`、`frames.jsonl`、`summary.json` 与离线 `reality_view.html`。
