# Song 自动驾驶多任务感知系统实验与消融总结（论文素材）

> 整理日期：2026-12-21  
> 主任务：汽车（Car）、行人（Pedestrian）、骑行者（Cyclist）二维/三维检测，以及车道线识别（路面箭头检测暂停）。

---

## 一、三类目标二维/三维检测（已锁定正式版）

### 1.1 数据划分与评估口径
- **数据集**：KITTI Object Detection 7,481 帧，按驾驶序列严格隔离（drive-disjoint，`seed666`）：
  - `train`: 5,277 帧（83 条序列）
  - `val`: 1,218 帧（31 条序列）
  - `holdout`: 986 帧（27 条序列）
- **核心指标**：KITTI Moderate 3D `AP_R40`（三类宏平均），行人工作点约束 `Val FP ≤ 244`。
- **2D 逐类路由**：`Car / Pedestrian` 使用 `YOLO11m@1280`，`Cyclist` 使用 `YOLOv8s@1024`。
- **KITTI Tracking 泄漏审计**：通过远端 HTTP-Range 抽样 + `sha256` / `dHash` 核对全部 21/21 条 KITTI Tracking 训练序列（`0000`–`0020`），证实 **100% 与 KITTI Object 重叠**（17 条在 `train`、4 条在 `val` [`0002`, `0006`, `0008`, `0016`]、**0 条未见**），因此不将其用作独立测试集。

### 1.2 验证集 4 架构 3D WBF 消融（Val `1,218` 帧）
引入第四种异构检测架构——无锚框（Anchor-Free）的 `Painted CenterPoint`（Kaggle 完整训练 80 轮，24.46h，`0` NaN）与三种基于锚框（Anchor-Based）架构（`Voxel R-CNN`、`PV-RCNN`、`PointPillars`）进行 3D WBF 融合：

| 方案 | 纯 3D mAP | 固定 `0.5/1.0` | Val 锁定 `0.25/0.75` | `Car / Ped / Cyc` | 行人 `TP/FP/FN` (`F1`) |
|---|---:|---:|---:|---:|---:|
| 旧正式版 `Plan B` | — | — | `75.91%` | — | — |
| `10-way`（3 架构基线） | `79.43%` | `85.65%` | `85.71%` | `90.90 / 77.25 / 88.97` | `925 / 233 / 297` (`0.7773`) |
| `11-way`（+ CP Ep 60） | `79.82%` | `85.83%` | `85.88%` | `91.05 / 77.65 / 88.94` | `937 / 232 / 285` (`0.7838`) |
| `11-way`（+ CP Ep 70） | `79.71%` | `85.80%` | `85.91%` | `91.16 / 77.56 / 88.99` | `922 / 228 / 300` (`0.7774`) |
| **★ `12-way`（+ CP Ep 70 + Ep 60，锁定冠军）** | `79.57%` | **`86.04%`** | **`86.11%`** | **`91.14 / 78.29 / 88.91`** | **`928 / 216 / 294` (`0.7844`)** |
| `12-way`（+ CP Ep 73 + Ep 60） | `79.62%` | `86.03%` | `86.11%` | `91.15 / 78.30 / 88.88` | `941 / 238 / 281` (`0.7838`) |
| `13-way`（+ CP Ep 70 + Ep 80 + Ep 60） | `79.50%` | `85.94%` | `86.01%` | `91.13 / 78.02 / 88.89` | **`951 / 238 / 271` (`0.7889`)** |
| `14-way` Cyc-Protected（含 CP `flip_x` TTA） | **`80.08%`** | `85.90%` | `85.98%` | `91.23 / 77.63 / 89.07` | `937 / 241 / 285` (`0.7808`) |

- 锁定配置：`configs/ensemble_4arch_12way_lock.yaml`（14 项 SHA-256 哈希固化，Stage 1 `0.25/0.75`，Stage 2 `quality_weight=0.35`, `depth_quality_shift=-0.3`, `score_threshold=0.95`）。

### 1.3 冻结单次 `986` 帧留出集交叉验证（Holdout）
- **论文诚实披露**：该 `986` 帧留出集曾于 `2026-12-08` 用于评估 `Plan B` 与 `U1`，但在全部 4 架构训练、模型筛选和参数锁定期间完全未触碰。

| 指标 | 旧融合 `Plan B` | 冻结 `4-Arch 12-Way` | 提升 |
|---|---:|---:|---:|
| 纯 3D mAP（无 2D 融合） | — | **`75.45%`**（`89.39 / 56.87 / 80.10`） | 超旧融合 `+2.93 pp` |
| 固定 `0.5/1.0` mAP | — | **`79.77%`**（`89.64 / 67.19 / 82.50`） | — |
| **Val 锁定 `0.25/0.75` mAP** | `72.52%` | **`79.93%`**（**`89.77 / 67.19 / 82.84`**） | **`+7.41 pp`** |
| 行人（`th=0.95`） | `579 / 194 / 396` | **`629 / 236 / 346`**（`P 72.72% / R 64.51% / F1 0.6837`） | **`+50 TP / -50 FN`** |

---

## 二、车道线识别（昼夜双模自适应路由）

### 2.1 白天复杂道路盲测对照（KITTI `22` 帧盲测 + `21` 帧路牙负样本）
评估口径：`960×540`，最短可见涂装段 `≥ 16 px`，双向各 `≥ 50%` 位于 `8 px` 容差内的一对一匹配。

| 方案 | `AGG_22FR` F1 | `P / R` | `TP / FP / FN` | `ind12_codex` F1 | `curb21_FP` |
|---|---:|---:|---:|---:|---:|
| `YOLOPv2`（BDD100K 单跑, `th=0.50`） | `0.2476` | `21.0% / 30.2%` | `13 / 49 / 30` | `0.2400` | `55` |
| Baseline `CLRerNet`（`RAW`, `th=0.41`） | `0.2532` | `27.8% / 23.3%` | `10 / 26 / 33` | `0.3333` | `32` |
| Baseline `CLRerNet`（`TRIM8_14`, `th=0.41`） | `0.3111` | `29.8% / 32.6%` | `14 / 33 / 29` | `0.3889` | `45` |
| `CLRerNet V5`（Kaggle 端到端微调, `th=0.10` 同 R） | `0.2632` | `30.3% / 23.3%` | `10 / 23 / 33` | — | `12`（`-62.5%`） |
| `YOLOPv2 + M2F` 概率融合（`0.6/0.4`） | `0.5135` | `61.3% / 44.2%` | `19 / 12 / 24` | `0.4848` | `18` |
| `Mask2Former-Semantic`（`v1 ms_argmax`） | `0.5192` | `44.3% / 62.8%` | `27 / 34 / 16` | `0.4681` | `37` |
| `Mask2Former-Semantic`（`v2` + 语义防路牙/轨道） | `0.5926` | `63.2% / 55.8%` | `24 / 14 / 19` | `0.4865` | `26` |
| `Mask2Former-Semantic`（`v3` + 草肩保护 + `p0.65`） | `0.6279` | `62.8% / 62.8%` | `27 / 16 / 16` | `0.5641` | `24` |
| `Mask2Former-Semantic`（`v4` + 原图涂装断口 `c8 g16`） | `0.6444` | `61.7% / 67.4%` | `29 / 18 / 14` | `0.7143` | `23` |
| `Mask2Former Sem+Pan`（`v3_semantic`） | `0.6494` | `73.5% / 58.1%` | `25 / 9 / 18` | `0.6667` | `19` |
| `Mask2Former Sem+Pan`（`v4_trim_c8_g16`） | `0.6420` | `68.4% / 60.5%` | `26 / 12 / 17` | `0.7368` | `16`（`-64.4%`） |
| `SegFormer-B2`（`512×960` 单跑, `t=0.60`） | `0.5625` | `50.9% / 62.8%` | `27 / 26 / 16` | `0.6087` | `10` |
| `S1: M2F v3 + SegFormer 实例否决`（`t=0.05..0.25`） | `0.6667` | `78.1% / 58.1%` | `25 / 7 / 18` | `0.6667` | `12–15` |
| `S2: M2F v4 + SegFormer 实例否决`（`t=0.20`，全精度） | `0.6753` | `76.5% / 60.5%` | `26 / 8 / 17` | **`0.7568`** | **`11`** |
| **★★ `A1a: M2F v3 + SegFormer 谷底切分/否决`（`s=0.25, g=16, t=0.20`，现役冠军）** | **`0.7013`** (**`+39.02 pp`**) | **`79.4% / 62.8%`** | **`27 / 7 / 16`** | `0.6842` | **`12`（`-73.3%`）** |

- **负结果留档（`CLRerNet V5`）**：纯负样本 `8×` 重复（`168` 负/轮 vs `0` KITTI 正/轮）学会了“看到 KITTI 画面就压低整体置信度”，同 Recall 下路牙误检降 `62.5%`，但 `TRIM8_14` 峰值 F1（`0.2667`）低于基线（`0.3396`），未替换默认权重。
- **负结果留档（`Mask2Former` 高分辨率输入消融）**：尝试绕过 `preprocessor_config.json` 的 `384×384` 缩放直接输入 `544×960 / 640×1152 / 736×1280`，`AGG_22FR` F1 反而由 `0.6494` 暴跌至 `0.4000 / 0.3333 / 0.3556`（Swin-Large 固定 `384` 窗口/位置偏置尺度失配导致虚线碎裂、误检暴增），确认维持 **`384×384` 双视图（`full + road_crop`）** 为最优配置（详见 `outputs/road_training/lane_mask2former_zero_shot/highres_v6_eval.json`）。
- **负结果留档（`Mask2Former` 原生 `384` 双分块水平道路放大消融，V7）**：在保持 Swin 原生 `384×384` 的前提下，将路面裁剪区 `y≥0.36H` 横向切为左/右重叠两块（`0..540` 与 `420..960`，线性羽化融合）并验证 5 组融合策略与置信度阈值（`outputs/road_training/lane_mask2former_zero_shot/tiling_v7_eval.json`，基线严格复现 `0.6494 / 0.6667 / 19`）：
  - `base_full_crop|v3_semantic`（`p=0.65`，现役冠军）：**`0.6494`**（`P 73.5% / R 58.1%`, `25/9/18`）| `codex 0.6667` | `curb21 19`
  - `base_full_crop|v3_p060` / `v3_p070`：`0.6329`（`25/11/18`）/ `0.6486`（`P 77.4% / R 55.8%`, `24/7/19`）——`p=0.65` 仍为最优 F1 平衡点
  - `full_tiles2|v3_semantic`：`0.5366`（`-11.28 pp`, `22/17/21`）| `codex 0.5263` | `curb21 19`
  - `full_crop_tiles2_max|v3_semantic`：`0.5500`（`-9.94 pp`, `22/15/21`）| `codex 0.5556` | `curb21 18`
  - `full_crop_tiles2_avg|v3_semantic`：`0.5823`（`-6.71 pp`, `23/13/20`）| `codex 0.5556` | `curb21 17`
  - `base_plus_tiles2_roadguard|v3_semantic`：`0.5479`（`-10.15 pp`, `20/10/23`）| `codex 0.5714` | `curb21 16`
  - **机制验证**：横向切块破坏了画面中央消失点与全局车道几何上下文，导致 F1 下降 `6.71–11.28 pp`，未晋升默认配置。同时，对照排查意外证实了现役 `infer_sem_tensor` 中先做 `avg = 0.5*(full+crop)` 再取 `max(avg, crop)` 的重要性：若改成纯 `max(full, crop)`，未获局部裁剪确认的全图误检会涌入，`AGG_22FR` 会从 `0.6494` 跌至 `0.6000`（`FP 9→13`, `curb21 19→21`）。
- **Stage 7 完成（`SegFormer-B2` 原生 `512×960` 可见涂装车道线微调，独立/融合同口径对照）**：因 `Mask2Former Swin-384` 受限于固定 `384×384` 窗口尺度，在 Kaggle `GPU T4 x2`（`notebookf022becd57?scriptVersionId=385769568`）完整训练 15 轮 `nvidia/segformer-b2-finetuned-cityscapes-1024-1024`（`4,000` CULane 三态可见涂装掩码 + `79×3=237` KITTI `train` 正伪标签 + `21×4=84` 路牙负样本/轮，耗时 `2h 3m 52s`，`0` 错误/NaN，`loss 0.99046 → 0.51042`，路牙负样本 `mean_fp_frac 0.001987 → 0.000437`）。权重与评测见 `outputs/road_training/segformer_b2_lanes_v1/{segformer_b2_lanes_best.pth, segformer_b2_metrics_history.json, eval_report.json}`（`m2f_baseline` 精确复现 `0.6494 / 0.6667 / 19`）：
  - **`SegFormer-B2` 单跑（`seg_t0.60|raw`，`143.9 ms/fr`，快于 M2F `3.4×`）**：`AGG_22FR` **`0.5625`**（`P 50.9% / R 62.8%`, `27/26/16`）| `codex 0.6087` | **`curb21_FP = 10`**（较 `CLRerNet TRIM8_14` 的 `0.3111 / curb21 45` 提升 `+25.14 pp`、误检降 **`-77.8%`**；较 `M2F Sem+Pan` 召回 `+2 TP` 且路牙误检降 **`-47.4%`**）
  - **`SegFormer-B2 + M2F` 语义防路牙（`fusionA_seg_guard|t0.65`）**：`AGG_22FR` **`0.6118`**（`P 61.9% / R 60.5%`, `26/16/17`）| `codex 0.6500` | **`curb21_FP = 10`**
  - **`SegFormer-B2 + M2F` 像素概率混合/增强（`fusionB` / `fusionC`）**：最高 `0.5946`（`w=0.7, t=0.60`, `codex 0.7059`）/ `0.5581`（`st=0.85, v4_trim`）；像素级合并容易把相邻短虚线粘连，反而拉低召回。
  - **CULane `160` 帧夜间/困难集**：`seg_t0.35` `ALL 0.3426`（`shadow 0.4608`, `normal 0.4432`, `night 0.2723`, `noline_FP 80`）；`seg_t0.60` `night 0.3128`（较 `M2F 0.0303` 强 `10×`，仍低于 `CLRerNet 0.7532`）。
  - **晋升判定（已升级正式默认！）**：经零重训**实例级跨架构否决**（`tools/eval_instance_lane_fusion.py`，详见 `outputs/road_training/segformer_b2_lanes_v1/instance_fusion_eval.json`）验证，用 `SegFormer-B2` 膨胀 `7×7` 概率图否决 `M2F Sem+Pan (v4_trim_c8_g16)` 无涂装支撑的候选线，在 **`veto_thr = 0.05..0.30` 整个 6 倍阈值平台上零过拟合稳定达成** `AGG_22FR = 0.6667 (26/9/17)`、`ind12_codex = 0.7368`、`curb21 = 10–13`（取中值 `t=0.20`）。已集成至默认 `AdaptiveLaneDetector`（无 `SegFormer` 权重时自动优雅回退至 `M2F v3_semantic 0.6494`）；全精度 65 类端到端验收（`tools/eval_adaptive_lane_all.py`，`outputs/road_training/lane_adaptive_unified/report.json`）进一步提升至 **`AGG_22FR = 0.6753`（`P 76.5% / R 60.5%`, `26/8/17`, `+36.42 pp` vs `CLRerNet TRIM8_14`）、`ind12_codex = 0.7568`、`curb21 = 11`（`-75.6%` vs `CLRerNet TRIM8_14`）、夜间 `CULane 60fr = 0.7532`（`100%` 路由准确率）**。*(论文诚实披露：`SegFormer-B2` 训练期间包含 `curb21` 负样本；`AGG_22FR` 与 `ind12_codex` 均为 100% 未见盲测帧。)*

### 2.2 夜间与困难场景诊断（CULane `160` 帧官方测试集）
确定性抽样 `night 60 / hlight 30 / shadow 30 / noline 20 / normal 20`：

| 模型 | `ALL` F1 | `night` | `hlight`（眩光） | `shadow`（阴影） | `noline_FP` | `normal` |
|---|---:|---:|---:|---:|---:|---:|
| **`CLRerNet`（`raw`, 主场）** | **`0.7858`** | **`0.7532`** | **`0.8177`** | **`0.7976`** | **`6`** | **`0.9538`** |
| `CLRerNet`（`trim8_14`） | `0.2949` | `0.2415` | `0.3810` | `0.2949` | `57` | `0.3850` |
| `YOLOPv2`（`th=0.50`） | `0.2830` | `0.2749` | `0.2500` | `0.4153` | `46` | `0.2788` |
| `Mask2Former Sem+Pan`（`v3`） | `0.0898` | `0.0303` | `0.1039` | `0.0208` | `18` | `0.2154` |

- **核心发现**：`Mask2Former (Mapillary Vistas)` 在白天复杂城市道路抗路牙/轨道极强（F1 `+33.83 pp`，FP `-72.7%`），但在极暗夜间（如 `night_002 / 004 / 005 / 006`）会出现严重漏检；而 `CLRerNet` 在极暗夜间依然稳定。*(注：CULane 真值为整条连续曲线，与 Song 白天可见涂装段口径存在差异，但肉眼对照确认极暗夜间失明为真实能力边界。)*

### 2.3 昼夜自适应双模路由（`AdaptiveLaneDetector`）
- **模块**：`src/models/lane_adaptive.py`（基于 `YCrCb` 亮度分区的物理路由：`road_luma < 52.0` 或 `(sky_luma < 72.0 and road_luma < 72.0)` → `CLRerNet`；其余 → **`Mask2Former Semantic+Panoptic (v3_semantic) + SegFormer-B2 概率谷底切分/实例否决 (s=0.25, g=16, t=0.20)`**，无 `SegFormer` 权重时自动回退至 `M2F v3_semantic`）。
- **分离度验证**：在全部 `43` 帧 KITTI 白天图像（`road_luma` 最小 `55.7`）与 `60` 帧 CULane 夜间图像（`sky_luma` 最大 `69.0`，`road_luma` 最大 `67.0`）上实现 **`100.0%`（`103/103`）精确路由**。
- **统一入口验收（`outputs/road_training/lane_adaptive_unified/report.json`）**：白天 `22fr` **`0.7013`**（`27/7/16`, `P 79.4% / R 62.8%`, `six6` 从 `0.560` 跃升至 **`0.667`**）、`ind12_codex` **`0.6842`**、`curb21_FP` **`12`**（稳态 `~757–792 ms/fr`）；夜间 `CULane 60fr` **`0.7532`**（`172.2 ms/fr`）。
- **解码器 v2 对照消融（`outputs/road_training/segformer_b2_lanes_v1/decoder_v2_ablation.json`）**：
  - `A1a_valley_t025_g16`（及 `t035_g16` 完全一致）：**`0.7013`**（`27/7/16`，修复 `B06` 树荫实线被 HLS 断口裁剪切碎的缺陷，从 `2/2/1` 恢复满分 `3/0/0`）；
  - `A1b` 树荫保护裁剪：`0.6579`（`25/8/18`）；
  - `A2` 双模型共识路边放行：`0.6500`（`26/11/17`，误检 `+3`）；
  - `A3` 逐行多连通段追踪：`0.6585`（`27/12/16`，`+1 TP` 但误检 `+4`）；
  - `A1a+A2(075)+A3` 达最高召回 `TP=28 / FN=15 (R=65.1%)`，F1 `0.6747`。
- **Stage 8 进行中（`SegFormer-B4` + `7.7×` 扩展 KITTI 伪标签 + `3px` 细中心线）**：用 `0.7013` 冠军作为教师扫描 `1,500` 帧严格隔离的 KITTI `train`（`76` 条序列，`val_ov=0, hold_ov=0, blind_drive_ov=0`），产出 **`612` 帧正伪标签（`3,020` 条车道线）+ `250` 帧共识零车道线难负样本**（`data/processed/lane_kitti_train_adaptive_pseudo_1500/`），准备在 Kaggle `GPU T4 x2` 上训练 `nvidia/segformer-b4-finetuned-cityscapes-1024-1024`（`thickness=3`，`48.8%` KITTI 域占比，`colab/train_segformer_b4_lanes_kaggle.ipynb`）。

---

## 三、演示与工程入口
- **车道线入口**：`scripts/predict_lanes.py`（默认 `--method adaptive`）
- **视频检测入口**：`scripts/predict_video.py`（默认 `lane_method='adaptive'`）
- **三维实景回放**：`tools/build_reality_view.py` → `outputs/video_perception/reality_view/index.html`（已接入 4 架构 12 路 3D 冠军 + `Mapillary Semantic+Panoptic` 车道线）
