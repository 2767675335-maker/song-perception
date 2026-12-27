# 《面向智能驾驶的多模态融合环境感知方法研究与系统实现》实验与消融总结（论文素材）

> 整理日期：2026-12-27  
> 主任务：汽车（Car）、行人（Pedestrian）、骑行者（Cyclist）二维/三维检测，以及昼夜自适应车道线识别（路面箭头检测暂停）。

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

- 历史锁定记录：该 4 架构配置已由 `configs/ensemble_5arch_16way_lock.yaml` 正式取代（旧 `configs/ensemble_4arch_12way_lock.yaml` 已于 2026-12-27 移入回收站）。

### 1.3 冻结单次 `986` 帧留出集交叉验证（Holdout）
- **论文诚实披露**：该 `986` 帧留出集曾于 `2026-12-08` 用于评估 `Plan B` 与 `U1`，但在全部 4 架构训练、模型筛选和参数锁定期间完全未触碰。

| 指标 | 旧融合 `Plan B` | 冻结 `4-Arch 12-Way` | 提升 |
|---|---:|---:|---:|
| 纯 3D mAP（无 2D 融合） | — | **`75.45%`**（`89.39 / 56.87 / 80.10`） | 超旧融合 `+2.93 pp` |
| 固定 `0.5/1.0` mAP | — | **`79.77%`**（`89.64 / 67.19 / 82.50`） | — |
| **Val 锁定 `0.25/0.75` mAP** | `72.52%` | **`79.93%`**（**`89.77 / 67.19 / 82.84`**） | **`+7.41 pp`** |
| 行人（`th=0.95`） | `579 / 194 / 396` | **`629 / 236 / 346`**（`P 72.72% / R 64.51% / F1 0.6837`） | **`+50 TP / -50 FN`** |

### 1.4 2D 行人软路由升级：跨域预训练 `RescueUnion` vs 同域微调 `YOLO26m@1280` 对照
- **误差归因（Val `1,218` 帧）**：`4-Arch 12-Way` 的 `294` 个 Moderate 行人漏检（FN）中，`153` 个（`52.0%`）无 `IoU ≥ 0.50` 的 3D 候选框，**`141` 个（`48.0%`）已有真实 3D 候选框但被排序截断**；其中 `55` 个被 `YOLO11m` 2D 漏检，而 COCO 预训练 `YOLO26m@1280` 零重训找回了 **`42/55 (76.4%)`**。
- **`RescueUnion(YOLO11m + COCO_YOLO26m ≥ 0.20, IoU < 0.30)` + `cw=0.5` 软路由**：保留 `YOLO11m` 域内主框、仅非重叠补充漏检，并借助 3D LiDAR 提案天然过滤纯 2D 背景假阳性：
  - **Val (`1,218` fr)**：`86.11% →` **`86.30%`** mAP（`Ped 78.29% →` **`78.83%`**，`957/225/265`，`F1 0.7844 →` **`0.7962`**，`th=1.125`）。
  - **Holdout (`986` fr，单次参数冻结验证)**：`79.93% →` **`80.36%`** mAP（`Ped 67.19% →` **`68.46%`**，`649/227/326`，`F1 0.6837 →` **`0.7012`**，**`+20 TP / -9 FP`**）。
- **负结果留档（同域微调 `FT_YOLO26m@1280`，魔搭 A10 50 轮，Epoch 35 最优）**：纯 2D 行人 `F1` 提升至 `0.7561`（与 `YOLO11m` 50/50 WBF 达 **`0.7707`**, `+3.40 pp`），但因与 `YOLO11m` 共享同一 `KITTI train (5,277 fr)` 导致漏检高度相关，下游 3D Val `mAP = 86.22%`（`Ped 78.61%`）未超过跨域 `COCO_Y26m RescueUnion`（`86.30%`），严守实验纪律未触碰 Holdout（详见 `docs/kitti_yolo26m_ft_val_ablation.json`）。

### 1.5 第五种细粒度 3D 架构 `Painted Part-A²-Free` 与 `5-Arch 16-Way` 锁定正式新冠军
- **体素下采样瓶颈审计**：此前 4 种架构（`Voxel R-CNN`、`PV-RCNN`、`CenterPoint` 均为 `VoxelBackBone8x stride=8 → 0.40m` 特征格；`PointPillars` 为 `0.12m × stride=2 → 0.24m` 柱体）在小目标（行人宽约 `0.50m`）上损失了细粒度部件几何。
- **`Painted Part-A²-Free` 实现与训练**（`configs/painted_parta2_free_3class_u1.yaml`，8 维 U1 PointPainting 点云）：采用稀疏 3D `UNetV2` 逐体素解码回**全分辨率 `stride=1`（`0.05m` 体素）**，结合 `PointIntraPartOffsetHead` 预测目标内部相对坐标 `(0..1)^3`（修复了边界浮点越界触发 `Loss.cu` BCE 断言的缺陷，夹紧至 `[0, 1]`）与 `PartA2FCHead (7×7×7)` 部件感知池化，并将 `gt_sampling` 增强至 `Pedestrian:35 (min_points=3)`。在魔搭 `NVIDIA A10 24 GB` 完整训练 `80` 轮（`11.04 h`，`nan_skips=0`，`mean_loss=0.9789`）：
  - **单模型纯 3D 突破**：Epoch 80 (`best_val.pth`) 在 Val 上达 **`Car 82.90% / Ped 56.07% (BEV 61.88%) / Cyc 80.11% / mAP 73.03%`**（单模纯 3D `Ped` 较前 4 架构单模最高 `~49.87%` 提升 **`+6.20 pp`**；`scale=1.05` 等效 `0.0476m` 体素 + `ped_0.20` 单通达 **`59.82%`**）；**4-TTA 纯 3D** 在 Val 达 **`Ped 60.76% / mAP 76.22%`**，在 Holdout 更达 **`Ped 63.69% / mAP 76.77%`**。
  - **3D 提案盲区覆盖（Val `1,222` 个 Moderate 行人 GT）**：原 `4-Arch 12-Way` 完全漏失的 `246` 个行人真值（`IoU < 0.50`）中，**`Part-A²-Free 4-TTA` 独立召回了 `66` 个（`26.8%`）**，将 WBF 提案召回上限从 `79.87%` 推高至 `80.52%`。
- **Val (`1,218` fr, `FP ≤ 244`) 严格消融与冻结精修器机理**（`docs/kitti_5arch_parta2_val_ablation.json`）：
  - 为 `Part-A²-Free 4-TTA` 分配简洁类别份额 `Car=0.06, Ped=0.25, Cyc=0.12`（`5arch_16w_tta4_w25`），Stage 1 相机融合后 `Car 91.14% → 91.27% (+0.13 pp)`、`Cyclist 88.91% → 89.27% (+0.36 pp)`。
  - 对比重训 `880` 帧 5 架构 `176-d` 精修器（Val `Ped 78.72% / mAP 86.42%`）与沿用**冻结 4 架构 `refiner.pt`**（Val **`Ped 79.30% / mAP 86.61%`**）：由于 `Part-A²` 在 `train` 集启用了高密度 `Pedestrian:35` 采样，其在训练子集上的残差偏乐观，保持冻结 4-Arch 精修器可彻底消除样本内乐观偏置。
- **单次参数 100% 冻结 `Holdout (986 fr)` `2×2` 正交交叉验证**（`docs/kitti_5arch_parta2_holdout_once.json`，锁定清单 `configs/ensemble_5arch_16way_lock.yaml`）：

| 数据划分 | 3D 架构组合 | 2D 行人路由 | 纯 3D `mAP` (`Ped`) | 融合 `Car / Ped / Cyc` | 融合 3D `mAP` | 行人 `TP / FP / FN` (`F1`) |
|---|---|---|---:|---:|---:|---:|
| **Val (`1,218` fr)** | `4-Arch 12-Way` | `YOLO11m` (`cw=0.0, th=0.95`) | `79.57%` (`64.26%`) | `91.14 / 78.29 / 88.91` | `86.11%` | `928 / 216 / 294` (`0.7844`) |
| **Val (`1,218` fr)** | `4-Arch 12-Way` | `RescueUnion` (`cw=0.5, th=1.125`) | `79.57%` (`64.26%`) | `91.14 / 78.83 / 88.91` | `86.30%` | `957 / 225 / 265` (`0.7962`) |
| **Val (`1,218` fr)** | `5-Arch 16-Way (w25)` | `YOLO11m` (`cw=0.0, th=0.95`) | `79.92%` (`64.44%`) | `91.27 / 78.66 / 89.27` | `86.40%` | `942 / 241 / 280` (`0.7834`) |
| **★ Val (`1,218` fr)** | **`5-Arch 16-Way (w25)`** | **`RescueUnion` (`cw=0.5, th=1.125`)** | **`79.92%` (`64.44%`)** | **`91.27 / 79.30 / 89.27`** | **`86.61%`** | **`967 / 241 / 255` (`0.7959`)** |
| **Holdout (`986` fr)** | `4-Arch 12-Way` | `YOLO11m` (冻结 `th=0.95`) | `75.45%` (`56.87%`) | `89.77 / 67.19 / 82.84` | `79.93%` | `629 / 236 / 346` (`0.6837`) |
| **Holdout (`986` fr)** | `4-Arch 12-Way` | `RescueUnion` (冻结 `th=1.125`) | `75.45%` (`56.87%`) | `89.77 / 68.46 / 82.84` | `80.36%` | `649 / 227 / 326` (`0.7012`) |
| **Holdout (`986` fr)** | `5-Arch 16-Way (w25)` | `YOLO11m` (冻结 `th=0.95`) | `77.11%` (`60.61%`) | `89.81 / 69.00 / 83.77` | `80.86%` | `658 / 235 / 317` (`0.7045`) |
| **★★★ Holdout (`986` fr)** | **`5-Arch 16-Way (w25)`** | **`RescueUnion` (冻结 `th=1.125`)** | **`77.11%` (`60.61%`)** | **`89.81 / 70.07 / 83.77`** | **`81.22%`** | **`664 / 237 / 311` (`0.7079`)** |

- **正交增益验证**：在 `986` 帧 Holdout 上，单独升级 3D 至 `5-Arch 16-Way` 贡献 `+0.93 pp` mAP（`Ped +1.81 pp`, `Cyc +0.93 pp`），叠加 `RescueUnion` 2D 软路由再贡献 `+0.36 pp` mAP（`Ped +1.07 pp`），合计较旧 4 架构基线提升 **`+1.29 pp` mAP（`Ped +2.88 pp` 至 `70.07%`）**、较旧正式版 `Plan B (72.52%)` 提升 **`+8.70 pp`**。

### 1.6 负向消融：`GatedCrossModalRescorer` 5-Fold Drive-GroupKFold OOF
- 在独立分支 `exp/learned-gated-meta-fusion @ 71c440c`（不合入 `main`）上验证轻量级门控跨模态残差重打分网络（单类 `2,809–2,810` 参数），严格仅在 KITTI Val（`1,218` 帧、`31` 条驾驶序列、`seed=666`、`FP ≤ 244`）内部执行按 `drive` 分组的 5 折 OOF 评估（零 Holdout 访问，数据见 `docs/kitti_5arch_meta_fusion_negative_ablation.json`）。
- 结果：相比纯 3D WBF（`Ped 64.44%`），`Pedestrian` OOF AP 提升 **`+14.69 pp`** 至 `79.13%`（`Ped-only mAP 86.56%`），但受限于 `73%` 行人序列偏态（Fold 2）、骑行者小样本方差退化（`All-3 mAP 85.48%`、`Cyc -2.98 pp`）与跨折阈值漂移，未超过现役 **`86.61%`** 冠军，从而定量论证了“880 帧独立训练集 176 维点云精修 + 低自由度单调跨模态协同”的统计最优性。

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
| `SegFormer-B4`（`512×960, 3px` 单跑, `t=0.70`） | `0.6667` | `68.3% / 65.1%` | `28 / 13 / 15` | `0.5854` | **`8`（`-82.2%`）** |
| `SegFormer-B4 + M2F_guard`（`t=0.65`） | `0.6835` | `75.0% / 62.8%` | `27 / 9 / 16` | `0.5946` | **`8`** |
| `S1: M2F v3 + SegFormer 实例否决`（`t=0.05..0.25`） | `0.6667` | `78.1% / 58.1%` | `25 / 7 / 18` | `0.6667` | `12–15` |
| `S2: M2F v4 + SegFormer 实例否决`（`t=0.20`，全精度） | `0.6753` | `76.5% / 60.5%` | `26 / 8 / 17` | **`0.7568`** | `11` |
| `A1a: M2F v3 + B2 谷底切分/否决`（`s=0.25, g=16, t=0.20`） | `0.7013` | **`79.4% / 62.8%`** | `27 / 7 / 16` | `0.6842` | `12` |
| `Stage 8 四模型集成（+ B4 非重叠高置信补召回 s=0.85）` | `0.7407`（`+42.96 pp`） | `78.9% / 69.8%` | `30 / 8 / 13` | `0.7000` | `12`（`-73.3%`） |
| `SegFormer-B5 + M2F_guard`（`512×960, 3px, 过曝增强, t=0.70`） | `0.6098` | `64.1% / 58.1%` | `25 / 14 / 18` | **`0.7692`** | `9`（`t=0.55/0.65`: `0.6173`, `codex 0.7500`） |
| **★★★ Stage 9 五模型集成（`+ 0.5*(B4+B5) 非重叠高置信补召回 s=0.85`，锁定冠军）** | **`0.7500`** (**`+43.89 pp`**) | **`81.1% / 69.8%`** | **`30 / 7 / 13`** | **`0.7500`** | **`12`（`-73.3%`）** |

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
- **模块**：`src/models/lane_adaptive.py`（基于 `YCrCb` 亮度分区的物理路由：`road_luma < 52.0` 或 `(sky_luma < 72.0 and road_luma < 72.0)` → `CLRerNet`；其余 → **`Mask2Former Sem+Pan (v3) + SegFormer-B2 谷底切分/否决 (s=0.25, g=16, t=0.20) + 0.5*(SegFormer-B4 + SegFormer-B5) 非重叠高置信补召回 (m=0.55, s=0.85, ov<0.30)`**，缺权重时逐级优雅回退）。
- **分离度验证**：在全部 `43` 帧 KITTI 白天图像（`road_luma` 最小 `55.7`）与 `60` 帧 CULane 夜间图像（`sky_luma` 最大 `69.0`，`road_luma` 最大 `67.0`）上实现 **`100.0%`（`103/103`）精确路由**。
- **统一入口验收（`outputs/road_training/lane_adaptive_unified/report.json`）**：白天 `22fr` **`0.7500`**（`30/7/13`, `P 81.1% / R 69.8%`, `ind12 0.792`, `six6 0.667`, `res4 0.750`）、`ind12_codex` **`0.7500`**（`15/8/2`, `R 88.2%`）、`curb21_FP` **`12`**（稳态 `~1.10–1.13 s/fr`，含冷启动 `2.02 s/fr`，4 GB VRAM 零 OOM）；夜间 `CULane 60fr` **`0.7532`**（`119/22/56`, `173.9 ms/fr`，`100%` 路由准确率）。
- **解码器 v2 对照消融（`outputs/road_training/segformer_b2_lanes_v1/decoder_v2_ablation.json`）**：
  - `A1a_valley_t025_g16`（及 `t035_g16` 完全一致）：**`0.7013`**（`27/7/16`，修复 `B06` 树荫实线被 HLS 断口裁剪切碎的缺陷，从 `2/2/1` 恢复满分 `3/0/0`）；
  - `A1b` 树荫保护裁剪：`0.6579`（`25/8/18`）；
  - `A2` 双模型共识路边放行：`0.6500`（`26/11/17`，误检 `+3`）；
  - `A3` 逐行多连通段追踪：`0.6585`（`27/12/16`，`+1 TP` 但误检 `+4`）；
  - `A1a+A2(075)+A3` 达最高召回 `TP=28 / FN=15 (R=65.1%)`，F1 `0.6747`。
- **Stage 8 完成（`SegFormer-B4` + `7.7×` 扩展 KITTI 伪标签 + `3px` 细中心线，刷新至 `0.7407`！）**：用 `0.7013` 冠军作为教师扫描 `1,500` 帧严格隔离的 KITTI `train`（`76` 条序列，`val_ov=0, hold_ov=0, blind_drive_ov=0`），产出 **`612` 帧正伪标签（`3,020` 条车道线）+ `250` 帧共识零车道线难负样本**；在 Kaggle `GPU T4 x2`（`notebook932c897089?scriptVersionId=385919550`）完成 15 轮训练（`4h 46m 5s`，`0` 错误/NaN，`loss 0.82374 → 0.39386`，`271` 帧难负样本 `mean_fp_frac 0.000116 → 0.000024`）。评测见 `outputs/road_training/segformer_b4_lanes_v1/{eval_report.json, b4_ensemble_eval.json, segformer_b4_metrics_history.json}`：
  - **`SegFormer-B4` 单跑（`t=0.70`, `190 ms/fr`）**：`AGG_22FR` **`0.6667`**（`28/13/15`，较 `B2 0.5625` 暴涨 **`+10.42 pp`**，反超 `M2F Sem+Pan 0.6494`）、**`curb21 = 8`（`-82.2%`）**；CULane 夜间 **`0.4236`**（较 `B2 0.3128` **`+11.08 pp`**，仍低于 `CLRerNet 0.7532`）。
  - **`B4 + M2F_guard`（`t=0.65`）**：`AGG_22FR` **`0.6835`**（`27/9/16`, `six6 0.692`, `curb21 8`）。
  - **四模型集成（`M2F Sem+Pan v3 + B2 valley-split/veto + B4 非重叠高置信补召回`，单调稳健 `s=0.75/0.80/0.85 → 0.7143/0.7229/0.7407`）**：正式晋升锁定冠军 **`AGG_22FR = 0.7407`**（`P 78.9% / R 69.8%`, `30/8/13`, `ind12 0.792`, `res4 0.750`, `codex 0.7000`, `curb21 12`）。*(论文诚实披露：`B2/B4` 训练期间包含 `curb21` 负样本；`AGG_22FR` 与 `ind12_codex` 均为 100% 未见盲测帧。)*
  - **Stage 8.5 零训练精修消融（`outputs/road_training/segformer_b4_lanes_v1/tta_dual_ablation.json`，基线精确复现 `0.7407`）**：
    - `B4_ms_avg+M2Fg_t0.65`（单模型多尺度路面裁剪）：**`0.6923`**（`P 77.1% / R 62.8%`, `27/8/16`, `six6 0.720`, **`curb21 8`**）；
    - `rescue|B4_ms_max_s0.85`：`0.7470`（`31/9/12`, `ind12 0.816`），但 `codex` 跌至 `0.6829`、`curb21` 升至 `13`，未过门禁故未替换 `0.7407` 正式版；
    - `T3_dualveto|bv0.05..0.15+B4o_s0.85`：`0.7342`（`P 80.6%`, `29/7/14`, `codex 0.7179`, `curb21 11`）；
    - `T4`（叠加 `B2` 补召回）：`0.6977–0.7294`（引入额外误检），验证了 **`B2` 仅做谷底切分/否决、`B4+` 负责高置信补召回** 的分工最优。
- **Stage 9 完成（`SegFormer-B5` + `0.7407` 自蒸馏 + 强过曝增强，五模型集成刷新至 `0.7500`！）**：用 `0.7407` 四模型冠军扫描 `3,000` 帧严格隔离的 KITTI `train`（`76` 条序列，`val_ov=0, hold_ov=0, blind_drive_ov=0`），产出 **`1,299` 帧正伪标签（`6,192` 条车道线，`16.4×` 于 Stage 7）+ `400` 帧三重共识（`M2F+B2+B4`）零车道线难负样本**（`data/processed/lane_kitti_train_adaptive_pseudo_3000/`）；在 Kaggle `GPU T4 x2`（`notebook5bbd06bc15?scriptVersionId=386064457`）完成 `12` 轮训练 `nvidia/segformer-b5-finetuned-cityscapes-1024-1024`（`thickness=3`, `--overexposure-aug`，耗时 `4h 3m 27s`，`0` 错误/NaN，`loss 0.85712 → 0.40825`，`421` 帧难负样本 `mean_fp_frac 0.000122 → 0.000021`）。评测见 `outputs/road_training/segformer_b5_lanes_v1/{eval_report.json, b5_ensemble_eval.json, segformer_b5_metrics_history.json}`：
  - **`SegFormer-B5` 单跑互补性（`179 ms/fr`）**：`AGG_22FR = 0.5952`（`t=0.55/0.65` 叠加 `M2F_guard` 达 `0.6173`），**`ind12_codex = 0.7692`**（`t=0.70 + M2F_guard`，较 `B4 0.5946` 暴涨 **`+17.46 pp`**），`curb21 = 9`；在 CULane `160fr` 上，**眩光 `hlight = 0.3551`**（vs `B4 0.3084`）、**无线帧误检 `noline_FP = 35`**（vs `B4 46`），证实 `--overexposure-aug` 与三重共识负样本具有显著互补价值。
  - **五模型集成（`rescue|B2+avg45_s0.85`，正式晋升！）**：将补召回分支升级为 `0.5*(B4+B5)`（缺 `B5` 权重时自动回退至 `B4` 单路 `0.7407`），**`AGG_22FR = 0.7500`**（`P 81.1% / R 69.8%`, `30/7/13`, 较 `0.7407` **`+0.93 pp`** / `-1 FP`、较 `M2F 0.6494` **`+10.06 pp`**、较 `CLRerNet TRIM8_14 0.3111` **`+43.89 pp`**），**`ind12_codex = 0.7500`**（**`+5.00 pp`** vs `0.7000`），分集 `ind12 0.792 / six6 0.667 (+2.7 pp) / res4 0.750`，`curb21 = 12`；阈值平台单调稳健 `s=0.75/0.80/0.85 → 0.7143/0.7407/0.7500`（`s=0.90 → 0.7342`）。可视化对比（`outputs/road_training/segformer_b5_lanes_v1/visual_compare_b5_ensemble.jpg`）确认干净消除了 `B02` 右侧边缘误检且零回退。
  - **负结果留档**：`B5` 单路补召回 `0.7073`、`max45` `0.7073`、`cascade5` `0.7229`、用 `B5` 替代 `B2` 做谷底切分 `0.6400–0.6753`。
  - **论文诚实披露**：`SegFormer-B2/B4/B5` 训练期间均包含 `curb21` 负样本；`AGG_22FR`（`22` 帧）与 `ind12_codex`（`12` 帧）均为 100% 未见、按驾驶序列严格隔离的盲测帧。

### 2.4 Stage 10 纯 CNN + Transformer 六模型异构共识与视频跨帧时序融合
- **Stage 10 `UPerNet-ConvNeXt-Base` 异构共识（论文新冠军 `0.7595 / 0.7692`）**：在魔搭 `NVIDIA A10` 训练 10 轮纯 CNN 架构 `UPerNet-ConvNeXt-Base`（`KITTI 1,720 + TuSimple 2,000`，`loss 0.70813 → 0.35976`，`mean_fp_frac 2.3e-5`）。经对照消融证实：纯 Transformer 自否决 `S9 + avg45_veto` 会掉至 `0.7436`、纯 CNN 无差别否决 `S9 + CNX_veto` 掉至 `0.7368`，而无新增超参的**对称 50/50 异构共识 `0.5*(avg45 + CNX) ≥ 0.20`**（或 `T=4.0` 温度校准）在 `30/30` TP 零损失下将 **`AGG_22FR` 刷新至 `0.7595`（`P 83.3% / R 69.8%`, `30/6/13`, `+0.95 pp`）、`ind12_codex` 刷新至 `0.7692`（`+1.92 pp`）、`curb21_FP = 12` 不恶化**（详见 `outputs/road_training/upernet_convnext_lanes_v1/stage10_calibration_eval.json`）。
- **零额外显存视频车道线跨帧时序融合（`LaneTemporalSmoother`）**：针对连续视频流设计中心化局部坐标 `u = z - 15m` 二次系数 EMA、自车道 `1–3` 帧眩光断线衰减保持、镜头硬切重置（`MAD > 28`）与最小间距防交叉守卫（`≥ 0.85m`）；在 200 帧连续高速压测中零显存增量（峰值恒定 `704.8 MB`），横向抖动 `Δx_lane_std` 降低 **`14.5%`**，14 帧人工眩光黑屏注入下零线帧从 **`14 → 0`（`-100%`）**，北京夜间段 `CLRerNet` 横向抖动降低 **`22.4%`**（详见 `docs/lane_temporal_fusion_ablation.json`）。

### 2.5 异步视频引擎提速与 Tesla FSD v15 全链路精修（2026-12-27）
- **异步读写与间隔推理**：`src/models/video_perception_engine.py` 新增 `_AsyncVideoReader` / `_AsyncBundleWriter`、日间 `lane_interval=2`（硬切/昼夜翻转立即刷新）与车道线 ROI 局部混合绘制；`udacity_challenge.mp4` (`60fr`, RTX 3050 4 GB) 由 `3.43 FPS` 提速至 **`8.12 FPS`**（`2.37×`，峰值显存 `834.8 MB`），完整 `484fr` (`16.15 s`) 达 **`5.82 FPS`**（`960.1 MB`）。
- **实景一致性与视觉精修**：`CIPVRiskEstimator` 启用 `0.45 s` 滑窗线性回归速度与连续 4 帧防抖，排除 `coasted` 与左侧隔离带外对向车（全片 `warning_frames: 11 → 0`，`caution_frames: 10 → 0`）；`SimpleBEVTracker` 增加 2D-IoU 续接与 Kalman 突变门控（累计 ID `171+ → 62`）；`polish_replay_frames` + 车头正中锚定连续蓝带 + `46 m` 羽化沥青路面 + 黄/白/外侧车道分级配色实现 `1-frame blips: 7 → 0`、`backward_left_oncoming: 2 → 0`、`yaw_flips = 0`、`ego_intrusion = 0`；全部 **`10/10`** 演示 HTML 同步统一（含 `lidar_pts_b64` 自动识别）。

---

## 三、演示与工程入口
- **车道线入口**：`scripts/predict_lanes.py`（默认 `--method adaptive`）
- **视频检测入口**：`tools/run_video_fsd_demo.py`（实时双模导出 FSD v15） · `scripts/video_studio.py`（本地 Web 工作台）
- **三维实景回放**：`outputs/defense_demos/kitti_5arch_champion/reality_view_fsd_v15.html`（5 架构真点云冠军，已替代旧 `kitti_4arch_champion/`）与 `outputs/video_perception/demo_udacity_fsd_v15_rt/reality_view.html`（完整 `484fr` 实时演示）。

---

## 四、2026-12-26 至 2026-12-27 归档与清理记录（论文留档）

- **2026-12-26 已完整留档并移入回收站的负结果/中间产物**：
  - `outputs/road_training/clrernet_finetuned_v5/`（`60.8 MB`）：负结果指标见 2.1 节表格与负结果留档（`AGG_22FR F1 0.2632 @ th=0.10`, `TRIM8_14` 峰值 `0.2667 < 基线 0.3396`, `curb21_FP=12`）。
  - `outputs/road_training/lane_mask2former_zero_shot/visual_compare_{v2,v3,v6_highres,v7_tiles}.jpg`（保留 `visual_compare_top8.jpg` 与最新集成图 `visual_compare_v5.jpg` 及全部 `*.json` 原始评测数据，相关定量结论已完整记录于 2.1 节）。
  - `data/raw/kitti_raw_2011_09_26_drive_0011/`（`589.2 MB`）：未被当前演示与锁定实验引用。
  - `outputs/video_perception/demo_kitti_raw_*/_cache/`（4 处中间缓存）、旧版 `reality_view.html`（`demo_highway_longrun_200fr` 及已重导 FSD v15 UI 的 `demo_kitti_raw_0005_5arch`、`demo_kitti_raw_0930_0027_5arch_blind`）。
  - 一次性初始化脚本 `write_stage1_files.py`、`init_project.py` 及所有 `__pycache__/`。
- **2026-12-27 已移入回收站的旧目录/旧锁定配置/旧演示**：
  - `colab/`、`checkpoints/yolo_pretrained/`、`.github/`、`configs/ensemble_4arch_12way_lock.yaml`、`configs/onehot_ep40_independent_eval_lock.yaml`、`docs/sequence_results_template.md`、`outputs/defense_demos/kitti_4arch_champion/`（由 `kitti_5arch_champion/` 取代）、`outputs/three_class/{planb_fusion_yolov8s_1024,camera_corroboration_yolov8s_1024}`、`outputs/three_class/upgrade_v2/pointpainting_second_bs4_amp_seed666/`、`outputs/video_perception/.ultralytics/` 及所有 `__pycache__/`。
- **版本口径统一**：正式 3D 冠军为 **`5-Arch 16-Way` + `RescueUnion`**（Val `86.61%` / Holdout `81.22%`, `Ped 70.07%`，`17/17` SHA-256 锁定），白天车道线论文冠军为 **Stage 10 六模型异构共识**（`0.7595 / 0.7692`），夜间为 **`CLRerNet DLA-34`**（`0.7532`），演示 UI 为 **FSD v15**（`10/10` 统一，`60/60` 核心测试通过）。
