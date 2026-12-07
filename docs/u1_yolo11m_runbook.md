# U1 + YOLO11m 融合执行清单

截至 2026 年 12 月 7 日，本机有 YOLO11m 权重与相机预测，缺少 U1 第 80 轮点云权重。这组融合尚无验证结果。以下记录已完成的准备和复现实验的执行步骤。

## 前置条件

| 项 | 状态 | 说明 |
| --- | --- | --- |
| U1 第 80 轮权重 | **待从 GitHub 同步** | Windows 训练的 `checkpoint_epoch_80.pth`，约 55 MB |
| uint8 painting 缓存（7,481 帧） | 本机已生成 | `outputs/three_class/upgrade_v2/u1_uint8_labels/`，约 859 MB |
| COCO 预训练 `yolov8s-seg.pt` | 已下载 | `outputs/three_class/upgrade_v2/weights/yolov8s-seg.pt`，23.9 MB，sha256 `0bac0770b55e5eb5b76a61bc535673288dcec36c2bc0cd25ee0d584c632f3413` |
| YOLO11m@1024 val/train 预测 | 已有 | Codex 已生成，验证集 1,218 帧和训练集候选 |
| KITTI 三分类数据划分 | 已有 | `data/processed/kitti_three_class_seed666`，7,481 帧完整 |
| 参考结果 | 已有 | `outputs/three_class/upgrade_v2/u1_pointpainting_pp012_bs2_amp_seed666/status.json`：Car 79.2294 / Ped 49.5625 / Cyc 74.5698 / mAP 67.7872 |

准备阶段的帧序核对覆盖 `ImageSets/val.txt`、方案 B 的 `val_joint_0.01.pkl` 及 YOLO11m 的 `val.json`，三者的 1,218 个帧 ID 顺序一致。重建缓存使用 Ultralytics 8.3.0，按 60 帧抽查约 715 万个点，背景、汽车、骑行者和行人的标签占比分别为 98.26%、1.33%、0.28% 和 0.13%，标签编号均在 0–3。现有核对基于元数据与样本分布，逐点一致性尚未验证。[缓存构建记录](../outputs/three_class/upgrade_v2/u1_uint8_prep_manifest.json)

## 第 1 步：确认缓存生成完成

```bash
cd '/home/sti/桌面/Song'
cat outputs/three_class/upgrade_v2/u1_uint8_prep_manifest.json
```

通过的判据：

- `velodyne_u8_files` = 7481
- `gt_database_u8_files` = 22128
- `total_disk_mb` ≈ 859
- `gt_boundary_nn_fallbacks` = 0

不通过的判据（必须重新生成，不能跳过）：

- `gt_boundary_nn_fallbacks` > 0 说明有 GT 采样点对不上，会影响训练数据一致性
- 文件数少于预期说明有帧处理失败

## 第 2 步：放置 U1 权重

Windows 端单独提交 U1 第 80 轮的权重文件。若项目的 `.gitignore` 忽略 `outputs/`，对该权重文件使用 `git add -f`。从 GitHub 同步后，将实际权重放到 Song 内的以下路径。

```text
outputs/three_class/upgrade_v2/u1_pointpainting_pp012_bs2_amp_seed666/ckpt/checkpoint_epoch_80.pth
```

先核对实际文件大小和 SHA-256。有 Windows 原文件的哈希时，两端逐项核对。自动接续脚本监视的是上述 Linux 本地路径，GitHub 提交需要先同步到本机。

## 第 3 步：复现 U1 纯 3D 验证集结果

这一步是为了确认权重完整、缓存正确。**不复现就不能往下做**，否则融合结果无从解释。

复现方法与第 4 步是同一个入口。`tools/evaluate_u1_val_fusion.py` 的 `export` 阶段会在 `s1_car_cyc.json` 里写出 `u1_pure_val`，这才是真正的验证集 AP 评估。先只跑 export：

```bash
cd '/home/sti/桌面/Song'
set -o pipefail
/home/sti/miniconda3/envs/song/bin/python -B tools/evaluate_u1_val_fusion.py \
  --stage export \
  --out-dir outputs/three_class/upgrade_v2/u1_val_fusion_yolo11m_1024 \
  2>&1 | tee outputs/three_class/upgrade_v2/logs/u1_reproduce.log
```

**注意不要用 `tools/evaluate_pointpainting_comparison.py`**。该脚本读已有 JSON 生成对照表，只在 `--measure-latency` 时加载权重测速，不做 AP 评估。

预期输出（`outputs/three_class/upgrade_v2/u1_val_fusion_yolov8s_1024/s1_car_cyc.json` 的 `u1_pure_val`，Windows 端计算结果）：

| 指标 | 预期值 |
| --- | ---: |
| Car 3D Moderate | 79.2091 |
| Ped 3D Moderate | 49.5633 |
| Cyc 3D Moderate | 74.5698 |
| mAP 3D Moderate | 67.7807 |

`status.json` 记录的是 79.2294 / 49.5625 / 74.5698 / 67.7872，与上表差 0.02 pp 以内，属评估器舍入差异，两者都可作为基准。

容差：±0.10 pp 以内算复现成功（本机缓存与 Windows 缓存若存在浮点微扰，会在这个量级体现）。超出说明权重文件损坏或缓存生成有实质偏差。

## 第 4 步：跑 U1 + YOLO11m 融合

第 3 步的 `--stage export` 只跑完导出。若第 3 步结果已通过复现判据，第 4 步接着跑后两个阶段。`--out-dir` 必须与第 3 步一致，否则会重跑导出：

```bash
cd '/home/sti/桌面/Song'
set -o pipefail
OUT=outputs/three_class/upgrade_v2/u1_val_fusion_yolo11m_1024
/home/sti/miniconda3/envs/song/bin/python -B tools/evaluate_u1_val_fusion.py \
  --stage train-refiner --out-dir "$OUT" \
  2>&1 | tee -a outputs/three_class/upgrade_v2/logs/u1_fusion_yolo11m.log
/home/sti/miniconda3/envs/song/bin/python -B tools/evaluate_u1_val_fusion.py \
  --stage eval-val --out-dir "$OUT" \
  2>&1 | tee -a outputs/three_class/upgrade_v2/logs/u1_fusion_yolo11m.log
```

三个阶段也可以一次跑完（`--stage all`，默认值）。

### 三阶段依赖

| 阶段 | 读取 | 写出 |
| --- | --- | --- |
| `export` | U1 权重、uint8 缓存、`--planb-val`、`--train-cam` | `val_joint_0.01.pkl`、`val_per_class_ped_0.20.pkl`、`train_proposals.pkl`、`s1_car_cyc.json` |
| `train-refiner` | `train_proposals.pkl`、`--train-cam`、`--yolo-weights` | `refiner.pt`、`robust_box_fit.json`、`s2_train_stats.json` |
| `eval-val` | 上述 pkl + `refiner.pt` + `--val-cam` | `u1_val_fusion_summary.json` |

阶段间有文件存在性检查：若中间产物已存在则跳过对应计算。**这意味着若某阶段失败后重跑，需先删除对应产物**，否则会读到旧文件。

### 执行耗时预期

本机 GTX 1060 比 Windows RTX 3050 慢。`export` 要对 1,218 帧验证集 + 880 帧训练集做双 NMS 推理，是三个阶段的瓶颈。原 Windows 记录未单独给出耗时，首次运行请留意日志节奏，若长时间无输出先确认是否在正常推理。

### 默认路径已于 2026-12-07 修正

脚本原有默认路径指向 Windows 端目录结构，本机全部缺失。已改为本机实际位置：

| 参数 | 修正后的默认值 |
| --- | --- |
| `--val-cam` | `outputs/three_class/final_selection/yolo11m/val.json` |
| `--train-cam` | `outputs/three_class/final_selection/planb_fusion/camera_train/train.json` |
| `--yolo-weights` | `outputs/three_class/yolo/yolo11m_3class_1024_seed666/weights/best.pt` |
| `--planb-val` | `outputs/three_class/final_selection/planb_fusion/val_joint_0.01.pkl` |

**注意**：脚本第 251 行用 `--yolo-weights` 和固定 `imgsz=1024` **重新跑 YOLO 推理**生成相机证据，不读预先算好的 val.json 分数（val.json 只用于对比和帧清单）。所以 `--yolo-weights` 必须指向 YOLO11m，否则融合会退化成 YOLOv8s 的结果。

运行前先确认四条路径都存在：

```bash
cd '/home/sti/桌面/Song'
for p in outputs/three_class/final_selection/yolo11m/val.json \
         outputs/three_class/final_selection/planb_fusion/camera_train/train.json \
         outputs/three_class/yolo/yolo11m_3class_1024_seed666/weights/best.pt \
         outputs/three_class/final_selection/planb_fusion/val_joint_0.01.pkl; do
  [ -f "$p" ] && echo "OK  $p" || echo "MISSING $p"
done
```

输出目录默认 `outputs/three_class/upgrade_v2/u1_val_fusion_yolov8s_1024`。**这个目录名带 yolov8s 后缀，容易误认**。跑 YOLO11m 时应显式指定新目录：

```bash
--out-dir outputs/three_class/upgrade_v2/u1_val_fusion_yolo11m_1024
```

## 第 5 步：填入终选表

完整验证集评估结束后，用实测数据更新终选表的第四行。[终选表](final_model_selection.md)

| 字段 | 填入 |
| --- | --- |
| 汽车 AP | 融合输出 |
| 行人 AP | 融合输出 |
| 骑行者 AP | 融合输出 |
| 三类 mAP | 三者均值 |
| 行人 TP/FP/FN | 验证集工作点的实测计数，FP ≤ 244 |
| 行人召回 | TP / (TP + FN) |

## 第 6 步：判断最终模型

取得完整验证集结果后，按以下顺序比较各组合。

1. **三类 mAP 最高**者优先
2. mAP 相差 < 0.30 pp 时，看**汽车和骑行者是否都没超过 0.50 pp 回落**（相对当前 U1 调权版 81.36 / 70.07 / 81.61）
3. 仍相同时，选**行人召回更高、误检更少**的

选定后冻结权重、评分、几何和阈值，**只执行一次留出集评估**。

## 第 7 步：留出集（仅一次）

在前六步完成、最终模型确定后才执行。执行前确认：

- 权重、融合参数、显示阈值全部锁定并记录 sha256
- 缓存与本机生成的一致
- 只跑一次，不因结果不好而重跑或调参

---

## 已知风险

| 风险 | 应对 |
| --- | --- |
| 本机生成的 uint8 缓存与 Windows 端不一致（不同 GPU/库版本导致推理微小差异） | 用第 3 步复现判据。若 mAP 偏离 > 0.05 pp，说明缓存差异影响结果，需要在论文中说明或改用 Windows 缓存 |
| U1 权重 55 MB 走 GitHub 有体积代价 | 仓库已有 3 个 55 MB 权重，再加一个可接受。但要确认 Windows 端确实 `git add` 成功 |
| 输出目录默认名带 `yolov8s` 后缀 | 跑 YOLO11m 时显式指定 `--out-dir .../u1_val_fusion_yolo11m_1024`，避免覆盖或误认 |

## 已修正的代码

2026-12-07 修改 `tools/evaluate_u1_val_fusion.py` 第 25–28 行的四个默认路径，从 Windows 端目录结构改成本机实际位置。修改前四条默认路径在本机全部不存在，直接运行会 `FileNotFoundError`。
