# Windows RTX 3050 4GB（WSL2）三类别与 PointPainting 训练记录

## 1. 训练环境与数据划分

- **硬件平台**：Windows 11 + NVIDIA RTX 3050 Laptop 4GB + WSL2 Ubuntu 22.04。
- **数据划分目录**：`data/processed/kitti_three_class_seed666`（按 KITTI 原始行驶序列严格隔离，**非官方 `3712 / 3769` 划分**）。
  - 训练集 `train`：`5,277` 帧
  - 验证集 `val`：`1,218` 帧
  - 留出集 `holdout`：`986` 帧
- **随机种子**：所有实验统一使用 `seed = 666`；训练与验证均开启 PyTorch AMP（`torch.amp.autocast`）。
- **Holdout 状态**：
  - 正式已封板基准（**方案 B 全融合 + `L=1.0, W=0.5`**）在 Holdout 上为 **Car `83.11%` / Ped `60.90%` / Cyc `73.57%` / 三类 mAP `72.52%`**。
  - 此处的 Windows U1 与 SECOND 记录使用训练集和验证集。后续冻结的 Linux U1 + YOLOv8s 已完成一次留出集评估。[模型终选](final_model_selection.md#留出集结果与正式模型)

### 正式方案 B 的行人工作点

Windows 端按原始评估 JSON 提供了最终方案 B 的行人指标。采用 KITTI Moderate、3D IoU 0.50，长度先验 1.0，宽度先验 0.5。在 1,218 帧验证集锁定分数阈值 1.025，排序记录中的浮点值为 `1.0250000000000006`，并应用于 986 帧留出集。[尺寸先验评估 JSON](https://github.com/2767675335-maker/song-perception/blob/6e44981aaf449e84816816160239c54a3f3a7552/outputs/three_class/recall_study_windows/part2_size_prior_9grid.json) · [排序配置与输入指纹](https://github.com/2767675335-maker/song-perception/blob/6e44981aaf449e84816816160239c54a3f3a7552/outputs/three_class/planb_fusion_yolov8s_1024/depth_ranking.json)

| 划分 | TP | FP | FN | 精确率 | 召回率 | F0.5 | F1 | 3D AP_R40 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Val（1,218 帧） | 816 | 244 | 406 | 76.98% | 66.78% | 0.7470 | 0.7152 | 68.7694% |
| Holdout（986 帧） | 579 | 194 | 396 | 74.90% | 59.38% | 0.7118 | 0.6625 | 60.8959% |

精确率、召回率、F0.5 和 F1 均根据交接计数重算核对。本机无法解析 GitHub 域名，提交 `6e44981aaf449e84816816160239c54a3f3a7552` 中的原始 JSON 待本机逐字段复核。早期只使用长度先验的版本对应行人 AP 59.12% 和 571／204／404。[早期融合记录](https://github.com/2767675335-maker/song-perception/blob/6e44981aaf449e84816816160239c54a3f3a7552/outputs/three_class/planb_fusion_yolov8s_1024/pedestrian_surface_fit.json)

## 2. 实验超参、显存与耗时台账

| 实验代号 | 3D 主干与体素 | 涂色模型与格式 | 汽车映射 | Batch | AMP | `max_lr` (OneCycle) | 训练增强 | 峰值显存 | 80 轮总时长 | 配置文件 |
|---|---|---|---|---:|---:|---:|---|---:|---:|---|
| **方案 B**（基准） | PointPillars `0.12 m` (`Ped:25`, `max_voxels=30000`) | 无（4 维纯点云） | — | 2 | 是 | `1.5e-3` | GT 采样 + 翻转/旋转/缩放 | ~2,600 MB | 16.43 h | `configs/planb_pointpillar_012.yaml` |
| **U1**（受控消融） | PointPillars `0.12 m` (`Ped:25`, `max_voxels=30000`) | COCO `YOLOv8s-seg` (`conf=0.15`) → `uint8` 离散编号即时转 4 维 one-hot（缓存 `859 MB`） | 仅 `car (2)` | 2 | 是 | `1.5e-3` | 方案 B 增强 + `20%` 整帧涂色丢弃 | 1,857 MB | 18.85 h | `configs/u1_pointpainting_pp012.yaml` |
| **SECOND 版**（非受控对照） | SECOND `VoxelBackBone8x` (`0.05×0.05×0.10 m`) | COCO `YOLOv8s-seg` (`conf=0.15`) → 8 维 `float32` 连续置信度（缓存 `4.6 GB`） | `car (2) + bus (5) + truck (7)` | 4 | 是 | `3.0e-3` | 方案 B 增强 + `20%` 丢弃 + `30%` 微扰 `U(0.80,1.05)` | 2,008 MB | 11.43 h | `configs/second_pointpainting_float32.yaml` |

- **U1 行人后融合配置**（`configs/u1_val_fusion_policy.yaml`）：复用 `yolov8s_3class_1024_amp_seed666/weights/best.pt`（`imgsz=1024`），在 `880` 帧训练子集（`6,338` 条候选，正回归样本 `1,266` 条）上重训 **176 维** MLP `refiner.pt`（40 epochs, `seed=666`）与 IRLS `robust_box_fit.json`（`center, blend=1.0`），并在 Val 1,218 帧按 `Val FP ≤ 244` 锁定 `L=1.0, W=0.5`、`cw=0.5, qw=0.70, dsh=-0.60, th=1.200`。

## 3. 复现入口脚本

```bash
# 1) 生成 U1 离散 uint8 涂色缓存（零 KITTI 泄漏）
python tools/prepare_pointpainting_labels.py --mode uint8 --conf 0.15

# 2) 训练 U1（80 轮，支持断点续训，仅评 Val 里程碑）
python tools/train_pointpainting_u1.py --batch-size 2 --epochs 80 --max-lr 0.0015 --drop-prob 0.20 --seed 666

# 3) 生成三方纯 3D 验证集对比表
python tools/evaluate_pointpainting_comparison.py

# 4) 执行 U1（ep80）Val-only 全链路后融合评估（严禁触碰留出集）
python tools/evaluate_u1_val_fusion.py --stage all
```
