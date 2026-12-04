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
  - **U1 与 SECOND 版全程仅使用 `train` 与 `val`（1,218 帧），留出集评估次数为 `0`**，待与 Linux 侧 `Part-A2` 在验证集统一终选后再对唯一胜出方案做单次留出集评估。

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
