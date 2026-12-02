# 已训练汽车检测模型的使用

## 环境和输入

在项目根目录执行 `source scripts/activate_song.sh`。GPU推理依赖已编译的OpenPCDet CUDA算子及NVIDIA驱动，当前模型没有CPU推理实现。迁移电脑后先按Windows指南安装环境、运行配置生成工具，不要直接沿用含旧机器绝对路径的生成YAML。

输入单帧或目录均可，只读取 `.bin` 和 `.npy`：

- `.bin`：小端float32，N×4连续排列，无文件头。
- `.npy`：非空N×4浮点数组，不允许pickle对象。
- 每行为 `[x,y,z,intensity]`；单位米，LiDAR坐标x前、y左、z上。
- 要求有限数值，拒绝NaN/Inf、空帧及不正确维度。同一目录不能同时存在同名主体的bin/npy。
- 模型范围约为x=[0,69.12]、y=[-39.68,39.68]、z=[-3,1]米；范围外点不参与检测。
- 输入格式通过不代表传感器适配完成。其他雷达的强度分布、安装位置、点密度变化均可能影响效果；应使用标注数据另行评估。
- 原KITTI训练/评估还执行相机视野裁剪（FOV_POINTS_ONLY=true）。传入 `--kitti-training-dir data/processed/kitti_format/training` 时，入口使用同名标定与相机图像尺寸执行一致的裁剪；未传入时不执行，输出可能与KITTI评估预测不同。需要复现AP指标请使用独立评估入口。

## 检测新点云

```bash
python scripts/predict_pointcloud.py --input /path/to/frame.bin --dry-run
python scripts/predict_pointcloud.py --input /path/to/frame.bin --score-thresh 0.5
python scripts/predict_pointcloud.py --input /path/to/pointclouds --limit 10 --output outputs/new_cloud_run
```

默认使用第80轮权重，可通过 `--checkpoint` 和 `--model-config` 显式指定兼容权重及配置。默认输出到带时间戳的新目录；指定输出目录已存在时拒绝覆盖。置信度阈值默认0.5，用于减少显示候选，未声称是最优阈值或校准后的正确概率。

每帧JSON包含 `frame_id`、来源路径、输入点数、`forward_seconds` 和 `objects`。每个对象含 `class`、`score`、`box_lidar`。

`box_lidar`顺序为 `[x,y,z,dx,dy,dz,heading]`，中心为几何中心，尺寸沿局部x/y/z轴，朝向为绕LiDAR +z的弧度角。不要将其直接当作KITTI相机坐标系的底面中心框。

`manifest.json`记录权重SHA256、输入来源、框格式、检测范围及运行状态；`effective_config.yaml`保存合并后的推理配置。中途失败时manifest状态为failed，已产生的帧保留；只将complete目录视为完整结果。计时仅包括同步后的模型forward（含NMS），不包含读盘、预处理和传输，也未剔除预热帧，不能当作受控吞吐量基准。

代理会话无法直接访问GPU；新增入口已由用户在普通桌面终端完成8帧GPU验收，生成结果已核查，详见文末。

## 独立评估与审计

```bash
python scripts/eval_pointpillars.py --workers 0 --dry-run
python scripts/eval_pointpillars.py --workers 0 --execute
python tools/audit_vehicle_project.py
```

评估默认新建 `eval/epoch_80/val/eval_时间戳/`，保护原来的 `eval/epoch_80/val/val/`。可通过 `--eval-tag` 指定目录名，已存在的目录拒绝覆盖。正式AP评估继续用0.1最低分阈值，不把展示用0.5直接代替它。

审计会检查训练/验证pickle与ImageSets一致性、帧级隔离、增强数据库来源、1497帧预测覆盖、预测格式、严格IoU=0.7 AP记录和权重摘要。它只读取本项目可信的pickle元数据，不应对未知来源pickle运行。审计不重新计算AP、不运行模型，也不能证明场景隔离或没有过拟合。

## 新推理入口验收

普通桌面终端执行：

```bash
bash /home/sti/桌面/Song/scripts/validate_inference.sh
```

脚本激活song环境，选取8个均匀分布的验证帧，使用相同标定和图像尺寸裁剪相机视野，先校验输入、再逐帧GPU推理，最后与原第80轮 `result.pkl` 的LiDAR框比较。阈值为0.5；允许框尺寸/位置0.02米、朝向0.02弧度和分数0.002的差异，支持输出重排及朝向2π等价。超出容差或框数不同会返回失败，不会改动旧结果。

输出位于 `outputs/inference_acceptance/时间戳/`，`verification.json`包含每帧比较结果、forward耗时及PyTorch峰值已分配显存（不含驱动和其他进程占用）。首帧未排除冷启动。这个8帧检查只用于新入口的回归验收，不是完整验证集精度或独立性能基准。

已完成：10项CPU自动测试，8个真实验证帧的裁剪点数组与原KITTI实现逐元素一致，记录见 `outputs/inference_acceptance/cpu_preprocessing.json`。GPU验收已由普通终端执行通过，详见下节。

## 2026-11-16 GPU验收通过

用户在本机普通终端执行 `scripts/validate_inference.sh`，已完成8帧GPU推理。生成文件已核对：8帧全部通过，17个框与原第80轮评估结果在设定容差内匹配（框位置/尺寸0.02米、朝向0.02弧度、分数0.002）。阈值为0.5。

首帧forward约335.5毫秒，后7帧平均约37.9毫秒；计时不包含读盘、预处理、数据传输，样本量很小，不能视为端到端FPS基准。PyTorch峰值已分配显存约272.8MiB，不代表整卡总占用。

验收报告：`outputs/inference_acceptance/20261116-111932/verification.json`。此验收确认新入口在所选8帧上与已有结果一致，不产生新的AP或独立泛化结论。终端中的Git版本查询错误和FutureWarning未阻止本次推理。
