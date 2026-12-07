# Windows 与 WSL2 三类训练

Windows 上的三维训练使用 WSL2 Ubuntu 22.04 和 NVIDIA CUDA 驱动。安装依赖可参考 `scripts/setup_wsl.sh`，环境为 `song`。二维环境由 `scripts/setup_yolo.sh` 准备。

迁移时需要准备 KITTI 的实际数据文件，核对项目内图像和点云软链接，以及数据配置中的绝对路径。先在 WSL2 中确认 `nvidia-smi` 和 `torch.cuda.is_available()`，再核对当前三类数据和命令。

```bash
source scripts/activate_song.sh
python scripts/train_three_class.py pointpillars
python tools/setup_openpcdet.py
python scripts/train_pointpillars.py --dry-run
python scripts/eval_pointpillars.py --dry-run
```

通用重训默认运行名为 `three_class_retrain`，评估该新训练时传入 `--train-tag three_class_retrain`。指定断点时使用 `--resume 实际权重路径`。独立说明包含 PointPillars batch 2 的受控重训配置。[三类重训方案](windows_three_class_retraining.md)

当前工作在 Linux Song 内进行，早期单类 Car 路径和交付包已退役。[文件清单](项目文件清单.md)
