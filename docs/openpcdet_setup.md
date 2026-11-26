# OpenPCDet 接入

完整步骤见 [Windows 训练指南](windows_training.md)。本仓库包含基于 OpenPCDet 上游提交 `233f849829b6ac19afb8af8837a0246890908755` 的本地适配源码和原许可证。

在安装好训练环境、激活 song 后运行：

```bash
bash scripts/prepare_training.sh
```

该命令生成目标机配置和数据链接，重建 KITTI infos 和采样数据库，并生成小样本配置。
如仅更新本地模型/数据配置，可运行 `python tools/setup_openpcdet.py`。
数据根目录配置位于 `configs/dataset/kitti_pointpillars.yaml`，默认相对项目根目录。
正式训练配置生成会读取该目录；迁移完成后不要复用原电脑生成的绝对路径配置。
