# 本机三类别训练

本机使用 GTX 1060 6GB，环境为 Python 3.10、PyTorch 2.5.1+cu124、spconv-cu120 2.3.6。三类为 Car、Pedestrian、Cyclist。数据按行驶序列划分为 5,277 帧训练、1,218 帧验证、986 帧留出。

先核对数据和命令。

```bash
source scripts/activate_song.sh
python scripts/train_three_class.py pointpillars
python tools/setup_openpcdet.py
python scripts/train_pointpillars.py --dry-run
python scripts/eval_pointpillars.py --dry-run
```

通用重训入口读取 `configs/train/pointpillars_train.yaml`，默认运行名 `three_class_retrain`。显式执行完整新训练及其验证时，使用对应的运行名。

```bash
python scripts/train_pointpillars.py --workers 0 --execute
python scripts/eval_pointpillars.py --train-tag three_class_retrain --workers 0 --execute
```

已有训练目录会要求显式传入 `--resume 权重路径`。小样本 GPU 试跑使用 `--smoke --execute`，其模型配置和索引与完整训练分开。方案 B 和 batch 2 的既有训练仍由各自配置与实验记录复现。[三类训练报告](three_class_linux.md) · [行人召回实验](scheme_b_pedestrian_recall.md)

早期单类 Car 的训练产物和启动器已移入项目回收目录，其方法、指标和日志保存在论文资料中。[历史证据](../writing/thesis/legacy_car_evidence/README.md)
