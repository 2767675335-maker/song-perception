# 三类别检测测速

在 GPU 空闲的普通终端执行下列命令，两模型使用相同的三类验证帧、batch 1 和 FP32。

```bash
bash scripts/benchmark_models.sh
```

默认取 100 帧，每个模型预热 10 次、重复 3 遍。链路计时包含读入、预处理、网络和输出整理，排除绘图与文件写入。输入帧摘要、环境、显存和计时边界写入独立测速目录。

可单独指定三维权重和配套配置，或二维权重。默认路径来自当前三类模型。

```bash
python tools/benchmark_detection.py --model pointpillars
python tools/benchmark_detection.py --model yolo
```

添加 `--execute` 才执行 GPU 测速。早期单类 PointPillars 14.64 FPS、YOLOv8n 51.66 FPS 的测量条件及原始报告已整理为论文历史证据。[历史测速报告](../writing/thesis/legacy_car_evidence/outputs/benchmark_comparison/20261119-095528-139468175/comparison.md)
