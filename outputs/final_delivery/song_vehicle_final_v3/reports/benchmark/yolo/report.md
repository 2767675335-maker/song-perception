# 单帧串行测速

| 阶段 | 均值ms | 中位数ms | P95 ms |
| --- | --- | --- | --- |
| prepare_seconds | 12.322 | 12.228 | 13.376 |
| compute_seconds | 5.918 | 5.642 | 6.886 |
| finish_seconds | 1.117 | 1.095 | 1.593 |
| pipeline_seconds | 19.357 | 19.104 | 21.168 |

串行处理FPS：51.66；PyTorch峰值已分配显存：39.4MiB。

Compute boundaries differ across frameworks: PointPillars includes NMS, YOLO compute excludes NMS. Compare pipeline as implemented, not compute-only FPS. Pipeline excludes JSON serialization, output disk writes, visualization, sensor acquisition and model loading. GPU allocated memory is not whole-process/whole-device usage.