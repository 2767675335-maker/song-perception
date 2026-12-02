# 单帧串行测速

| 阶段 | 均值ms | 中位数ms | P95 ms |
| --- | --- | --- | --- |
| prepare_seconds | 34.075 | 32.170 | 50.168 |
| compute_seconds | 34.121 | 33.602 | 37.762 |
| finish_seconds | 0.098 | 0.097 | 0.121 |
| pipeline_seconds | 68.294 | 66.113 | 85.813 |

串行处理FPS：14.64；PyTorch峰值已分配显存：274.1MiB。

Compute boundaries differ across frameworks: PointPillars includes NMS, YOLO compute excludes NMS. Compare pipeline as implemented, not compute-only FPS. Pipeline excludes JSON serialization, output disk writes, visualization, sensor acquisition and model loading. GPU allocated memory is not whole-process/whole-device usage.