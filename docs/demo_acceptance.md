# 三类别推理入口验收

`scripts/validate_demo.py` 顺序执行同帧 PointPillars、YOLO 推理，与当前三类保存预测核对三维框，再校验三类输出格式和生成对比图。默认数据来自三类验证划分。

```bash
python scripts/validate_demo.py --dry-run
```

显卡空闲时，在普通 GPU 终端执行 `python scripts/validate_demo.py`。八帧三维一致性验收使用 `bash scripts/validate_inference.sh`。比较同时检查类别、位置、尺寸、朝向和分数，允许的框容差为 0.02 米或弧度，分数容差为 0.002。

本次清理只执行 CPU 回归和命令检查。当前三类入口的 GPU 验收需以上述实际执行结果为准。早期单类验收页面已移入项目回收目录。
