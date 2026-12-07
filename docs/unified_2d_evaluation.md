# KITTI 二维评价

`tools/evaluate_2d.py` 保留汽车二维 IoU 0.70、AP_R40 的 CPU 评价能力，采用 KITTI 难度与忽略区规则。默认输入改为当前三类 PointPillars 的验证结果，评价范围为其中的 Car 类。

```bash
python tools/evaluate_2d.py
```

YOLO 的三类逐帧 JSON 可通过 `--format yolo-json --predictions 实际目录/predictions` 传入。模型对照需要同一帧列表和保存分数下限。该工具的 Car 分支结果用于汽车二维对照。

行人相机召回和终选工具为 `tools/compare_pedestrian_camera_models.py`，三类 3D AP 则由 OpenPCDet 及融合评估工具报告。[当前相机终选](final_model_selection.md)

早期单类两模型的统一二维指标已整理到论文历史证据。[历史对照](../writing/thesis/legacy_car_evidence/outputs/yolo_pipeline/20261118-182601-197559/comparison.md)
