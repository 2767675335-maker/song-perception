# 三类别二维检测

当前图像分支识别 Car、Pedestrian、Cyclist，类别 ID 为 0、1、2。YOLO 与三维检测共用 `data/processed/kitti_three_class_seed666/ImageSets/` 的划分，YOLO 标签和图像链接位于该目录下的 `yolo/`。

演示使用 YOLOv8n@768 的 `best.pt`。YOLO11m@1024 已完成验证集对照，结果供三维融合终选使用。[模型终选](final_model_selection.md)

检查训练计划时执行下列命令。

```bash
python scripts/train_three_class.py yolo
```

`scripts/train_yolo.py` 默认读取三类数据集中的 `configs/yolo.yaml`，支持 `--config` 和 `--resume`。默认训练目录已经存在，再次训练需在新配置中指定新运行名，或对有效中断断点显式恢复。

`scripts/eval_yolo.py` 默认使用演示三类权重，逐帧导出原图像素坐标下的三类框。普通 GPU 终端中的执行方式如下。

```bash
source scripts/activate_yolo.sh
python scripts/eval_yolo.py
python scripts/eval_yolo.py --execute
```

默认输入尺寸为 768。评估 YOLO11m 时显式传入它的权重和 `--imgsz 1024`。Ultralytics 标准 mAP 与 KITTI AP_R40 分别记录，三维终选采用固定验证划分、官方忽略规则和验证集误检预算。

融合所用的相机缓存通过 `tools/predict_yolo_three_class_splits.py` 导出，开发阶段指定 `--split val`。模型和参数确定后再执行留出集评估。[融合与相机对照说明](scheme_b_pedestrian_recall.md)

单类训练、旧的一键流程和对应导出已移出活动目录，历史数字保存在论文证据中。[历史证据](../writing/thesis/legacy_car_evidence/README.md)
