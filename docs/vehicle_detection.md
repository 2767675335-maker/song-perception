# 三类别模型推理

通用入口默认使用三类 PointPillars 第 80 轮和 YOLOv8n@768，识别 Car、Pedestrian、Cyclist。默认路径统一保存在 `src/utils/detection_defaults.py`。

```bash
python scripts/demo.py preview --dry-run
python scripts/demo.py pointpillars --input data/processed/kitti_three_class_seed666/training/velodyne/000003.bin --dry-run
python scripts/demo.py yolo --input data/processed/kitti_three_class_seed666/training/image_2/000003.png --dry-run
```

在普通 GPU 终端移除对应的 `--dry-run` 可执行实际推理，默认生成独立输出目录。点云为非空 float32 N×4 的 `.bin` 或浮点 N×4 的 `.npy`，单位米，坐标为 x 前、y 左、z 上，第四列为强度。KITTI 点云通过相机视野裁剪与已保存评估保持一致。

`scripts/predict_pointcloud.py` 可通过 `--checkpoint` 和 `--model-config` 指定配套权重与配置。输出 JSON 包含三维类别、置信度及 LiDAR 坐标系中的中心、尺寸、朝向。新传感器数据需要核对坐标和强度定义。

独立验证默认读取当前三类模型，并创建新的评估子目录。

```bash
source scripts/activate_song.sh
python scripts/eval_pointpillars.py --dry-run
python scripts/eval_pointpillars.py --workers 0 --execute
```

浏览器综合演示读取已保存的融合预测。[演示与验收](demo_acceptance.md) · [模型终选](final_model_selection.md)
