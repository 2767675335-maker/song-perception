# Song 智能驾驶目标检测与车道线识别

Song 使用 YOLOv8n 检测前视图像中的汽车、行人和骑行者，使用 PointPillars 检测激光点云中的三维目标，并提供单图直线车道标记提取工具。

- [最终验收结果](docs/final_acceptance.md)
- [KITTI 同帧检测演示](outputs/road_training/perception_demo/index.html)
- [三类别模型、权重与训练说明](docs/three_class_linux.md)
- [OpenPCDet 环境配置](docs/openpcdet_setup.md)
- [KITTI 训练标注、样例和全量数据下载说明](data/kitti-training/README.md)

克隆后可用浏览器打开本地演示页面。单图车道线工具接受仓库目录中的图片。

```bash
python -m pip install -r requirements.txt
python scripts/predict_lanes.py --input outputs/road_training/perception_demo/000003.png
```

模型训练和评估需要另行准备 KITTI 数据、GPU 环境与相关依赖。准备好项目环境后可运行 `python -m unittest discover -s tests -v`。
