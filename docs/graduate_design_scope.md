# 毕业设计任务范围

## 交通参与者检测

YOLOv8n 使用相机图像检测汽车、行人和骑行者的二维框。PointPillars 使用激光雷达点云检测相同三类目标的三维框。KITTI 按行驶序列划分为 5,277 张训练帧、1,218 张验证帧和 986 张留出帧。按类别报告二维 AP、三维 AP_R40 和对应 IoU，并标明参与开发复核的数据范围。[三类别结果](three_class_linux.md)

## 车道线识别

从前视图像提取可见车道线几何，并在综合演示中和交通参与者检测结果同帧显示。车道线验证以可见分隔线为正例，虚拟线、遮挡和未审区域按对应监督规则处理。稀疏参考的覆盖率、已标背景误检和整图精度分别说明。当前阶段采用图像坐标，并优先补齐跨路段验证。[车道线开发与验证](road_markings/next_training_plan.md)

## 当前交付

综合演示汇集二维框、三维投影、激光雷达鸟瞰和车道线候选。车道线独立报告可查看输入图像和几何叠加对照。[综合演示](../outputs/road_training/perception_demo/index.html) · [车道线报告](../outputs/road_training/lane_detection_current/index.html)
