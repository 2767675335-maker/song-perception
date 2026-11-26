# KITTI 三类别训练与权重

训练、验证和留出集分别包含 5,277、1,218 和 986 帧。行驶序列分组协议见[数据划分说明](sequence_experiment.md)，最终验证成绩见[验收结果](final_acceptance.md)。

- [YOLOv8n 第 46 轮最佳权重](../outputs/three_class/yolo/yolov8n_3class_drive_seed666/weights/best.pt)。训练从 COCO 预训练权重开始，80 轮，输入尺寸 768，batch size 为 4。
- [PointPillars 第 80 轮检查点](../external/OpenPCDet/output/custom_models/song_pointpillar_three_class/three_class_seed666/ckpt/checkpoint_epoch_80.pth)。模型从头训练，batch size 为 1，初始学习率为 0.001。
- [固定划分文件](../configs/reference/kitti_three_class/ImageSets)及[运行配置](../configs/reference/kitti_three_class/configs)。

先按数据划分说明准备 KITTI 数据和按序列分组的训练目录，再从仓库根目录运行 `tools/prepare_three_class.py` 准备数据、配置和索引，再用 `scripts/train_three_class.py --help` 查看训练入口。仓库内的运行配置记录原训练使用的参数，换机器时由准备脚本生成本机路径。
