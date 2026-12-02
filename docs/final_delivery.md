# 最终模型与演示交付

项目完成公开 KITTI Car 单类别车辆检测：PointPillars 三维点云检测、YOLOv8n 二维图像检测、统一二维评价、同机测速和真实预测可视化。未包含行人、车道线、箭头或多传感器融合网络。

## 冻结版本与结果

最终采用原始 PointPillars 第80轮与 YOLOv8n 第80轮 last.pt。第80轮是固定最终轮，未证明为最佳轮。center15 是开发对照实验，整体没有改善，因此不替代原始基线。

| 指标（Car，IoU=0.7，AP_R40，%） | Easy | Moderate | Hard |
| --- | ---: | ---: | ---: |
| PointPillars 3D | 96.2541 | 88.5647 | 85.7122 |
| PointPillars BEV | 97.0842 | 94.4885 | 92.2618 |
| PointPillars 投影二维框 | 99.4189 | 95.6789 | 95.2881 |
| YOLOv8n 二维框（统一 KITTI 评价） | 98.9350 | 96.3647 | 93.5009 |

同机 GTX 1060 6GB，FP32、batch1、同100帧各重复3次、排除10次预热：PointPillars pipeline 均值68.294ms / 14.64FPS；YOLOv8n 19.357ms / 51.66FPS。包括读入、预处理、传输、网络和后处理，不含绘图、输出写盘、模型加载或传感器采集。阶段细节见 reports/benchmark/comparison.md，不能直接将两个 compute 阶段作同边界比较。

训练5984帧，验证1497帧，是 KITTI 7481帧的固定随机80/20帧划分。没有确认采集序列独立性，没有独立测试集；结果不能冒充 KITTI 官方测试榜或其他划分论文成绩。YOLO使用COCO预训练，两种模型的初始化、传感器输入与框定义不同。统一二维评价对齐了GT、帧划分和KITTI规则，但不代表其他条件完全等价。

## 离线查看（Windows/Linux）

解压整个 ZIP，双击顶层 index.html。可以打开8帧真实检测对比和交互式点云查看器；无需安装训练依赖，也无需显卡。不要仅拷贝入口HTML，二维页面依赖同目录图片。三维页面已完成数据及交互脚本检查，实际浏览器显示仍需在桌面确认。

## 新数据推理（已有完整项目）

新入口在原始完整项目 scripts/demo.py，自动选择 song / song-yolo 环境；无需重复训练。在普通GPU终端执行：

```bash
cd /home/sti/桌面/Song
python scripts/demo.py preview
python scripts/demo.py pointpillars --input data/processed/kitti_format/training/velodyne/000003.bin
python scripts/demo.py yolo --input data/processed/kitti_format/training/image_2/000003.png
```

支持 --score-thresh 0.5、--output 新目录、--dry-run。PointPillars 输出LiDAR坐标JSON；YOLO输出标框图片与带置信度的归一化YOLO格式标签（class cx cy w h score），类索引0为Car。目录输入会处理目录中的模型支持文件；避免直接选整个验证集进行演示。现有KITTI点云目录会自动应用相机FOV裁剪；外部点云必须确认float32 N×4、米、x前y左z上及强度语义，不保证跨传感器泛化。

YOLO同时输出原图像素框JSON及manifest.json，记录权重SHA256、阈值、处理帧和完成状态。两套模型的单帧端到端验收命令为 `python scripts/validate_demo.py`，流程与验收边界见 [统一演示验收说明](demo_acceptance.md)。

统一入口已于 2026 年 11 月 19 日通过 000003 帧 GPU 端到端验收。PointPillars 与既有结果匹配，YOLO 输出格式检查通过。PointPillars 另通过 8 帧 GPU 一致性验收，两套模型均完成 GPU 测速。v3 的解压目录包含验收证据与页面，同内容的 ZIP 已归档。[验收证据](../outputs/demo_acceptance/1795055774730790333/index.html) · [离线页面](../outputs/final_delivery/song_vehicle_final_v3/index.html) · [ZIP 归档](../.archive/20261202/outputs/final_delivery/song_vehicle_final_v3.zip)

## 包内容与迁移边界

models/ 是两套冻结权重；configs/ 是归档配置与YOLO实际训练参数；splits/ 是训练/验证ID；reports/ 是评价、测速原始记录与实验对照；preview/ 是离线展示；source/ 是本项目编写的脚本、源代码、配置、文档及测试快照。manifest.json 逐文件记录大小和 SHA256，权重已核对与测速报告一致。

包内未包含全部KITTI原始数据、Conda环境或OpenPCDet第三方源码/编译扩展，不是解压即可推理的独立安装包。Windows离线展示可直接使用浏览器；迁移训练/推理应保留完整Song项目，按 docs/windows_training.md 在 WSL2 Ubuntu 22.04重建两个环境，不能直接复制Linux Conda目录作为Windows环境。归档配置及YOLO实际参数保留了本机路径，迁移后须按新项目根目录调整。

仅用Python标准库检查解压文件：

```bash
python verify_delivery.py --verify .
```

从原项目重新导出：`python tools/export_final_delivery.py --output 新目录`。默认目录已存在时拒绝覆盖，避免无意修改冻结交付版本。清单用于传输完整性检查，不是数字签名。完整原始预测及训练日志继续保留在完整Song项目中。
