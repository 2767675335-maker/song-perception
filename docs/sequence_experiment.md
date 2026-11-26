# 按原始drive隔离的新实验

现有随机帧基线全部保留。此实验使用本地官方KITTI开发包的train_rand（1-based）和train_mapping建立object ID到原始drive映射，并核对README的000000示例。目标是得到更可信的未见采集序列评价，不承诺分数上升。

## 固定协议

按drive完整分组，固定种子666，将排序后的drive列表打乱一次，依次分配给剩余帧数预算最大的划分，目标70%/15%/15%。drive不可拆分，实际比例近似目标。没有使用标签或模型预测选择划分，也没有重复尝试挑选成绩。标签分布在划分固定后汇总。

| 划分 | 帧数 | drive数 | 原始Car标签数 | 无Car帧数 |
| --- | ---: | ---: | ---: | ---: |
| train | 5277 | 83 | 19394 | 314 |
| val | 1218 | 31 | 5682 | 246 |
| holdout | 986 | 27 | 3666 | 237 |

三者帧ID与drive均不共享。不同drive仍可能在相近地理区域，不能称为地理隔离。本项目此前已使用全部7481帧做过基线开发，因此新holdout是为新训练协议保留的评价子集，不是外部盲测。旧模型可能见过这些帧，不能用旧模型在新holdout上的成绩声称独立测试。

准备目录：`data/processed/kitti_sequence_seed666/`。training软链接到原公开数据，避免复制几十GB；info仅重新分组可信的逐帧标注元数据，没有复用旧增强数据库。`gt_database/`和`kitti_dbinfos_train.pkl`由新train单独重建。`experiment.json`记录算法、drive分配、分布、划分摘要与数据库来源。保留测试集使用holdout命名，避免OpenPCDet将test误认为无标签官方testing目录。

YOLO仅转换新train/val，不创建holdout图像目录或dataset.yaml测试入口。新增单类别Car训练不使用Pedestrian等其他类别作正标签，表内所有类别原标注仅用于完整性统计。

## 检查和训练

普通终端先检查，默认不启动训练：

```bash
cd /home/sti/桌面/Song
python scripts/train_sequence.py pointpillars
python scripts/train_sequence.py yolo
```

显卡空闲时，先训练三维模型：

```bash
python scripts/train_sequence.py pointpillars --execute
```

三维完成后，再独立运行：

```bash
python scripts/train_sequence.py yolo --execute
```

三维使用song环境、从头训练、原基线网络/损失、80轮、batch1、workers0、固定种子；二维使用song-yolo环境、原COCO预训练yolov8n.pt、80轮、batch4。不能续用旧Car模型。输出分别为OpenPCDet的`output/custom_models/song_pointpillar_sequence/drive_seed666/`和`outputs/yolo_sequence/yolov8n_drive_seed666/`。默认拒绝已有输出，不自动恢复旧断点；如意外中断，应先检查新实验日志与断点再显式准备恢复命令。

启动前核对所有新划分摘要、info帧ID、训练数据库摘要及每个增强样本来源；显卡无法访问或已有计算进程时停止。检查不是操作系统级GPU独占锁。数据准备的Path导入修复不改变已有模型参数或推理结果。

## 评价与结果解释

固定最后第80轮作两套模型的比较，不以holdout选模型或阈值。val用于开发检查；冻结实验选择后才准备holdout评价配置和YOLO转换，并以同一KITTI忽略协议计算二维AP，三维另报3D/BEV AP_R40。当前不创建自动holdout评价入口，也不启动新训练或生成新AP。

新协议同时改变了训练数据量和场景分布，所以不能把新旧AP差值当作网络改进收益。若后续测试网络或训练改动，应在新协议内部，以同一划分、初始化规则和评价条件做对照。耗时暂时仅能参考旧80轮约35小时的三维训练，不能保证新训练结束时间。

## 重建数据

仅在新目录准备划分与元数据：`python tools/prepare_sequence_experiment.py --output 新目录`。默认目录已存在时拒绝覆盖。

增强数据库在song环境执行 `python tools/build_sequence_database.py --execute`；仅CPU算子处理，不启动训练。数据库已存在时拒绝覆盖。YOLO转换命令：`python tools/prepare_yolo_dataset.py --source data/processed/kitti_sequence_seed666 --output data/processed/kitti_sequence_seed666/yolo`。完整日志在`outputs/sequence_audit/sequence_database.log`和`sequence_yolo.log`。

## 2026-11-23核对：三维训练与验证已完成

训练日志记录80轮于2026-11-20 23:57结束，验证于23:59完成。1218帧预测覆盖核对通过；严格Car IoU=0.7 AP_R40：3D 88.1747 / 80.0131 / 72.7521，BEV 95.5745 / 90.5356 / 85.0584，二维95.9941 / 91.9217 / 88.3868。详细报告在 outputs/sequence_results/pointpillars_epoch80/。Numba性能警告未阻止完成。新YOLO和986帧保留测试仍待完成。
