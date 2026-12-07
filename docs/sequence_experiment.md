# KITTI 按采集序列划分

三类检测使用固定种子 666，按原始 raw drive 完整分组。将排序后的 drive 列表打乱一次，依次分配给剩余帧数预算最大的划分。目标比例为 70%／15%／15%，不拆分 drive，划分过程只使用序列和帧数。

| 划分 | 帧数 | drive 数 |
| --- | ---: | ---: |
| train | 5277 | 83 |
| val | 1218 | 31 |
| holdout | 986 | 27 |

三者帧 ID 与 drive 均不共享。项目早期开发曾使用全部 7,481 帧，因此留出集的使用历史仍需在论文中说明。原始随机帧划分的审计和 Object 帧到 raw drive 的对照继续保存在 `outputs/sequence_audit/current_split/`。

三类数据位于 `data/processed/kitti_three_class_seed666/`。序列数据的 `gt_database/`、帧索引、配置模板及可信标注元数据继续用于三类数据重建，`data/processed/kitti_format/training/` 提供共用输入。

`tools/prepare_sequence_experiment.py` 保留确定性分组能力，重建时从当前三类元数据和配置读取，输出需使用新目录。现有划分和增强数据库已经固化。[三类数据与训练](three_class_linux.md)

早期单类序列模型的汽车 Moderate 3D AP_R40 为 80.0131%，指标、训练日志和配置已整理为论文证据，单类权重和专用启动器已移出活动目录。[历史报告](../writing/thesis/legacy_car_evidence/outputs/sequence_results/pointpillars_epoch80/report.md)

## KITTI Tracking 外部测试集核查

Song 三类检测使用 KITTI Object 的 7,481 帧，按原始采集序列分为训练集 5,277 帧、验证集 1,218 帧、留出集 986 帧，分别覆盖 83、31、27 条不同的 raw drive。现有 Object 留出集有 975 个 Moderate 行人标注，分布在 333 帧。

KITTI Tracking 有 21 条公开标注的训练序列，以及 29 条官方测试序列。核查需要训练标签 ZIP、Tracking 开发包中的训练序列帧范围表，以及经过核对的 Tracking 序列到 raw drive 对照。对照 CSV 的表头为 `sequence,drive`，序列号保留四位补零，raw drive 使用含日期的完整名称，例如 `2011_09_26_drive_0005_sync`。可通过同一相机图像或采集时间戳核对对照关系。 [KITTI Tracking 官方页](https://www.cvlibs.net/datasets/kitti/eval_tracking.php)

在 Song 根目录运行以下命令，准备阶段只读取标注和映射文件。

```bash
python tools/audit_kitti_tracking_overlap.py \
  --seqmap 路径/evaluate_tracking.seqmap \
  --crosswalk 路径/tracking_to_raw.csv \
  --labels 路径/data_tracking_label_2.zip \
  --calib 路径/data_tracking_calib.zip > tracking_overlap.json
```

脚本排除与任一 Song 划分共享 raw drive 的 Tracking 序列。来源尚未核实的序列单独报告。报告包含三类逐帧标注数，以及按序列和 track ID 去重后的各类轨迹数。行人规模另外统计图像框高超过 25 px、截断等级为 0、遮挡等级为 0 或 1 的子集。Tracking 提供离散截断等级，Object Moderate 使用连续截断比例 ≤ 0.30，因此这里只能根据 Tracking 标签给出保守的近似统计。采集序列重叠可通过 raw drive 核实，路线重叠需比较 GPS 路径。

官方整包的点云约 35 GB，左相机图像约 15 GB。磁盘规划要同时计入当前 ZIP 和已经解压的文件。取得查重报告后，从 `status` 为 `different_drive` 的记录选取序列号。下面以 `0007` 和 `0019` 作语法示例，实际操作时换成报告中的序列号。对每个 ZIP 先用 `unzip -l` 的最后一行查看选中成员的解压总字节数，再用同一组路径解压。按点云、左相机图像的顺序，每次只保留当前需要处理的整包即可。 [KITTI Tracking 下载页](https://www.cvlibs.net/datasets/kitti/eval_tracking.php)

```bash
unzip -l data_tracking_velodyne.zip 'training/velodyne/0007/*' 'training/velodyne/0019/*'
unzip -n data_tracking_velodyne.zip 'training/velodyne/0007/*' 'training/velodyne/0019/*' -d data/processed/kitti_tracking_external

unzip -l data_tracking_image_2.zip 'training/image_02/0007/*' 'training/image_02/0019/*'
unzip -n data_tracking_image_2.zip 'training/image_02/0007/*' 'training/image_02/0019/*' -d data/processed/kitti_tracking_external
```
