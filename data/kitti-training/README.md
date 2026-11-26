# Song 使用的 KITTI 训练数据

[数据来源与许可条款](https://www.cvlibs.net/datasets/kitti/eval_object.php?obj_benchmark=3d)

- `annotations.zip` 包含 KITTI Object 全部 7,481 帧的标定文件和三维标注，以及 Song 三类别 YOLO 实际使用的 5,277 帧训练标签和 1,218 帧验证标签。
- `training-sample.zip` 包含训练集中的 8 帧。每帧提供原始左目图像、激光点云、相机标定、KITTI 标注与 YOLO 标签。
- `SHA256SUMS` 用于校验两个归档。固定帧号见[数据划分](../../configs/reference/kitti_three_class/ImageSets)。

全量图像和点云归档合计约 39 GiB，由仓库的 GitHub Actions 从 KITTI 官方下载并分卷发布。Release 出现后，下载所有分卷和该 Release 的 `SHA256SUMS`，在同一目录下运行以下命令。

```bash
sha256sum -c SHA256SUMS
cat data_object_image_2.zip.part-* > data_object_image_2.zip
cat data_object_velodyne.zip.part-* > data_object_velodyne.zip
```

[全量数据 Release](https://github.com/2767675335-maker/song-perception/releases/tag/kitti-training-data)

可从 KITTI 官方页面下载 **left color images**、**Velodyne point clouds**、**camera calibration matrices**、**training labels** 和 **development kit**。对应文件名为 `data_object_image_2.zip`、`data_object_velodyne.zip`、`data_object_calib.zip`、`data_object_label_2.zip` 和 `devkit_object.zip`。下载并解压后，使用仓库中的导入脚本和固定帧号准备同一批数据。 [导入脚本](../../tools/import_kitti_official.py) · [按行驶序列划分](../../docs/sequence_experiment.md) · [三类别训练](../../docs/three_class_linux.md)

KITTI 署名为 Andreas Geiger、Philip Lenz 和 Raquel Urtasun。YOLO 标签从 KITTI Object 标注转换而来。数据按 KITTI 官方的 Creative Commons Attribution-NonCommercial-ShareAlike 3.0 条款提供。 [KITTI 官方项目](https://www.cvlibs.net/datasets/kitti/) · [CC BY-NC-SA 3.0](https://creativecommons.org/licenses/by-nc-sa/3.0/)
