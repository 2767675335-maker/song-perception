# 三类别离线点云查看器

> 2026-12-09：浏览器展示和旧动画已暂停，以下为历史操作记录。当前项目以模型终选与权重核验为主。

查看器可旋转、平移、缩放，切换帧、三类真实框和预测框、调显示分数，以及导出 PNG。读取 KITTI 三类验证集和已有预测，导出过程使用 CPU。

```bash
source scripts/activate_song.sh
python tools/export_pointcloud_viewer.py --output outputs/pointcloud_viewer/three_class
```

默认选取均匀的验证帧，使用 `src/utils/detection_defaults.py` 中的三类预测路径。输出目录已经存在时需指定新目录。点采样和显示舍入仅用于页面绘制。

日常综合演示通过 `bash scripts/open_road_report.sh --demo` 打开，早期单类 `epoch80` 查看页已移入项目回收目录。[综合演示说明](demo_walkthrough.md)
