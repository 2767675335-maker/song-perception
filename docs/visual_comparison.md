# 同帧二维与三维检测展示

> 2026-12-09：浏览器展示和旧动画已暂停，以下为历史操作记录。当前项目以模型终选与权重核验为主。

日常查看使用三类别综合演示，打开方式如下。

```bash
bash scripts/open_road_report.sh --demo
```

`tools/visualize_2d_comparison.py` 可在 CPU 上读取保存结果生成真实框、三维投影和 YOLO 二维框的同帧对比，默认使用三类验证划分。YOLO 每帧 JSON 可由 `scripts/eval_yolo.py` 导出，空预测帧仍需提供空列表文件。

```bash
python tools/visualize_2d_comparison.py --yolo-predictions 实际评估目录/predictions --output outputs/three_class/visual_comparison/new
```

`tools/visualize_predictions.py` 提供三类 PointPillars 与真实框的相机投影、鸟瞰对照，默认读取当前三类 `result.pkl`。旧的单类八帧对比已移入项目回收目录。
