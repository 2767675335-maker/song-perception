# 同帧二维/三维检测展示

## 当前预览

`outputs/visual_comparison/pointpillars_preview/index.html` 已生成8个均匀验证帧预览；读取已保存的真实第80轮PointPillars结果，不运行模型，也不占用GPU。

每张图片三栏使用同一原图、同一尺寸缩放：

- 左栏：KITTI原始Car二维标注，绿色。
- 中栏：PointPillars三维框经该帧标定投影的线框，橙色；原完整精度结果保存的二维包围框，青色；显示分数。
- 右栏：YOLO提供的原图像素xyxy框，橙色。未提供JSON时明确显示NOT PROVIDED并调暗背景；实际空预测仍显示正常图像和0框。

图中颜色表示来源，不代表TP/FP/FN；真实框包括各难度忽略目标及检测范围外目标，框数不能用于直接计算精确率或召回率。该工具不计算AP、不做测速，也不声称YOLO缺失是漏检。框对错请使用统一KITTI二维评价器。

默认显示阈值0.3，两种模型相同，但分数并未校准成相同正确概率。不能仅根据同阈值下框的数量判断哪种模型更好。三维投影矩形和二维人工框定义存在差异。

## 生成与接入

默认读取本项目可信PointPillars result.pkl，预测帧须完整对应val.txt；未知来源pickle不能使用。

```bash
python tools/visualize_2d_comparison.py
# YOLO评估导出真实预测后使用下面的命令：
python tools/visualize_2d_comparison.py --yolo-predictions outputs/yolo_eval/实际目录/predictions --yolo-name 'YOLOv8n epoch80' --output outputs/visual_comparison/yolo_vs_pointpillars
```

指定 `--samples 004537 002452` 可查看诊断案例，但必须属于验证集且不得重复。默认均匀选择8帧，不按准确率挑选；`--count`修改数量，`--score-thresh`修改两边相同显示阈值。`--pointpillars`可指定其他实验的完整预测pickle，并用 `--pointpillars-name`标注来源。

YOLO JSON来自eval_yolo.py；每个选中帧都必须提供文件，空预测也须保留objects=[]；帧ID、类别和坐标格式会验证。不存在文件会报错，不静默当作零检出。

输出index.html、逐帧高清JPEG、samples.csv和manifest.json。manifest记录实际输入来源、PointPillars结果SHA256、选择规则、阈值及YOLO是否提供。目录存在时不覆盖。只有status=complete才是完整输出。

当前预览是未接入YOLO的准备成果，不是完成的模型比较结论。待YOLO训练后，直接接入真实预测生成最终图。
