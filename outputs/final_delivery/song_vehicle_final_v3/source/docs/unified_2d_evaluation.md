# 统一KITTI二维评价

## 协议与实现

比较对象：YOLO图像二维框、PointPillars三维框投影生成的图像包围矩形。两者使用同一1497帧验证数据、相同GT索引、Car类二维IoU>0.7及AP_R40。难度、Van忽略目标、小预测框忽略规则、DontCare抑制、置信度采样和精确率插值均直接使用本地OpenPCDet原实现。

`src/evaluation/kitti_2d.py`通过AST仅加载二维所需函数和原JIT装饰器，不运行原模块中GPU旋转框导入。调用固定metric=0，不计算3D/BEV/AOS；使用CPU及Numba。无须等待当前GPU训练完成。

默认GT使用原 `kitti_infos_val.pkl`，验证帧ID必须与val.txt完全一致。默认PointPillars预测使用原 `result.pkl`，保留float32坐标及分数；仅对本项目生成的可信pickle使用本工具，不能加载未知来源pickle。

默认统一分数下限为0.1，与现有PointPillars保存预测的下限一致。YOLO导出最低0.001，但此对比也过滤至0.1。AP依赖分数分布与候选截断，原模型低于0.1的预测不可恢复，因此该对比描述指定下限下保存结果，不代表无限候选的最佳AP。NMS及模型最大候选数属于各模型配置，应同时记录。

空预测帧必须存在空文件；缺帧、多帧、重复pickle帧或JSON帧ID不符直接报错，防止只评估检出成功的帧。结果目录不覆盖已有文件。report.json含GT索引、划分及评估源码SHA256，curves.npz保存原41点曲线数组，AP_R40使用其中后40点。

## PointPillars基线核对

在项目根目录执行：

```bash
python tools/evaluate_2d.py --reference-log external/OpenPCDet/output/custom_models/song_pointpillar_car/thesis_pp_car/eval/epoch_80/val/val/log_eval_20261115-045944.txt
```

已有核对报告：`outputs/unified_2d/pointpillars_epoch80_full_precision/report.json`。
首次使用KITTI文本预测和重新解析的文本GT时，成绩与原日志存在约0.002个百分点差异；原文本导出有舍入，GT索引也使用float32。严格核对必须使用原完整精度预测和相同GT索引，不应放宽容差来掩盖输入差异。保留的 `outputs/unified_2d/pointpillars_epoch80/` 是失败核对记录，不能作为通过验收的基线。

也支持 `--format kitti --predictions /path/to/txt_directory`，但因文本精度不同，不能承诺与原pickle评估逐位一致。

## YOLO接入

先按yolo_detection.md训练并运行eval_yolo.py，获得1497帧像素xyxy预测JSON。再执行：

```bash
python tools/evaluate_2d.py --format yolo-json --predictions outputs/yolo_eval/实际运行目录/predictions --name 'YOLOv8n epoch80' --output outputs/unified_2d/yolov8n_epoch80
python tools/compare_2d_reports.py outputs/unified_2d/pointpillars_epoch80_full_precision/report.json outputs/unified_2d/yolov8n_epoch80/report.json --output outputs/unified_2d/comparison.md
```

后续YOLO结果不存在时不要运行第二步；当前没有YOLO成绩，不填充或模拟对照结果。比较工具检查GT、划分、指标、代码和分数下限是否一致。

## 解释边界

相同评价协议不等于所有实验条件公平：YOLO使用COCO预训练，PointPillars目前从头训练；三维框投影形成的矩形与原始二维标注定义也不同。两种传感器提供的信息不同。二维结果不能说明三维距离/朝向预测能力，仍应单独报告PointPillars的3D AP。

目前用随机帧划分，场景独立性未确认；不能视为独立泛化或KITTI官方排行榜成绩。当前工具不包含统一测速或同帧对比图，这些需在有YOLO预测后补齐。
