# 统一演示入口验收

在完整Song项目的普通桌面终端执行，不启动训练，两套模型依次运行：

```bash
cd /home/sti/桌面/Song
python scripts/validate_demo.py
```

默认验证帧000003，分数阈值0.5。GPU有计算进程时拒绝启动；每次写入新的 outputs/demo_acceptance/时间戳目录。可以用 --sample 指定另一验证帧。先运行 `python scripts/validate_demo.py --dry-run` 只检查输入与命令，不占用GPU。

流程：统一demo入口运行PointPillars并执行FOV裁剪；统一demo入口运行YOLOv8n；PointPillars三维框/分数与已有评估结果对照；检查两种JSON输出的帧ID、类别、阈值、数值与框尺寸；生成新推理对比图和index.html。YOLO额外保存原像素坐标JSON、逐帧清单、权重SHA256与状态，支持空检测帧。

status.json 的 complete 只表示上述流程全部完成，failed 保留错误。PointPillars额外通过原参考一致性检查；YOLO本流程仅检查推理集成与输出格式，不与原评价框逐元素对照。单帧框数不是准确率，流程耗时不是规范FPS，也没有重算AP。

2026-11-19：用户已在普通桌面终端完成真实GPU端到端验收。报告目录为 `outputs/demo_acceptance/1795055774730790333/`，status.json 为 complete，output_validation.json 为 passed。000003帧在0.5阈值下，PointPillars输出1框并与既有评估结果匹配，YOLO输出2框；输出检查及对比页面生成通过。单帧框数不表示准确率，YOLO未逐元素核对原评估预测。

此次YOLO普通推理使用自动矩形输入224×640；规范测速采用固定640×640。因此本次终端Speed和规范测速报告不是同一输入、预热或计时边界，不能互相替代。
