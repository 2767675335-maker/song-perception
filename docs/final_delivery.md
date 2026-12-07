# 模型与演示交付入口

当前成果包括汽车、行人、骑行者的二维与三维检测、融合展示、目标测距和车道线报告。综合演示和车道线页面从 Song 内的当前输出读取。

```bash
bash scripts/open_road_report.sh --demo
bash scripts/open_road_report.sh
```

通用推理使用 `scripts/demo.py pointpillars` 或 `scripts/demo.py yolo`，权重默认值集中在 `src/utils/detection_defaults.py`。演示和通用推理分别读取已保存融合结果和原始模型输出。[使用说明](vehicle_detection.md)

早期单类 `song_vehicle_final_v3` 包及专用导出器已移入项目回收目录。旧单类的实验方法、指标、配置和图表可在论文历史证据中查阅。[历史记录](../writing/thesis/legacy_car_evidence/README.md)

当前工作继续在 Song 内进行。模型终选后按验证结果更新正式演示和论文，迁移到其他电脑时核对数据链接和环境。[文件清单](项目文件清单.md) · [模型终选](final_model_selection.md)
