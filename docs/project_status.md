# 项目完成情况（更新于 2026-12-26）

> **当前正式版本口径（详见 [HANDOFF_20261223.md](HANDOFF_20261223.md) 与 [defense_20270110_summary.md](defense_20270110_summary.md)）**：
> - **3 类 3D 检测**：**`5-Arch 16-Way` 3D WBF + `Y11m+COCO_Y26m RescueUnion` 软路由**（锁定清单 `configs/ensemble_5arch_16way_lock.yaml`），KITTI Val `86.61%` mAP（`Car 91.27 / Ped 79.30 / Cyc 89.27`），单次冻结 Holdout **`81.22%`** mAP（`Car 89.81 / Ped 70.07 / Cyc 83.77`, `Ped F1 0.7079`）。
> - **车道线识别**：白天论文新冠军 **Stage 10 六模型异构共识**（`UPerNet-ConvNeXt-Base` + `SegFormer` + `M2F`, `0.7595 / 0.7692`, `curb21_FP=12`），工程默认 `high_quality` 为 Stage 9（`0.7500`）；夜间为 **`CLRerNet DLA-34`**（`0.7532`）。
> - **实时演示与 UI**：**FSD v15**（`tools/reality_view.html`，跨帧 `LaneTemporalSmoother`，`outputs/video_perception/` 与 `outputs/defense_demos/`）。
> - 路面箭头检测按维护约定暂停。以下为 2026-11-19 初期单类别 Car 基线记录，留作历史对照：

---

## 历史基线快照（2026-11-19）

项目目前完成了公开 KITTI Car 单类别车辆检测的训练、评价、测速、推理与结果展示。原始 PointPillars 第80轮作为三维基线，YOLOv8n 第80轮 last.pt 作为二维基线；中心定位权重实验没有总体改善，保留作对照。

| 工作 | 状态与证据 |
| --- | --- |
| 数据准备与审计 | 训练5984帧、验证1497帧，帧ID无交叉，增强数据库仅使用训练帧 |
| PointPillars 三维训练与评价 | 80轮完成；3D Moderate AP_R40 88.5647%，BEV Moderate 94.4885% |
| YOLOv8n 二维训练与评价 | 80轮完成；与PointPillars使用同一帧划分 |
| 统一 KITTI 二维评价 | Moderate AP_R40：PointPillars 95.6789%，YOLOv8n 96.3647% |
| 同机 GPU 测速 | GTX1060 6GB，batch1 FP32，同100帧各重复3次：14.64与51.66串行FPS |
| PointPillars独立推理验收 | 8帧17框与保存结果匹配 |
| 统一二维/三维入口 | 同帧真实GPU运行通过，输出状态 complete、数据检查 passed |
| 可视化 | 同帧二维对比、相机投影、BEV、离线三维点云查看器；新增GPU验收对比页面 |
| 工程归档 | 冻结权重、配置、划分、报告、真实GPU验收与代码快照；逐文件SHA256与ZIP校验 |

## 当前结果能支持什么

可以展示图像二维检测和点云三维检测，解释两种输入、框定义与评价指标的差异，并比较当前代码路径在同一显卡上的处理速度。统一入口只负责顺序调用两套模型，没有训练多传感器融合网络。

成绩来自固定随机帧验证划分，没有独立测试集。2026-11-19通过本地官方开发包映射确认：训练与验证共享100条原始drive，1497张验证帧中1489张来自训练已有drive，8张来自未见drive。因此当前划分不是序列独立划分；帧ID没有交叉。完整逐帧关联及来源SHA256见 outputs/sequence_audit/current_split/。YOLO使用COCO预训练，两模型训练初始化不同。已有成绩不能直接当作KITTI官方测试榜或其他划分论文的可比结果；最后一轮未证明为最佳轮。

统一GPU验收在000003帧、阈值0.5下，PointPillars输出1框并与参考匹配，YOLO输出2框且格式检查通过。框数不是精度，单帧不是泛化评价。此次YOLO自动矩形输入224×640，不能用其日志Speed替换固定640×640规范测速。

## 后续优先级

1. 在桌面打开最新归档的index.html，确认二维图片、三维交互以及GPU验收页面能正常显示。三维页面数据和交互脚本检查已通过，真实浏览器显示仍需桌面确认。
2. 如继续做研究改进，先按已找到的官方原始drive映射确定分组划分和评价规则，再重新准备数据库、训练并设计单项对照；保持现有模型与成绩不变。不能直接重新划分后用旧权重声称独立测试，也不应将同drive内不同帧称为未见序列。
3. 待用户决定开始论文，再用冻结结果整理实验章节和答辩材料。当前主任务为汽车、行人和骑行者的二维与三维检测，以及车道线识别。范围与数据门槛见docs/graduate_design_scope.md。

运行新数据的统一入口：`python scripts/demo.py pointpillars --input 点云文件` 或 `python scripts/demo.py yolo --input 图像文件`。单帧集成验收：`python scripts/validate_demo.py`。迁移Windows新推理需完整项目和WSL2环境，离线展示只需解压ZIP并打开index.html。
