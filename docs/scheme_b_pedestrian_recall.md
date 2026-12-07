# Linux 行人召回率实验

方案 B 使用 `song_planb_pointpillars_012.yaml`，水平柱体 0.12 m、y 范围 ±39.84 m、batch 2、峰值学习率 0.0015，从头训练 80 轮，关闭 AMP。第二个模型是 YOLO11m@1024，训练最多 60 轮，patience 为 15。两者按相同的 KITTI 行驶序列划分衔接。此前的 Windows 汇总只作历史记录。Linux 新组合的基线以本机训练、冻结融合配置和一次 986 帧留出评估为准。

每轮召回对照使用相同验证集上的基准方案确定误检预算，候选门槛须满足验证集误检数不超过基准。在预算内比较召回，并记录 3D AP_R40 及汽车、骑行者的指标。参数锁定后，每个方案在留出集评一次，报告实测结果。

## 本轮 CPU 验证

使用 `pointpillars_batch2_final/fusion` 中锁定的融合参数、YOLOv8n 预测和 batch 2 的三维候选，重放完整 1,218 帧验证集。KITTI Moderate 行人三维 IoU 匹配使用评估器的严格大于 0.50 规则。重放得到 3D AP_R40 64.009197822%、TP 755、FP 246、FN 467，与归档验证结果一致。未对留出集运行推理、审计或门槛选择。

| 分组 | TP | FN | IoU 不达标 | 有达标候选 | 无重叠候选 |
| --- | ---: | ---: | ---: | ---: | ---: |
| 全部 | 755 | 467 | 179 | 281 | 7 |
| 深度 <20 m | 639 | 262 | 111 | 150 | 1 |
| 深度 20–40 m | 116 | 193 | 59 | 130 | 4 |
| 深度 ≥40 m | 0 | 12 | 9 | 1 | 2 |
| 无遮挡 | 642 | 329 | 130 | 196 | 3 |
| 部分遮挡 | 113 | 138 | 49 | 85 | 4 |

距离是相机坐标系的 z 深度。281 个存在达标候选的漏检中，234 个低于显示门槛，46 个在融合筛选或几何调整时失去达标候选，1 个在主 NMS 后的处理阶段失去达标候选。本次两套三维缓存均已通过检测器的分数门槛与 NMS。7 个漏检表示在已检查阶段没有正三维重叠，筛选前候选需要另行导出才能继续归因。[逐目标归因及距离与遮挡交叉表](../outputs/three_class/pointpillars_batch2_final/recall_validation/miss_audit.json)

| 显示门槛（约值） | 召回率 | 精确率 | TP | FP | FN | 3D AP_R40 |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 1.125000 | 61.78% | 75.42% | 755 | 246 | 467 | 64.01% |
| 1.150462 | 61.21% | 76.25% | 748 | 233 | 474 | 64.01% |
| 1.196235 | 60.31% | 77.91% | 737 | 209 | 485 | 64.01% |

工作点按验证集原门槛的误检预算选择。预算内优先提高 TP，相同时优先降低 FP，重复计数合并。246 个误检的预算内原门槛已经达到最高召回。AP 由完整排名计算，改变显示门槛会改变固定工作点的计数。[完整门槛和指标](../outputs/three_class/pointpillars_batch2_final/recall_validation/operating_points.json)

## batch 2 验证集逐框诊断

### B 类的 234 个低分漏检

每个目标取最终排名中分数最高、3D IoU 大于 0.50 的有效候选，共 234 个独立框。复现的融合分为原始三维分数、0.80 倍 refiner 质量分，以及 0.75 倍相机证据之和。相机证据是与预测框投影重叠的 YOLO 行人框中最大的「置信度 × 投影 IoU」，仅考虑置信度至少 0.25 的框。另用 YOLO 框与目标的二维真值 IoU ≥0.50 判定相机是否检到同一目标。同一目标有多个匹配框时，按其中最高置信度分组。逐框记录保存实际进入直接加分的 YOLO 框，以及进入 refiner 相机特征的匹配框。两路相机特征使用的最低置信度不同。

| 分组 | 数量 | 相机无匹配 | 有匹配但置信度 <0.25 | 有匹配且置信度 ≥0.25 | 三维原分中位数 | refiner 质量分中位数 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 全部 | 234 | 151 | 28 | 55 | 0.515 | 0.123 |
| 深度 <20 m | 114 | 60 | 13 | 41 | 0.507 | 0.241 |
| 深度 20–40 m | 120 | 91 | 15 | 14 | 0.523 | 0.022 |
| 无遮挡 | 154 | 99 | 18 | 37 | 0.495 | 0.131 |
| 部分遮挡 | 80 | 52 | 10 | 18 | 0.535 | 0.117 |
| 预测框内 10–29 点 | 20 | 15 | 3 | 2 | 0.444 | 0.021 |
| 预测框内 30–99 点 | 124 | 92 | 15 | 17 | 0.530 | 0.042 |
| 预测框内 ≥100 点 | 90 | 44 | 10 | 36 | 0.470 | 0.243 |

B 类中没有深度 ≥40 m 或框内少于 10 点的样本。179／234 个缺少置信度至少 0.25 的同目标相机匹配。20–40 m 组有 106／120 个缺少这类匹配，且三维原分中位数与近距组接近，refiner 质量分从 0.241 降至 0.022。相机检出和远距低质量分在这批数据中同时出现。YOLO11m 能找回多少同目标相机框，要用同一划分实测。

55 个有可用相机匹配的目标中，52 个的同目标框确实参与了直接加分。该组实际使用的 YOLO 置信度中位数为 0.609，投影 IoU 中位数为 0.605，仍未到 1.125 的显示门槛。55 个目标距门槛的分差中位数为 0.176。离门槛最近的 19 个 B 类候选中，有 11 个具备可用相机匹配。这组更适合检验 refiner 能否把有效三维框排到分数相近的误检之前。上述计数区分了相机缺少匹配、相机置信度偏低和相机证据已被使用三种情况。[234 个框的原始分数、质量分、相机置信度、投影 IoU 及点数](../outputs/three_class/pointpillars_batch2_final/recall_validation/ranking_diagnostics.json)

### A 类的 179 个定位漏检

给每个漏检选取三个已保存阶段中与标注三维 IoU 最高的行人候选。原始 IoU 中位数为 0.432，其中 126 个最佳框来自最终融合，48 个来自主 NMS 后，5 个来自分组 NMS 后。逐次把预测框的一个参数或一组参数替换为标注值，其他参数保持原值。位置使用相机坐标中的几何中心，替换高度时固定几何中心。朝向误差按三维框的 180° 周期计算。

| 替换参数 | 绝对误差中位数 | IoU 增量中位数 | 达到 3D IoU > 0.50 的目标数 |
| --- | ---: | ---: | ---: |
| 横向中心 | 6.1 cm | 0.004 | 33 |
| 高度方向中心 | 7.1 cm | 0.005 | 24 |
| 深度中心 | 7.3 cm | 0.004 | 34 |
| 长度 | 18.0 cm | 0.021 | 63 |
| 宽度 | 21.3 cm | 0.054 | 73 |
| 高度 | 8.3 cm | 0.002 | 11 |
| 朝向 | 17.5° | 0.000 | 20 |
| 三轴中心 | — | 0.050 | 84 |
| 长宽高 | — | 0.122 | 103 |

宽度是影响最大的单项，其次是长度。联合替换尺寸达标 103 个，联合替换中心达标 84 个，其中 39 个两种替换都能过线。深度和横向各能单独解释约三十个，差距只有 1 个。各项统计会重叠，替换使用真值，只衡量定位敏感性。[逐框尺寸、中心与朝向对照](../outputs/three_class/pointpillars_batch2_final/recall_validation/ranking_diagnostics.json)

### 与低分漏检相邻的误检

在验证集用相同 KITTI 规则做诊断匹配，列出与任一 B 类候选的融合分数相差不超过 0.02 的误检。B 类分数覆盖 0.143 至 1.121，因此完整列表包含 7,707 个误检，其中 7,451 个未能关联到相近的三维标注，182 个与行人标注有至少 0.10 三维重叠，30 个更接近骑行者标注，44 个更接近其他类别。严格重复框定义为与已经匹配的同一行人标注的 3D IoU 大于 0.50，在这份列表里为 0。“未关联”包含背景、未标注目标和位置差异较大的框。

在接近显示门槛的 1.075 至 1.125 窗口，有 19 个 B 类漏检和 22 个误检。22 个误检中有 15 个未关联、6 个与行人标注重叠、1 个更接近 `Person_sitting`。19 个 B 类候选和 22 个误检的 refiner 质量分中位数分别为 0.504 和 0.555。逐对比较加入质量分前后的相对排名，22 个误检中有 18 个因加入质量分，超过了至少一个原来排在前面的达标候选。比较使用同一批框和固定的相机证据，未重跑匹配或选参。以下是部分逐帧记录。

| 帧 | 框序号（从 0 起） | 融合分 | 核对结果 |
| --- | ---: | ---: | --- |
| 004588 | 1 | 1.111 | 图像投影落在街边广告牌上，YOLO 行人分 0.404，投影 IoU 0.569 |
| 001795 | 1 | 1.076 | 图像投影落在人行道立式招牌上 |
| 001046 | 10 | 1.113 | 图像投影中可见行人，框未与相近三维标注关联 |
| 000251 | 1 | 1.124 | 与行人标注三维 IoU 为 0.490 |
| 003306 | 8 | 1.078 | 与 `Person_sitting` 的 3D IoU 为 0.384 |
| 001748 | 28 | 1.015 | 与骑行者标注 3D IoU 为 0.446 |

门槛附近可优先复核的难负样本包括招牌等立体物、投影对齐但缺少三维重叠的框，以及接近 0.50 的行人定位框。视觉抽查只用于核对上述图像案例，逐框类别计数来自标注重叠规则。[完整误检清单与每框分数组成](../outputs/three_class/pointpillars_batch2_final/recall_validation/ranking_diagnostics.json)

## YOLOv8n 相机侧召回

在 1,218 帧验证集上，用原 YOLOv8n 权重以 768 输入重跑 CPU 推理，NMS IoU 为 0.70。沿用 KITTI Moderate 行人真值条件，每帧按二维 IoU ≥0.50 最大化一对一匹配数，以 IoU 总和处理并列。距离按标注的相机 z 深度分组。这是已导出的二维框能覆盖的目标数量。

| YOLO 置信度下限 | 0–<20 m（901） | 20–<40 m（309） | ≥40 m（12） | 全部（1,222） |
| ---: | ---: | ---: | ---: | ---: |
| 0.05 | 802（89.01%） | 170（55.02%） | 0（0.00%） | 972（79.54%） |
| 0.10 | 783（86.90%） | 149（48.22%） | 0（0.00%） | 932（76.27%） |
| 0.25 | 719（79.80%） | 110（35.60%） | 0（0.00%） | 829（67.84%） |

YOLO11m@1024 用同一工具和同一真值比较，报告各距离段找回、失去和净增的匹配目标数。该对照同时包含模型和输入尺寸的变化。[YOLOv8n 逐目标结果](../outputs/three_class/pointpillars_batch2_final/recall_validation/camera_recall_yolov8n.json)

## batch 2 行人尺寸先验消融

保留、减半、去掉分别取训练集尺寸中位数的混合权重 1、0.5、0。长度先验为 0.84 m，宽度先验为 0.61 m。九组共用候选、排名分数、显示门槛 1.125 和中心、前景校正参数，改尺寸后重新计算投影和几何匹配。高度使用原预测值。现有 batch 2 基准组合是完整长度先验、关闭宽度先验。

| 长度先验 | 宽度先验 | 召回率 | 精确率 | 误检 | 漏检 | 3D AP_R40 |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 1 | 1 | 61.95% | 75.78% | 242 | 465 | 64.24% |
| 1 | 0.5 | **63.09%** | **77.18%** | **228** | **451** | **66.75%** |
| 1 | 0（基准） | 61.78% | 75.42% | 246 | 467 | 64.01% |
| 0.5 | 1 | 60.80% | 74.00% | 261 | 479 | 61.73% |
| 0.5 | 0.5 | 61.13% | 74.33% | 258 | 475 | 62.20% |
| 0.5 | 0 | 59.66% | 72.32% | 279 | 493 | 59.92% |
| 0 | 1 | 53.36% | 63.86% | 369 | 570 | 49.65% |
| 0 | 0.5 | 53.60% | 64.41% | 362 | 567 | 50.17% |
| 0 | 0 | 53.44% | 64.33% | 362 | 569 | 49.96% |

完整长度先验配半量宽度先验，在 246 个验证误检预算内召回最高。相对基准少 18 个误检、16 个漏检，召回提高 1.31 个百分点，AP 提高 2.74 个百分点。Windows 方案 B 随后确认该组合有效，按用户提供的结果，留出集行人 3D AP_R40 为 60.90%。Linux 新模型的融合默认采用长度权重 1.0、宽度权重 0.5，高度使用预测值。[batch 2 九组完整指标](../outputs/three_class/pointpillars_batch2_final/recall_validation/size_prior_ablation.json)

## batch 2 分距离相机证据门槛

在同一 1,218 帧验证集上，用融合前预测框的相机 z 深度决定相机置信度门槛。20–<40 m 分别比较 0.15、0.10 和 0.05，其他距离使用 0.25。新增低置信度框沿用「置信度 × 投影 IoU」加权，与原有证据取最大值，再乘锁定的相机权重 0.75。实验只调整直接相机加分，沿用 refiner 的相机输入和原尺寸先验，并重算排序后的去重与三维匹配。每组在 246 个验证误检预算内选择召回最高的显示门槛，召回相同时优先选误检更少的门槛。AP 由完整排序计算。

| 20–<40 m 相机置信度下限 | 显示门槛（约值） | 总召回 | 精确率 | 误检 | 漏检 | 20–<40 m 召回 | 3D AP_R40 |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 0.25（基准） | 1.125000 | 61.78% | 75.42% | 246 | 467 | 116/309（37.54%） | 64.01% |
| 0.15 | 1.131516 | 61.78% | 75.65% | 243 | 467 | 116/309（37.54%） | 64.07% |
| 0.10 | 1.131516 | 61.95% | 75.62% | 244 | 465 | 118/309（38.19%） | 64.06% |
| 0.05 | 1.131516 | 61.95% | 75.55% | 245 | 465 | 118/309（38.19%） | 64.08% |

0.10 和 0.05 均在 20–<40 m 多匹配 2 个行人，总召回增加 0.16 个百分点。0.10 的误检比 0.05 少 1 个，0.05 的 AP 为本轮最高，比基准提高 0.07 个百分点。沿用原显示门槛 1.125 时，三个降门槛方案的误检分别为 248、249 和 250，均高于验证预算。降相机门槛归档为负面结果，已结束该对照。[完整指标与目标分组](../outputs/three_class/pointpillars_batch2_final/recall_validation/distance_camera_evidence.json)

## 两个模型训练完成后的运行顺序

在项目根目录设置路径。按实际 YOLO11m 训练目录替换 `YOLO_WEIGHT`。以下 GPU 命令在两个训练任务都结束后，由用户在普通终端运行。检测器推理可使用 1060，融合拟合和评估使用 CPU。

```bash
cd '/home/sti/桌面/Song'
export PYTHONDONTWRITEBYTECODE=1
LIDAR_WEIGHT=external/OpenPCDet/output/custom_models/song_planb_pointpillars_012/linux_planb_012_seed666/ckpt/checkpoint_epoch_80.pth
LIDAR_CONFIG=external/OpenPCDet/tools/cfgs/custom_models/song_planb_pointpillars_012.yaml
YOLO_WEIGHT=outputs/填写实际训练目录/weights/best.pt
FUSION_DIR=outputs/three_class/linux_planb_yolo11m_1024
mkdir -p "$FUSION_DIR"
```

使用 `song` 环境提取训练候选。默认抽取 880 帧，保留为此前方法的对照。扩展实验用 `--max-frames 5277` 遍历全训练集，也可以指定较小的帧数。指定后按种子 666 无放回抽样，完整列表写入候选清单。随后用 `song-yolo` 环境生成同帧及验证集的二维预测。

三维模型见过训练帧，训练候选分布会比验证集更干净。覆盖更多训练帧有助于增加样本量，这一分布偏差仍存在。refiner 和中心回归在训练帧拟合，融合参数和扩样方案在验证集比较。

```bash
source scripts/activate_song.sh
python tools/collect_pedestrian_refinement.py --checkpoint "$LIDAR_WEIGHT" \
  --model-config "$LIDAR_CONFIG" --device cuda --max-frames 5277 --output "$FUSION_DIR/train_proposals.pkl"
conda activate song-yolo
python tools/predict_yolo_three_class_splits.py --weights "$YOLO_WEIGHT" --imgsz 1024 --device 0 \
  --train-proposals "$FUSION_DIR/train_proposals.pkl" --output "$FUSION_DIR/camera_train"
python tools/predict_yolo_three_class_splits.py --weights "$YOLO_WEIGHT" --imgsz 1024 --device 0 \
  --split val --conf 0.049 --output "$FUSION_DIR/camera_val"
```

新质量重排器与中心回归只从训练帧拟合，并记录配置、模型及预测的 SHA256。然后提取验证集两个 NMS 阶段的候选。融合使用验证集锁定行人的评分权重、中心和前景点云参数、显示门槛及骑行者显示门槛，并导出完整排名。

Refiner 相机特征随机丢弃列为待验证项。`fit_scheme_b_fusion.py` 的 `--camera-dropout` 设置训练时按候选将六个相机特征一起置零的概率，基础训练取 0。后续优先核对 Windows 三项实验中相机特征丢弃的结果。

```bash
source scripts/activate_song.sh
python tools/fit_scheme_b_fusion.py --checkpoint "$LIDAR_WEIGHT" --model-config "$LIDAR_CONFIG" \
  --camera-weights "$YOLO_WEIGHT" --imgsz 1024 --output "$FUSION_DIR" \
  --camera-predictions "$FUSION_DIR/camera_train/train.json"
FUSION_ARGS=(--output "$FUSION_DIR" --checkpoint "$LIDAR_WEIGHT" --model-config "$LIDAR_CONFIG"
  --camera-weights "$YOLO_WEIGHT" --imgsz 1024 --camera-val "$FUSION_DIR/camera_val/val.json")
python tools/evaluate_batch2_fusion.py collect-val "${FUSION_ARGS[@]}" --device cuda
python tools/evaluate_batch2_fusion.py validate "${FUSION_ARGS[@]}"
```

相机召回缓存保留至 0.049 以覆盖 0.05 档。融合保持原来 0.10 的相机缓存输入口径，运行时由融合入口筛选。

```bash
python tools/evaluate_pedestrian_camera_recall.py --predictions "$FUSION_DIR/camera_val/val.json" \
  --compare-to outputs/three_class/pointpillars_batch2_final/recall_validation/camera_recall_yolov8n.json \
  --output "$FUSION_DIR/camera_recall_yolo11m.json"
python tools/evaluate_pedestrian_size_prior.py "${FUSION_ARGS[@]}" \
  --report "$FUSION_DIR/val_size_prior_ablation.json"
```

如需在验证集区分检测器筛选前的候选覆盖，从 OpenPCDet 的 `tools` 目录运行一次诊断导出。它只保存可能与真值重叠的框，供归因使用。

```bash
SONG_ROOT="$PWD"
(
  cd external/OpenPCDet/tools
  python "$SONG_ROOT/tools/export_pedestrian_pre_nms.py" --split val \
    --checkpoint "$SONG_ROOT/$LIDAR_WEIGHT" --model-config "$SONG_ROOT/$LIDAR_CONFIG" \
    --output "$SONG_ROOT/$FUSION_DIR/val_pre_score.pkl"
)
PEDESTRIAN_CUTOFF=$(python -c 'import json,sys; print(json.load(open(sys.argv[1]))["selected"]["rule"]["score_threshold"])' \
  "$FUSION_DIR/validation_selection.json")
python tools/audit_pedestrian_recall.py audit --split val --final "$FUSION_DIR/val_ranked.pkl" \
  --pre-score "$FUSION_DIR/val_pre_score.pkl" --post-nms "$FUSION_DIR/val_joint_0.01.pkl" \
  --pre-fusion-filter "$FUSION_DIR/val_per_class_ped_0.20.pkl" --cutoff "$PEDESTRIAN_CUTOFF" \
  --reference "$FUSION_DIR/validation_selection.json" --output "$FUSION_DIR/val_miss_audit.json"
python tools/audit_pedestrian_recall.py select --final "$FUSION_DIR/val_ranked.pkl" \
  --cutoff "$PEDESTRIAN_CUTOFF" --reference "$FUSION_DIR/validation_selection.json" \
  --output "$FUSION_DIR/val_operating_points.json"
```

验证集参数锁定后，再生成完整留出集相机预测和三维候选。融合评估一次性输出三类指标与完整排名。

```bash
conda activate song-yolo
python tools/predict_yolo_three_class_splits.py --weights "$YOLO_WEIGHT" --imgsz 1024 --device 0 \
  --split holdout --output "$FUSION_DIR/camera_holdout"
source scripts/activate_song.sh
HOLDOUT_CAMERA=(--camera-holdout "$FUSION_DIR/camera_holdout/holdout.json")
python tools/evaluate_batch2_fusion.py collect-holdout "${FUSION_ARGS[@]}" "${HOLDOUT_CAMERA[@]}" --device cuda
python tools/evaluate_batch2_fusion.py evaluate-holdout "${FUSION_ARGS[@]}" "${HOLDOUT_CAMERA[@]}"
```

工作点对照可以向 `select` 传入 `--budget-from`，使用同一验证集上基准方案的 `validation_selection.json` 设定误检预算。`holdout` 读取选定门槛并报告召回、精确率、误检、漏检和 AP。
