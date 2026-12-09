# 多目标跟踪演示（不改训练、不加数据）

> 2026-12-09：浏览器展示和旧动画已暂停，以下为历史操作记录。当前项目以模型终选与权重核验为主。

在现有三分类检测结果之上增加时序关联，给每个目标分配跨帧稳定的 ID。
不训练任何网络，不使用 holdout 之外的额外标注。

## 方法

- **关联度量**：鸟瞰图旋转框 IoU（Sutherland–Hodgman 多边形裁剪，纯 numpy 实现，`src/tracking/tracker.py`）
- **运动模型**：常速度预测，按真实原始帧号算 Δt（`scan_period = 0.1 s`）
- **匹配**：同类内匈牙利算法，IoU 低于 `min_iou` 的配对丢弃
- **轨迹管理**：连续 `max_age` 帧未匹配则回收；`min_hits` 帧后才对外输出
- **输入**：检测框（7 维）+ 类别；跟踪器不读点云、不读图像，可独立替换检测器

## 演示配置

| 项 | 值 |
| --- | --- |
| 预测文件 | `outputs/three_class/local_pointpillars_batch_pilot/batch2_full_validation/result.pkl`（val，1218 帧） |
| 演示序列 | `2011_09_26_drive_0009_sync`，前 200 帧（同一 drive 内连续采样） |
| 置信度门限 | 0.3 |
| `min_iou` | 0.05 |
| `max_age` | 2 |
| `min_hits` | 2 |

参数只在 val 上选定，**holdout 未参与**。

## 结果（200 帧，约 20 s 行车）

| 指标 | 数值 |
| --- | --- |
| 轨迹总数 | 88 |
| 中位观测帧数 | 14 |
| 最长轨迹 | 43 帧 |
| ≥3 帧的轨迹 | 70 条 |
| 关联率（本帧框承接上一帧 ID 的比例） | 93.1% |
| 类别分布 | Car 85 / Pedestrian 2 / Cyclist 1 |

该 drive 以轿车为主，行人和骑行者样本极少，类别分布不代表检测能力。

## 集成到正式演示页

正式入口 `outputs/road_training/perception_demo/index.html` 新增：

- 帧选择器里的 **「▶ 连续播放」**，按 0.4 s 间隔自动播放 40 帧跟踪序列
- 三维投影框标签显示 `#轨迹号 · 速度`，例如 `#6 · 3.9 m/s`
- 鸟瞰图绘制目标拖尾（最近 20 帧质心），并在框旁标注轨迹号

- 鸟瞰图中，每个框内的激光点按类别颜色叠画（汽车绿、行人黄、骑行者蓝），随显示模式和阈值同步筛选

跟踪跑在页面默认的 `pedestrian_ranking` 模式上，与展示的框完全一致。

框内点云着色的实现：构建时用每个框的雷达坐标框（`lidar_box`）取框内点，去重后换算成鸟瞰像素，按帧存入 `clouds`，各模式的框用 `cloud` 下标引用。朝向约定在 KITTI 真值上验证过：148 辆汽车里，当前朝向的框内点数（56299）明显多于其他朝向变体（19438 / 47905）。正式入口 60 帧共 328 个框全部有点，去重后鸟瞰像素中位数为汽车 69、行人 16、骑行者 22，页面数据增加约 2.5 MB。

| 项 | 值 |
| --- | --- |
| 序列 | holdout `2011_10_03_drive_0047_sync`，前 40 帧 |
| 轨迹数 | 24 |
| 中位观测帧数 | 7.5 |
| 最长轨迹 | 32 帧 |
| 带 ID 的框 | 198 / 232（85%） |
| 关联率 | 87.9% |

重建命令：

```bash
python tools/build_perception_demo.py \
  --output outputs/road_training/perception_demo \
  --pedestrian-comparison --pedestrian-ranking --lane-overlay --tracking 40
```

（脚本要求输出目录是新的子目录，替换正式入口时先移走旧目录。）

## 局限（论文中必须写明）

1. KITTI Object 标注**没有跨帧轨迹 ID**，因此无法计算 MOTA / IDF1 等标准指标。
2. “关联率”是自洽性指标，只用检测器自身的框衡量时序连续性，**不能**当作精度指标。
3. 训练帧是抽样标注：同一 drive 内相邻样本的中位间隔为 2 个原始帧（0.2 s），最大可达 1 秒以上，运动连续性弱于 10 Hz 视频。
4. 跟踪不改变检测指标，三分类 AP（Car 82.07 / Ped 39.11 / Cyc 68.55 holdout）不受影响。

## 复现

```bash
python -m unittest tests.test_tracking -v          # 17 个单元测试
python tools/build_tracking_demo.py --max-frames 200
```

输出：`outputs/three_class/tracking_demo/`（`val_tracking.gif`、`first/middle/last.png`、`summary.json`）。
