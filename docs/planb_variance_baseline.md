# 方案 B 重复训练的波动基线

用途：给 U1（PointPainting）与方案 B 的差值提供一个量级参照，判断哪些增益超出单次训练的随机波动。

## 两次训练

| 项 | Linux 本机 | Windows |
| --- | --- | --- |
| 配置 | `song_planb_pointpillars_012.yaml` | 同名方案，来自用户提供的汇总表 |
| 体素 / 轮数 / batch | 0.12 m / 80 / 2 | 0.12 m / 80 / 2 |
| 峰值学习率 | 1.5e-3（adam_onecycle） | 1.5e-3 |
| AMP | 关闭（日志 `USE_AMP: False`） | 开启（`configs/planb_pointpillar_012.yaml`） |
| y 方向点云范围 | ±39.84 m | ±39.36 m |
| 最大体素数 train / test | 32000 / 64000 | 30000 / 40000 |
| 随机种子 | 666，`fix_random_seed` | 666（`docs/windows_u1_training_record.md`） |
| 数据划分 | `kitti_three_class_seed666` | `kitti_three_class_seed666` |
| 验证帧数 | 1218 | 1218 |
| 来源 | `planb_train.log`，第 80 轮权重 | 用户提供，本机无原始文件 |

## 验证集 Moderate 3D AP_R40

| 类别 | Linux | Windows | 差值 |
| --- | --- | --- | --- |
| Car（IoU 0.70） | 79.90 | 79.80 | +0.10 |
| Pedestrian（IoU 0.50） | 46.06 | 46.69 | −0.63 |
| Cyclist（IoU 0.50） | 69.04 | 68.59 | +0.45 |
| 三类均值 | 65.00 | 65.02 | −0.02 |

Linux 一栏的原始值：Car 79.8980、Ped 46.0593、Cyc 69.0366，均读自日志最终评估块。

## 解读

- 两次三类均值相差 0.02 pp，单类差值在 0.1 到 0.6 pp。
- 这只是两次训练，不能当作严格的方差估计，只能当量级参照。
- 种子和划分相同，但 AMP、y 方向范围和体素上限三项配置不同，硬件也不同（GTX 1060 对 RTX 3050）。所以差值是"配置小改动加环境"的综合波动，不是纯随机波动。

## 对 U1 增益的含义（Val，纯 3D）

| 项 | U1 − 方案 B | 与 0.1–0.6 pp 量级相比 |
| --- | --- | --- |
| Cyc | +5.98 pp | 远超，结论稳固 |
| Ped | +2.87 pp | 高于，但样本仅两次，只写“趋势” |
| Car | −0.57 pp | 同量级，写成持平 |

U1 数值取自 `outputs/three_class/upgrade_v2/u1_pointpainting_pp012_bs2_amp_seed666/status.json` 第 80 轮验证集：Car 79.2294、Ped 49.5625、Cyc 74.5698。方案 B 取自本节上表的 Windows 一列。

融合后：Ped +1.30 pp 与波动同量级，不写成结论；Cyc +3.48 至 +4.29 pp 超出波动。

## 待确认

1. Windows 表中方案 B 数字是否取自第 80 轮权重。
2. 若要给出置信区间，需要两边逐帧预测，做按帧配对 bootstrap。

种子和划分已于 Windows 上传（提交 `fd1aefb`）中确认。

## 论文写法建议

写成“方案 B 在两种环境下各训练一次，三类均值 65.0% 与 65.0%，单类相差 0.1 至 0.6 pp”，并注明 AMP 设置不同。不要写成“多种子均值 ± 标准差”。
