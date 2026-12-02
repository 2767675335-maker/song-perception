# 车道线与路面标识数据集候选

整理日期：2026-11-16。当前执行环境DNS不可用，以下是已知官方项目入口与筛选建议，不代表已联网核验当前下载链接、许可、版本或完成下载。应以实际下载版本的标签字典与许可文件为准。

## 优先候选

| 数据集 | 官方入口 | 适用任务 | 与目标规范的差异 |
| --- | --- | --- | --- |
| OpenLane | https://github.com/OpenDriveLab/OpenLane | 车道线几何、线型与颜色类别 | 已知类别体系包含白/黄色的虚实、单双及部分组合线型等；须逐项核对实际category字典。不能假设包含蓝线、虚拟连接线和鱼骨线。不是路面20类标识的替代数据源 |
| ApolloScape Lane Segmentation | https://apolloscape.auto/lane_segmentation.html ，代码 https://github.com/ApolloScapeAuto/dataset-api | 车道线与路面标记的像素语义标注 | 适合优先检查箭头和其他路面符号；须核对其实际类别、样本量、实例可分性与目标20类映射，不承诺全部覆盖 |
| BDD100K | https://bdd-data.berkeley.edu/ ，工具 https://github.com/bdd100k/bdd100k | 图像车道标注与道路场景 | 车道标记任务含颜色、样式等属性；具体版本不一定提供所需单双组合细分类，不可将单一“实线”属性等同于单实/双实分类 |
| CULane | https://xingangpan.github.io/projects/CULane.html | 车道线几何预训练或检测基线 | 通常提供车道线轨迹，不足以直接监督全部颜色和线型，不能当作完整线型分类数据 |

OpenLane与OpenLane-V2是不同数据项目，下载时不要因名称相似而混淆任务与标注。ApolloScape需选择Lane Segmentation任务的数据，不是只下载通用场景解析数据。

## 建议的使用顺序

1. 优先获取OpenLane的README、少量图像及对应车道标注，核验几何、类别与坐标定义，再决定是否下载完整数据。
2. 获取ApolloScape Lane Segmentation的类别定义、少量图像及标签，统计箭头种类与实例数。
3. 将实际标签建立映射表，不根据英文词形猜测混合虚实线的左右方向。左右必须与车道行进方向、折线点序或视图约定统一。
4. 对公开数据缺失的类别采集或补标。没有样本的类先标记unsupported，不能填入其他类别、生成假标签或宣称已支持。
5. 只需论文入门基线时先训练有足够样本的常用类别。若要求完整20类，需逐类查样本覆盖，罕见四向组合、减速带等可能需专门数据。

## 目标标签与映射要求

颜色原始ID：0 white、1 yellow、2 blue。
线型原始ID：100 virtual_line（不绑定颜色）、0 single_solid、1 single_dashed、2 double_solid、3 double_dashed、4 left_dashed_right_solid、5 left_solid_right_dashed、6 chevron。
路面标识原始ID：1 straight、2 left、3 straight_left、4 right、5 straight_right、6 left_right、7 straight_left_right、8 u_turn、9 straight_u_turn、10 left_u_turn、11 straight_left_u_turn、12 right_u_turn、13 straight_right_u_turn、14 left_right_u_turn、15 straight_left_right_u_turn、16 guide_arrow、17 triangle、18 diamond、19 speed_reduction_marking、20 speed_bump。

原始ID应保留在数据元信息中；若训练框架要求0起连续类别，另建train_id映射，不覆盖原始ID。
虚拟连接线不是可见涂装，普通图像数据通常无法直接提供其完整真值，需要拓扑定义和额外标注。
双线需确认是作为单个双线对象标注，还是两条单线分别标注；不能简单把两个相近线条自动视为同一双线。
不明确的颜色/线型不应被强制归为white或single_solid，可使用unknown/忽略规则。

## 数据接收目录

建议用户通过浏览器下载到：/home/sti/下载/道路标识数据/。
先下载README、LICENSE、类别字典、5到20张图像及对应原始标签，确认可解析后再下载全量。
检查清单：标签几何形式、类别ID、坐标系、样本配对、缺失类、实例数量、训练验证拆分、许可证和再分发限制。
公开可下载不等于允许任意再分发，下载时按各数据来源要求申请、注册或接受条款。

## 与现有工程的关系

当前PointPillars模型仅用于汽车点云3D检测。新增图像任务需要独立数据处理与模型，不能用更改Car类别名代替训练。
当前KITTI图像可以作为自标注来源，但原始Car标签不包含这些车道线与路面标识真值。
若最终任务要求点云BEV而非相机图像，以上图像标签不能直接作为BEV真值，需要标定、地面几何、同步数据和投影误差验证，必要时选择或构建点云BEV标注数据。
