# 中心定位改进实验准备

## 证据和假设

在Moderate、score≥0.3、3D IoU>0.7下，226个定位候选FN都通过了互为最大IoU、预测属于FP、几何中心相距≤2米的筛选。实际配对IoU范围0.319–0.700，中位数0.648；配对仍是启发式，不是身份真值。

中心误差中位数0.304米，长度误差中位数0.315米，朝向轴误差中位数2.55度。仅以真实标注替换中心时，195/226对超过IoU=0.7；替换尺寸时48对，替换朝向时16对。该诊断没有重新匹配、没有重算AP，不能相加或称为模型改善。226对属于筛选的失败样本，不代表全部汽车误差。

可检验假设：对编码后的中心残差增加训练权重，可能改善定位；也可能损害分类、收敛或其他难度表现。损失权重不是确定的修复方案。

## 唯一配置改动

复制实际训练归档YAML，box code_weights从 `[1,1,1,1,1,1,1]` 改为 `[1.5,1.5,1.5,1,1,1,1]`，其余字段保持一致。这前三项为ResidualCoder编码的中心x/y/z残差，不是以米表示的直接回归。实际实现先缩放残差再进入SmoothL1，不能简单称为“总定位损失增加50%”。

独立配置：`external/OpenPCDet/tools/cfgs/custom_models/song_pointpillar_center15.yaml`。
实验计划及原配置、划分哈希：`outputs/experiment_plans/center15.json`。

## 运行方式

推荐在普通终端一键执行：

```bash
bash /home/sti/桌面/Song/scripts/train_center15.sh
```

入口会先核对归档配置哈希、单项改动、训练/验证划分哈希和索引文件，拒绝覆盖已有实验。随后训练80轮、独立评估第80轮并自动生成基线对照表。记录在 `outputs/localization_launch/时间戳/`：console.log、status.json、plan.json，成功结束后增加comparison.md与comparison.json。即使结果下降也会按原值报告。

16项自动测试与真实配置dry-run通过；代理会话尝试启动时仍因CUDA不可用而退出，尚未启动本轮训练。实际启动需普通桌面终端。普通终端的8帧推理已经验证可用，不需要重新安装环境。

中断后仅恢复本实验目录中的已有断点，例如：

```bash
bash scripts/train_center15.sh --resume external/OpenPCDet/output/custom_models/song_pointpillar_center15/center15_seed666/ckpt/checkpoint_epoch_5.pth
```

请按实际已有轮数选择文件；不传resume时不会自动继续。GPU正常情况下预计仍是一天以上的实验，具体以日志为准。


当前只准备配置，未启动训练。现有基线80轮约35小时；新配置实际耗时未测。需要在普通桌面终端的song环境运行。首次训练必须使用空的独立实验目录，避免OpenPCDet自动恢复已有权重；不要用原第80轮权重继续训练来替代从头对照。

```bash
cd /home/sti/桌面/Song
source scripts/activate_song.sh
cd external/OpenPCDet/tools
python train.py --cfg_file cfgs/custom_models/song_pointpillar_center15.yaml --extra_tag center15_seed666 --batch_size 1 --workers 0 --epochs 80 --fix_random_seed --ckpt_save_interval 5 --wo_gpu_stat
```

输出：`external/OpenPCDet/output/custom_models/song_pointpillar_center15/center15_seed666/`。
不要用当前基线训练包装入口代替上述命令，因为包装入口会重新生成基线配置。跨电脑迁移需先修正生成配置中的基础YAML路径。

## 比较规则

主比较固定使用第80轮，保持相同训练/验证划分、seed666、batch1、workers0、80轮及原有评估阈值0.1。报告Easy/Moderate/Hard的3D AP_R40、BEV AP_R40，并以同样score0.3重新计算距离分组召回和定位偏差，不只选择最有利的一项。

评估示例（训练完成后在OpenPCDet/tools内）：

```bash
python test.py --cfg_file cfgs/custom_models/song_pointpillar_center15.yaml --batch_size 1 --workers 0 --ckpt ../output/custom_models/song_pointpillar_center15/center15_seed666/ckpt/checkpoint_epoch_80.pth --extra_tag center15_seed666 --eval_tag center15_final --save_to_file --set DATA_CONFIG.DATA_SPLIT.test val MODEL.POST_PROCESSING.SCORE_THRESH 0.1
```

该实验依旧使用随机帧划分，而且改进方向已参考验证集诊断，所以是模型开发实验，不是独立测试泛化结果。单随机种子波动未知；如发现小幅提升，需进一步复验。当前分析脚本仍默认原基线路径，新模型结果需单独配置分析路径，不能混写原报告。

## 第80轮实验结果（2026-11-18）

训练及独立评估已完成，启动到流程结束约37小时3分。固定第80轮比较：3D AP_R40 Easy由96.2541降至96.1501（-0.1040个百分点）、Moderate由88.5647降至88.3701（-0.1946）、Hard由85.7122升至85.8563（+0.1441）。BEV三种难度分别变化-0.0285、-1.7464、-0.2057个百分点。

该单种子实验未显示总体改善，不能因为Hard小幅增加就认定新模型更好。当前继续采用原基线为默认模型，center15作为对照实验保留。AP不足以直接说明中心误差变大或变小；分组召回及定位偏差需另行分析，不能把AP下降解释成确定的误差原因。

完整对照：outputs/localization_launch/20261116-113318-632112/comparison.md。下一项主任务是YOLO二维训练和统一对比，而非立即继续调整中心权重。
