# YOLOv8汽车二维检测

## 数据与范围

沿用PointPillars的KITTI帧划分：5984训练、1497验证，类别0为Car。转换原始label_2中的二维框，不使用三维框投影来代替训练标签；使用全部有正面积的Car框，不按KITTI难度删除。坐标先裁剪到图像范围，再转归一化中心和尺寸，保留无Car帧作为负样本。

输出位于 `data/processed/yolo_car/`。manifest.json记录非Car类别数量、导出框数、空图像数、来源和划分SHA256。默认图片软链接以节省空间，复制到Windows时需使用 `--copy-images` 生成新的真实数据目录，并在目标机修正dataset.yaml的path；不要直接复制软链接。

Van和DontCare在标准YOLO训练中没有对应目标，训练器会将它们作为无正标签区域。困难Car保留，避免把未选难度的汽车全部当背景。Ultralytics验证指标也不执行KITTI忽略规则，所以标准YOLO mAP只描述该YOLO标签协议，不等同于KITTI Car AP_R40。统一二维比较已增加独立KITTI评价器，处理Van、DontCare和难度规则；见 [统一二维评价说明](unified_2d_evaluation.md)。当前尚无YOLO实测成绩，不宣称完成模型对比。

## 独立环境

当前song环境正在训练3D模型，不修改它的依赖。建议3D训练结束后在普通终端准备单独环境：

```bash
conda create -n song-yolo python=3.10 pip -y
conda activate song-yolo
python -m pip install torch==2.5.1 torchvision==0.20.1 --index-url https://download.pytorch.org/whl/cu124
python -m pip install ultralytics==8.3.0 numpy==1.26.4 opencv-python==4.10.0.84 PyYAML==6.0.2
python -c "import torch; from ultralytics import YOLO; print(torch.cuda.is_available())"
```

该组合为待实测的YOLO环境方案，当前没有联网安装或GPU验证Ultralytics。PyTorch版本选择兼顾本机GTX1060 Pascal。安装依赖需要联网；首次yolov8n.pt会下载官方COCO预训练权重，也可在配置model字段指定已下载文件。COCO初始化与当前PointPillars从头训练不同，应在实验报告中交代，不能把性能差异全部归因于传感器。

## 数据准备与训练

已准备默认目录，无需重复转换。需要重建时使用新目录，不覆盖旧目录：

```bash
cd /home/sti/桌面/Song
python tools/prepare_yolo_dataset.py --output data/processed/yolo_car_new
# 默认只检查、打印计划，不使用GPU
python scripts/train_yolo.py
# 等3D实验完成后，在song-yolo环境执行
python scripts/train_yolo.py --execute
```

默认配置 `configs/yolo/yolov8n_car.yaml`：YOLOv8n预训练、80轮、640输入、batch4、workers0、seed666、AMP关闭。显存不足时降低batch并记录改动，不保证batch4已经实测可用。入口默认拒绝在center15训练锁持有期间运行，默认拒绝覆盖已有输出。它不具备操作系统级GPU独占锁，不应同时手动启动其他GPU任务。

输出在 `outputs/yolo/yolov8n_car_seed666/`。比较时优先固定last.pt与PointPillars第80轮对应报告；若采用best.pt，应说明由验证集选择，不能称作独立测试。不能直接比较两个模型训练Loss大小。

## 评估与导出

```bash
python scripts/eval_yolo.py --checkpoint outputs/yolo/yolov8n_car_seed666/weights/last.pt
python scripts/eval_yolo.py --checkpoint outputs/yolo/yolov8n_car_seed666/weights/last.pt --execute
```

评估按原图像素坐标导出JSON（bbox_xyxy为左上/右下），保存标准Ultralytics指标、权重SHA256、置信度下限0.001、NMS IoU0.7、最多300框等条件。NMS的IoU与匹配正确性的IoU是不同参数。预测JSON不能当作三维框，也没有距离估计。

标准指标包括mAP50和mAP50-95，与KITTI IoU0.7/AP_R40不是同一指标。当前阶段只是准备好训练/评估入口，尚无YOLO权重、二维实测成绩、规范测速结果或统一2D对比结论。统一评价工具已通过PointPillars原日志核对，等YOLO结果产生后即可接入。

## 一键流程（新增）

已利用本机Conda缓存实际创建独立 `song-yolo`（Python3.10）环境。代理会话无法解析GitHub域名，PyPI下载也未成功；该环境目前缺少PyTorch、Ultralytics等依赖，未完成安装或GPU实测。原song训练环境未修改。

可在普通桌面终端完成安装和权重准备，不会启动GPU训练：

```bash
bash /home/sti/桌面/Song/scripts/setup_yolo.sh
```

脚本只安装到song-yolo；使用固定版本requirements-yolo.txt及官方CUDA12.4 PyTorch源，下载官方发行版YOLOv8n预训练权重，记录本地SHA256和来源，再在CPU检查导入和模型架构。下载文件不是训练完成的Car权重，不可直接作为最终模型评估。遇到联网问题保留缓存，不自动修改系统代理或全局安装源。

完整流程默认打印计划：

```bash
cd /home/sti/桌面/Song
bash scripts/run_yolo_pipeline.sh
```

等3D训练及评估全部结束后，再执行：

```bash
bash /home/sti/桌面/Song/scripts/run_yolo_pipeline.sh --execute
```

流程依次执行：环境/权重检查 → 检查GPU是否有计算任务 → 独立16训练/8验证帧1轮试跑 → 从原COCO权重新开始正式80轮训练 → 用last.pt验证并导出1497帧预测 → 重新核对PointPillars统一二维基线 → YOLO统一KITTI二维评估 → 自动比较表 → 8帧真实预测对比图。小样本试跑权重不用于正式训练初始化。

GPU试跑使用batch4检测本机显存是否足够；如失败，流程停下保留日志，不会无声改变超参数。正式训练仍使用configs/yolo/yolov8n_car.yaml。安装阶段不自动启动此流程，也不在后台排队等待3D训练。

输出在 `outputs/yolo_pipeline/时间戳/`：console.log、status.json，小样本目录、YOLO评估与统一AP报告、comparison.md、visual_comparison/index.html。正式训练权重单独位于配置指定的 `outputs/yolo/yolov8n_car_seed666/weights/`。各阶段失败保留状态，不将中途结果标作完成。没有加入自动测速，避免把长时间训练后的显卡状态当成受控速度基准；测速仍独立执行。

若正式训练已完成但后续阶段失败，可用已有Car权重重新执行后续流程：

```bash
bash scripts/run_yolo_pipeline.sh --execute --checkpoint /home/sti/桌面/Song/outputs/yolo/yolov8n_car_seed666/weights/last.pt
```

此方式跳过训练与试跑，只评估已有权重。当前一键入口不支持自动恢复中断的正式YOLO训练，不应把仅完成部分轮数的last.pt声称为第80轮；应先按Ultralytics显式resume方式恢复，再评估。旧输出不覆盖。

## 安装实测更新

2026-11-16，用户完成普通终端安装后，已实际核验song-yolo全部固定版本、权重SHA256和CPU加载COCO 80类网络，检查通过。流程dry-run也已在song-yolo中执行通过。环境记录：outputs/yolo_setup/environment.json；准备状态：outputs/yolo_setup/preparation_status.json。此前网络阻塞描述为历史记录，目前安装已完成。GPU试跑仍未执行；截至14:30的3D实验日志处于第7/80轮，应等待其训练和评估全部结束后再运行YOLO。

## 预测导出文件句柄问题修复

正式训练已到第80轮，标准验证得到precision约0.934、recall约0.901、mAP50约0.960、mAP50-95约0.786。原eval_yolo.py把1497张路径作为列表传给Ultralytics，触发PIL同时打开文件而出现Errno24。已改为cv2逐张读取数组再推理，并按源文件名导出JSON；增加回归检查，2项通过。训练权重未改变；新增真实GPU导出仍待用户普通终端运行。

修复后运行 `bash scripts/run_yolo_pipeline.sh --execute --checkpoint /home/sti/桌面/Song/outputs/yolo/yolov8n_car_seed666/weights/last.pt`，跳过训练和试跑，在新目录重做验证/导出/统一比较/对比图。旧失败目录保留，不覆盖。

## 统一二维评估边界框修复与完成

2026-11-19检查发现1497帧27333个原始预测中有31个图像边缘零高度框，全部低于0.1。保持原始JSON不变，校验器继续拒绝非有限、倒置坐标和非法分数；允许低于评价/显示阈值的零面积候选被过滤，达到阈值仍要求正面积。修复后使用已有预测在CPU继续完成统一评价、比较和8帧真实YOLO对比图，无需重训或重新推理。

统一KITTI二维Car IoU0.7/AP_R40：YOLOv8n Easy98.9350%、Moderate96.3647%、Hard93.5009%；PointPillars投影99.4189%、95.6789%、95.2881%。这些不是3D AP；训练初始化与输入传感器不同，不能据此称某种模型整体更优。流程输出outputs/yolo_pipeline/20261118-182601-197559/，状态已更新完成并注明CPU恢复方式。
