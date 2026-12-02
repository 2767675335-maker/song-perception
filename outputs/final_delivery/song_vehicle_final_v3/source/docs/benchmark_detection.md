# 检测速度与显存测量

## 当前状态

2026-11-19 已在普通桌面终端完成两套已训练 Car 模型的 GPU 实测，使用 GTX 1060 6GB。两边均为同一组100帧、重复3遍，共各300次有效测量，报告状态为 complete。测速时应保持显卡空闲；工具会检查实验锁及 nvidia-smi 计算进程，但不是操作系统级独占机制。

| 模型 | pipeline 均值 ms | 中位数 ms | P95 ms | 串行 FPS | PyTorch 峰值已分配 MiB |
| --- | ---: | ---: | ---: | ---: | ---: |
| PointPillars | 68.294 | 66.113 | 85.813 | 14.64 | 274.1 |
| YOLOv8n | 19.357 | 19.104 | 21.168 | 51.66 | 39.4 |

[完整对比报告](../outputs/benchmark_comparison/20261119-095528-139468175/comparison.md)。这是当前实现的处理速度；二维图像检测和三维点云检测的任务、输入及计算量不同，不能据此判断检测精度或模型整体优劣。

## 统一设置

- 验证集ID按文件顺序均匀选择默认100帧，两种模型使用同一组帧；不按检测效果挑选。
- 单帧batch1、FP32、10次预热不计入统计；100帧重复3遍，保存300次记录。
- PyTorch CPU线程1，cudnn benchmark关闭、TF32关闭；保存GPU型号、PyTorch/CUDA版本及权重SHA256。框架本身的线程/算子策略并非完全相同。
- 阈值默认0.1。YOLO输入640、NMS IoU0.7、最多300框；PointPillars保持训练配置和原NMS，并执行KITTI相机视野裁剪。
- 每一阶段后同步CUDA，再用主机perf_counter计时，避免把异步GPU调用当作计算完成。所有运行按顺序串行，不做流水线重叠。
- 读取经过操作系统文件缓存影响，不主动清缓存。预热可能进一步缓存部分输入，结果不代表冷磁盘或在线传感器延迟。

## 计时范围

| 阶段 | PointPillars | YOLO |
| --- | --- | --- |
| prepare | 点云/图像/标定读取，FOV裁剪，特征与体素处理，传GPU | 图像读取，letterbox、归一化、传GPU |
| compute | 网络forward，含NMS | 网络推理，不含NMS |
| finish | 框/分数/标签回CPU，转Python对象 | NMS、坐标缩放、框/分数回CPU，转Python对象 |
| pipeline | 上述三个阶段总和 | 上述三个阶段总和 |

pipeline包括当前代码路径实际所需的相机读取（PointPillars为FOV尺寸读取），排除模型加载、JSON序列化、输出写盘、绘图、相机/雷达采集。它是当前实现的处理速度，不代表各框架最优性能。YOLO后端使用默认融合，PointPillars沿用原模型实现，差异会记录在配置中。

两个compute边界不同，不能直接按compute倒数生成“统一FPS”。主比较为串行pipeline耗时/FPS，另列各阶段帮助分析开销。

显存记录PyTorch峰值已分配量，包含驻留模型和框架张量；不等于驱动、缓存及其他进程的整卡占用。每帧前重置峰值统计，预热后释放上一帧输出引用。

## 命令

在项目根目录、song环境准备PointPillars测速，默认只检查输入：

```bash
python tools/benchmark_detection.py --model pointpillars --checkpoint external/OpenPCDet/output/custom_models/song_pointpillar_car/thesis_pp_car/ckpt/checkpoint_epoch_80.pth
```

等现有GPU任务全部结束，再追加 `--execute` 执行。

对改进模型必须同时指定匹配配置：

```bash
python tools/benchmark_detection.py --model pointpillars --checkpoint external/OpenPCDet/output/custom_models/song_pointpillar_center15/center15_seed666/ckpt/checkpoint_epoch_80.pth --model-config external/OpenPCDet/tools/cfgs/custom_models/song_pointpillar_center15.yaml --execute
```

YOLO需先完成训练，并在Ultralytics 8.3.0的独立song-yolo环境中运行：

```bash
python tools/benchmark_detection.py --model yolo --checkpoint outputs/yolo/yolov8n_car_seed666/weights/last.pt --execute
```

其适配器使用版本相关的DetectionPredictor preprocess/inference/postprocess阶段，因此严格检查版本；本次 GPU 实测已验证该版本下的完整执行路径。

## 结果

输出目录 `outputs/benchmarks/模型_时间戳/`：

- report.json：状态、条件、输入帧列表、有效模型配置与结果。
- measurements.csv：逐次阶段耗时、检测数量及显存。
- report.md：均值、中位数、P95、串行FPS和峰值已分配显存。

只有status=complete才视为完整测速。工具拒绝覆盖已有目录。记录sample_ids、split_sha256、GPU、精度、预热和重复次数，跨模型对比前逐项核对。没有运行的模型不填造数据。

## 新增：两个模型一键测速与比较

完成训练、显卡空闲后，在普通桌面终端执行：

```bash
bash /home/sti/桌面/Song/scripts/benchmark_models.sh
```

脚本按顺序切换song与song-yolo环境，分别加载原PointPillars第80轮归档配置/权重及YOLOv8n last.pt。默认两边同100帧、预热10次、重复3遍、batch1 FP32。输出 `outputs/benchmark_comparison/时间戳/` 下各模型逐帧记录和comparison.md。比较程序拒绝不一致的GPU、版本、帧列表、精度、计时设置和未完成报告。

`bash scripts/benchmark_models.sh --dry-run` 已在两个实际环境运行通过，3项测速循环/比较检查通过，脚本语法检查通过。随后用户在普通桌面终端完成了 GPU 测速，结果见本文当前状态及完整对比报告。

核查Ultralytics 8.3.0发现其pre_transform不读取rect=False，因此测速适配器显式覆盖letterbox为auto=False，确保实际输入640×640。此路径已通过本次 GPU 实测，且与标准评价可能使用的自动矩形输入不同，不能拿验证日志Speed当相同设置结果。
