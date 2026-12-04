# Windows RTX 3050 6GB 三类别重训

使用 WSL2 Ubuntu 22.04。两项实验共用原来的 KITTI 行驶序列划分，训练 5,277 帧，验证 1,218 帧，留出 986 帧。用验证集选模型、输入尺寸和检查点，选定后各任务只做一次留出集评估。以下 AP 均以百分点为单位。

| 旧版验证结果 | 汽车 | 行人 | 骑行者 |
| --- | ---: | ---: | ---: |
| PointPillars 第 80 轮，KITTI Moderate 3D AP_R40 | 76.74 | 33.14 | 70.57 |
| YOLOv8n 最佳权重，Ultralytics AP50 | 85.7 | 61.6 | 57.7 |

## 解压和准备

把训练包和同名 `.sha256` 文件放到 Windows 的同一传输目录（下文记为 `<transfer_dir>`，WSL 对应路径记为 `<wsl_transfer_dir>`）。U 盘或移动硬盘用 NTFS 或 exFAT。Windows 安装 NVIDIA 驱动，WSL 使用该驱动提供的 GPU 接口。安装或更新 Ubuntu 的 PowerShell 命令为 `wsl --install -d Ubuntu-22.04` 和 `wsl --update`。

在 WSL 的 Ubuntu 终端执行以下命令。解压位置应有约 20 GiB 数据空间，另外为环境、权重与日志留空间。

```bash
cd <wsl_transfer_dir>
sha256sum -c Song-WSL2-Three-Class-Retraining.tar.sha256
mkdir -p "$HOME/song-retraining"
tar -xf Song-WSL2-Three-Class-Retraining.tar -C "$HOME/song-retraining"
cd "$HOME/song-retraining/Song"
python3 tools/verify_training_bundle.py
nvidia-smi
```

如果需要新建依赖环境，在 Song 根目录执行下面的命令。若两套既有环境已可用，直接激活 `song` 并执行最后一行。安装与下载预训练权重需要联网。

```bash
sudo apt-get update
sudo apt-get install -y build-essential python3-dev git curl ca-certificates libgl1 libglib2.0-0 libopenblas-dev
bash scripts/setup_wsl.sh
source scripts/activate_song.sh
bash scripts/setup_yolo.sh
python tools/wsl_three_class_retraining.py prepare
```

准备脚本校验划分和训练增强点云，生成当前 WSL 路径的配置。三个划分的文件清单都已随包复制。训练与验证可直接使用，留出的二维标签转换在最终评估时单独启用。

## PointPillars 80 轮

主实验采用 batch 4，显存不足时采用 batch 2。学习率按 batch 做线性缩放。基线的 OneCycle 峰值学习率为 0.001，batch 4 用 0.004，batch 2 用 0.002。两种配置从头训练 80 轮，沿用原网络、锚框、体素、数据增强、FP32 和 seed 666。每个 epoch 的优化步数随 batch 自动变化。

```bash
cd "$HOME/song-retraining/Song"
source scripts/activate_song.sh
cd external/OpenPCDet/tools
batch=4
cfg="cfgs/custom_models/song_retrain_pointpillars_batch${batch}.yaml"
run="retrain_seed666"
python train.py --cfg_file "$cfg" --extra_tag "$run" \
  --workers 0 --epochs 80 --fix_random_seed --ckpt_save_interval 5 --wo_gpu_stat
```

看到 CUDA out of memory 时，用 `batch=2` 重新执行从 `cfg=` 起的三行。batch 2 有独立配置和输出目录，自第 1 轮训练。若同一 batch 意外中断，用相同命令和同一输出目录，OpenPCDet 自动尝试恢复最近的检查点。训练结束时会自动用验证集评估第 80 轮。也可按下面的命令以 batch 1 单独评估，尤其适用于训练权重已写出、自动验证时显存不足的情况。

```bash
checkpoint="../output/custom_models/song_retrain_pointpillars_batch${batch}/$run/ckpt/checkpoint_epoch_80.pth"
python test.py --cfg_file "$cfg" --extra_tag "$run" --ckpt "$checkpoint" \
  --batch_size 1 --workers 0 --eval_tag wsl_val
```

读 `Car AP_R40`、`Pedestrian AP_R40`、`Cyclist AP_R40` 各自的 `3d AP` 行，第二列为 Moderate。汽车 IoU 为 0.70，行人和骑行者为 0.50。日志在 `external/OpenPCDet/output/custom_models/song_retrain_pointpillars_batch4/retrain_seed666/eval/epoch_80/val/wsl_val/`，batch 2 对应目录名里的 `batch2`。

选定 batch 后，以同一个检查点做一次留出评估。下面的覆盖参数只对这次评估生效。

```bash
python test.py --cfg_file "$cfg" --extra_tag "$run" --ckpt "$checkpoint" \
  --batch_size 1 --workers 0 --eval_tag wsl_final_holdout \
  --set DATA_CONFIG.DATA_SPLIT.test holdout DATA_CONFIG.INFO_PATH.test kitti_infos_holdout.pkl
```

如果验证集的行人 3D AP_R40 至少达到 33.64%，再检查汽车和骑行者是否回退。后续可将行人长度损失、较小 pillar 分开做单变量对照。PointRCNN 备选配置在 `external/OpenPCDet/tools/cfgs/kitti_models/pointrcnn.yaml`。

## YOLOv8s 768，再做独立对照

先做同分辨率的模型大小对照。用同一划分、80 轮、768、batch 4、FP32 和 seed 666。包里已有 YOLOv8n 的旧最佳权重。先在 WSL 下载 YOLOv8s 的官方 COCO 预训练权重。

```bash
cd "$HOME/song-retraining/Song"
source scripts/activate_song.sh
source scripts/activate_yolo.sh
curl -fL --retry 3 https://github.com/ultralytics/assets/releases/download/v8.3.0/yolov8s.pt \
  -o checkpoints/yolo_pretrained/yolov8s.pt
python tools/wsl_three_class_retraining.py yolo-train --model s --imgsz 768 --batch 4
```

用同一评估命令重算两组最佳权重的三类 AP50 和 AP50–95。评估 batch 固定为 1。第一行评估原 n，第二行评估新 s。

```bash
yolo_dir=outputs/three_class/yolo
python tools/wsl_three_class_retraining.py yolo-eval --imgsz 768 --weights "$yolo_dir/yolov8n_3class_drive_seed666/weights/best.pt" --output "$yolo_dir/v8n_768_val.json"
python tools/wsl_three_class_retraining.py yolo-eval --imgsz 768 --weights "$yolo_dir/yolov8s_i768_b4_seed666/weights/best.pt" --output "$yolo_dir/v8s_768_val.json"
```

如果 v8s 的 batch 4 显存不足，用同一 batch 2 训练 n 和 s，再比较模型大小。两组保持 FP32，各自使用 `b2` 的输出目录。

```bash
python tools/wsl_three_class_retraining.py yolo-train --model n --imgsz 768 --batch 2
python tools/wsl_three_class_retraining.py yolo-train --model s --imgsz 768 --batch 2
```

需要测试 1024 时，固定已经选定的模型和 batch，再单独提高分辨率。以下以 s 和 batch 2 为例。若 1024 还需降 batch，补跑同 batch 的 768 对照。需要试 v8m 时，在 WSL 下载同一发行版的 `yolov8m.pt`，保持当前的分辨率与 batch 后将 `--model` 改为 `m`。

```bash
python tools/wsl_three_class_retraining.py yolo-train --model s --imgsz 1024 --batch 2
python tools/wsl_three_class_retraining.py yolo-eval --imgsz 1024 --weights "$yolo_dir/yolov8s_i1024_b2_seed666/weights/best.pt" --output "$yolo_dir/v8s_1024_val.json"
```

最终选定权重和输入尺寸后，才准备留出标签并执行一次留出评估。以下以 s、768、batch 4 获选为例。

```bash
python tools/wsl_three_class_retraining.py prepare --holdout
python tools/wsl_three_class_retraining.py yolo-eval --split test --imgsz 768 --weights "$yolo_dir/yolov8s_i768_b4_seed666/weights/best.pt" --output "$yolo_dir/final_holdout.json"
```

正式演示要求主指标至少提升 0.5 个百分点，并检查三类结果。完成单模型比较和最终留出评估后，再基于选定模型重新生成融合输入。
