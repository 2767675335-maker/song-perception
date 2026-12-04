# Windows 11 + RTX 3050 6GB 训练指南

本项目使用 WSL2 Ubuntu 22.04，在 Windows 电脑上运行 Linux CUDA 训练。
已按 RTX 3050 6GB 设置 batch size=1、workers=2、epochs=80、初始学习率=0.001。
这是一组保守的启动参数；训练速度和实际峰值显存需在目标电脑的小样本试跑中确认。

## 1. 复制哪些文件

复制桌面的两个文件到 Windows 的同一传输目录（下文记为 `<transfer_dir>`）：

- `Song-Windows-Training.tar`（包括源代码、OpenPCDet 源码、7481 帧 KITTI 真实文件）
- `Song-Windows-Training.tar.sha256`（整个训练包的校验值）

训练包内没有指向原 Linux 电脑的软链接，也没有演示实验结果。
无需另行下载 KITTI 或克隆 OpenPCDet。环境依赖仍需联网下载，不能离线安装。
请不要只复制原 Song 文件夹：其中的数据目前仍是链接。
训练包是大文件，U 盘/移动硬盘应使用 NTFS 或 exFAT，FAT32 无法容纳。
建议目标磁盘预留至少 70GB 可用空间，包含训练包、解压数据、WSL 和环境；保留更多空间用于权重和日志。

## 2. 准备 Windows 和 WSL2

1. 安装或更新 Windows 的 NVIDIA 显卡驱动，重启电脑。
2. 在 BIOS 中开启 CPU 虚拟化（若 WSL 提示需要）。
3. 以管理员身份打开 PowerShell：

```powershell
wsl --install -d Ubuntu-22.04
wsl --update
```

按提示重启，首次打开 Ubuntu 22.04 时创建 Linux 用户名和密码。
若已安装 Ubuntu，确认版本为 22.04 并使用 WSL2：

```powershell
wsl --list --verbose
wsl --set-version Ubuntu-22.04 2
```

显卡驱动装在 Windows 一侧。WSL 内不要安装 Linux NVIDIA 显卡驱动；脚本只安装 CUDA 开发工具。

## 3. 校验和解压（以下均在 Ubuntu 终端运行）

假设训练包放在传输目录 `<transfer_dir>`（在 WSL 中进入对应挂载路径）：

```bash
cd <wsl_transfer_dir>
sha256sum -c Song-Windows-Training.tar.sha256
# 应显示 OK；若失败请重新复制。
mkdir -p "$HOME/song-training"
tar -xf Song-Windows-Training.tar -C "$HOME/song-training"
cd "$HOME/song-training/Song"
python3 tools/verify_training_bundle.py
```

推荐解压到 WSL 的 Linux 文件系统（如上），避免直接在 Windows 挂载盘上训练。
脚本与程序只使用迁移后的目录，不依赖原电脑的用户名或路径。
`verify_training_bundle.py` 会逐文件校验，建议在修改代码前运行。

## 4. 安装训练环境

在同一个 Ubuntu 终端、Song 目录运行：

```bash
sudo apt-get update
sudo apt-get install -y build-essential python3-dev git curl ca-certificates libgl1 libglib2.0-0 libopenblas-dev
nvidia-smi
bash scripts/setup_wsl.sh
```

脚本将使用已有 Conda，或安装 Miniforge 到 `~/miniforge3`；创建 `song` 环境。
环境基线：Python 3.10、PyTorch 2.5.1 / torchvision 0.20.1（CUDA 12.4）、
CUDA Toolkit 12.4.1、NumPy 1.26.4、spconv-cu120 2.3.6。
spconv-cu120 是 CUDA 12 系列构建，可与该 PyTorch CUDA 12.4 组合使用。
脚本会编译 OpenPCDet CUDA 扩展，并实际运行一次 GPU IoU 算子检查。
安装需要网络，编译时间取决于电脑性能，默认最多用两个编译进程。
若下载/编译失败，解决错误后可重新运行脚本。

安装成功后，每次新开 Ubuntu 终端都执行：

```bash
cd "$HOME/song-training/Song"
source scripts/activate_song.sh
```

## 5. 生成本机数据索引与采样数据库

```bash
bash scripts/prepare_training.sh
```

脚本检查环境与 train/val 数据，生成本机配置和链接，重新生成 infos 和采样数据库，
并准备 16 帧训练、8 帧验证的小样本配置。此过程可能需要数分钟以上。
迁移包不携带原电脑生成的 pickle 或 CUDA 二进制，以避免路径、NumPy 和平台差异。
原始 train/val 划分保持不变：5984 / 1497，无交叉；没有独立测试集。

## 6. 先小样本试跑

```bash
python scripts/train_pointpillars.py --smoke --execute
```

预期完成 1 个 epoch、生成权重并执行小样本验证。小样本指标仅用于确认流程运行。
输出位于：

```text
external/OpenPCDet/output/custom_models/song_pointpillar_smoke/thesis_pp_car_smoke/
```

试跑目录与正式实验独立。若 CUDA out of memory，先关闭占用 GPU 的应用，保持 batch size=1。
若宿主机内存不足或加载进程退出，使用 `--workers 0` 重试。

## 7. 正式训练与恢复

```bash
python scripts/train_pointpillars.py --execute
```

默认完整训练 80 个 epoch，每 5 个 epoch 保存一次权重。
先测试完整数据的单 epoch 可使用（这会写入正式实验目录）：

```bash
python scripts/train_pointpillars.py --epochs 1 --execute
```

正式输出：

```text
external/OpenPCDet/output/custom_models/song_pointpillar_car/thesis_pp_car/
├── ckpt/
├── tensorboard/
├── train_*.log
└── eval/
```

训练日志会打印速度与显存情况。3050 的训练耗时应以实际迭代速度估算。
中断后恢复示例（替换为实际存在的文件）：

```bash
python scripts/train_pointpillars.py --resume external/OpenPCDet/output/custom_models/song_pointpillar_car/thesis_pp_car/ckpt/checkpoint_epoch_5.pth --execute
```

OpenPCDet 也可能自动恢复同一实验目录的已有权重。若要从零重新开始，请先把完整实验输出目录改名保存。
不要用小样本权重恢复正式基线实验。
调整默认参数请编辑 `configs/train/pointpillars_train.yaml`；正式训练会重新生成桥接模型配置。
命令行也可设置 `--batch-size`、`--workers`、`--epochs`。

## 8. 评估和保存结果

```bash
python scripts/eval_pointpillars.py --execute
```

自动选择正式实验目录中 epoch 编号最大的权重，在 val 集评估并保存预测文件。
指定权重：

```bash
python scripts/eval_pointpillars.py --checkpoint external/OpenPCDet/output/custom_models/song_pointpillar_car/thesis_pp_car/ckpt/checkpoint_epoch_80.pth --execute
```

记录 KITTI 的 Car 3D / BEV AP_R40，区分 Easy、Moderate、Hard 和 IoU 阈值，
不要把演示数值或小样本 AP 当作正式实验结果。当前划分为固定随机 80/20，
与常用 KITTI 3712/3769 划分不同，引用论文结果对比时需要明确这一差异。

可导出辅助论文材料：

```bash
python tools/export_all_thesis_materials.py --log-dir external/OpenPCDet/output --image-dir outputs
```

表格模板仍需按真实评估日志填写，不会自动构成可信的论文实验结论。
建议备份整个正式输出目录和 `outputs/environment-wsl-freeze.txt`。
在资源管理器中输入 `\\wsl$` 可访问 Ubuntu 中的文件。

## 9. 常见问题

- `nvidia-smi` 失败：先在 Windows 检查 NVIDIA 驱动，执行 `wsl --update` 和 `wsl --shutdown` 后重开 Ubuntu。
- `torch.cuda.is_available() = False`：确认已 `source scripts/activate_song.sh`，并使用脚本安装的 PyTorch。
- CUDA / nvcc 找不到：重新 source 激活脚本；`nvcc --version` 应为 12.4。
- 编译进程被终止：使用 `MAX_JOBS=1 bash scripts/setup_wsl.sh` 降低内存占用。
- 导入 CUDA 扩展报错：在已激活环境中重新运行安装脚本，并保留完整错误输出。
- infos / 数据库缺失：重新运行 `bash scripts/prepare_training.sh`。
- 权重不存在：必须先完成训练，评估时也可用 `--checkpoint` 指定已有权重。

## 验证边界

迁移前可验证脚本语法、配置、数据配套文件、打包真实文件与校验清单。
本机 CUDA 环境无法运行该训练栈，因此未宣称完成目标机依赖安装、CUDA 编译或实际训练；
这些由目标电脑的环境检查和小样本试跑完成验证。
