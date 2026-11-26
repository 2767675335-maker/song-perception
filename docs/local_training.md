# 当前 Ubuntu 电脑训练

检查到的硬件：GTX 1060 6GB，系统Ubuntu 20.04，约16GB内存。
默认训练采用batch size=1、workers=0以减少显存和内存压力；实际可用性以试跑结果为准。
本机方案复用单独的song环境，使用支持Pascal架构的PyTorch 2.5.1 CUDA 12.4，避免现有base环境的Python 3.13 / PyTorch CUDA 13组合。

在桌面的普通终端执行：

```bash
bash /home/sti/桌面/Song/scripts/train_this_pc.sh
```

脚本按顺序检查GPU、准备song环境、编译CUDA算子、检查环境、生成数据索引、跑独立小样本、跑完整80epoch基线及评估。
需要网络。首次安装可能耗时较长。首次环境准备前，若缺少Ubuntu系统开发依赖，参考windows_training.md中的apt命令；本机无需安装WSL或更换操作系统。

每次启动的控制台日志保存到outputs/local_launch/日期时间/console.log。
正式结果仍保存到external/OpenPCDet/output/custom_models/song_pointpillar_car/thesis_pp_car/。
正式目录中已有权重时，OpenPCDet可能自动恢复；脚本不会删除现有实验。

## 已完成的本机训练

2026年11月13日17:57至11月15日04:56，已在本机GTX 1060 6GB完成80轮训练，随后独立评估完成。权重位于正式目录的 `ckpt/checkpoint_epoch_80.pth`。
Car / 3D IoU=0.7 / AP_R40：Easy 96.2541%、Moderate 88.5647%、Hard 85.7122%。使用随机80/20帧划分，不能直接与常用KITTI划分的公开成绩比较。

当前代理会话无法访问GPU，不代表此前训练失败或宿主机驱动损坏。已经训练完成时，请参考 [车辆检测使用说明](vehicle_detection.md) 运行推理或独立评估，无需再次执行完整安装训练入口。

## conda-forge 下载反复 ConnectionResetError

在原终端先Ctrl+C停止下载，再运行以下独立镜像入口，不要同时开两个安装进程：

```bash
bash /home/sti/桌面/Song/scripts/train_this_pc_mirror.sh
```

该入口使用清华conda-forge和PyPI镜像，保留官方NVIDIA CUDA与PyTorch CUDA12.4源，增加下载超时与重试次数。只影响本次进程，不写入全局Conda/pip配置，不删除环境与下载缓存。
镜像联网与完整安装尚需普通终端实测。CUDA/PyTorch仍需要能访问其官方下载源。
修改来源可用SONG_CONDA_FORGE_CHANNEL、SONG_CUDA_CHANNEL、SONG_PIP_INDEX_URL、SONG_TORCH_INDEX_URL环境变量。不要关闭TLS验证来处理网络错误。

## 完整CUDA Toolkit下载过大或分析工具下载失败

完整Toolkit会包含Nsight、静态库等。本项目新增最小开发工具入口：

```bash
bash /home/sti/桌面/Song/scripts/train_this_pc_minimal.sh
```

先在原安装终端按Ctrl+C退出，避免两个Conda进程同时修改song环境。
该方案保留song环境及包缓存，仅安装CUDA12.4的nvcc、cudart开发文件、driver开发文件与CCCL。
数学运行库及其头文件由PyTorch的NVIDIA依赖轮子提供，安装脚本会设置头文件路径并检查编译所需文件。
不安装完整Toolkit元包、Nsight及静态数学库。CUDA和PyTorch仍使用官方源，不能保证网络重置问题消失；只是减少不需要的下载。
已进行脚本语法与依赖选择检查；完整安装和CUDA编译需要宿主机继续执行验证。

## spconv版本修正

根据安装源实际返回的兼容版本列表，将requirements-train.txt中的spconv-cu120从不存在于当前源的2.3.8改为2.3.6。PyTorch 2.5.1+cu124和torchvision 0.20.1+cu124已安装完成，无需重新下载。完整GPU运行仍须安装依赖并编译算子后验证。旧训练归档中的依赖文件未随本次修改更新。
