# 环境安装

Windows 11 / RTX 3050 6GB 请使用 [完整训练指南](windows_training.md)。
基础工具依赖在 `requirements.txt`，训练依赖在 `requirements-train.txt`。
训练环境通过 `bash scripts/setup_wsl.sh` 安装，并检查 GPU 与编译算子。
不要在 Windows 原生 Python 中安装本项目训练环境。
