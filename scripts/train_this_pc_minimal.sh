#!/usr/bin/env bash
# Native Ubuntu entry point, intended for the host terminal with GPU/network access.
set -euo pipefail
PROJECT_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$PROJECT_ROOT"
RUN_DIR="$PROJECT_ROOT/outputs/local_launch_minimal/$(date +%Y%m%d-%H%M%S)"
mkdir -p "$RUN_DIR"
exec > >(tee -a "$RUN_DIR/console.log") 2>&1
trap 'code=$?; if ((code)); then echo "[failed] exit=$code; 日志：$RUN_DIR/console.log"; fi' EXIT
printf '[project] %s\n[log] %s\n' "$PROJECT_ROOT" "$RUN_DIR/console.log"
if [[ "$(uname -s)" != Linux ]]; then
  echo '请在本机 Ubuntu 终端运行。'; exit 1
fi
if ! command -v nvidia-smi >/dev/null || ! nvidia-smi; then
  echo '当前终端无法访问 NVIDIA GPU，训练尚未启动。'
  echo '如果在受限执行环境中运行，请在桌面的普通终端重试。'
  echo '若普通终端同样失败，需要先诊断宿主机驱动；本脚本不会自动更换驱动。'
  exit 1
fi
# Use a separate environment; do not alter the base Python/PyTorch installation.
if command -v conda >/dev/null 2>&1; then
  source "$(conda info --base)/etc/profile.d/conda.sh"
elif [[ -f "$HOME/miniconda3/etc/profile.d/conda.sh" ]]; then
  source "$HOME/miniconda3/etc/profile.d/conda.sh"
elif [[ -f "$HOME/miniforge3/etc/profile.d/conda.sh" ]]; then
  source "$HOME/miniforge3/etc/profile.d/conda.sh"
fi
export MAX_JOBS="${MAX_JOBS:-1}"
export OMP_NUM_THREADS="${OMP_NUM_THREADS:-2}"
export OPENBLAS_NUM_THREADS="${OPENBLAS_NUM_THREADS:-1}"
READY=false
if command -v conda >/dev/null 2>&1 && conda run -n song python --version >/dev/null 2>&1; then
  source scripts/activate_song.sh
  if python tools/check_training_environment.py; then READY=true; fi
fi
if [[ "$READY" != true ]]; then
  echo '[setup] 准备 song 环境（Python 3.10 / PyTorch CUDA 12.4，支持本机 GTX 1060 的旧架构）'
  echo '[setup] 需要联网下载依赖和编译工具，编译并行数为1。'
  if ! command -v gcc >/dev/null || ! command -v curl >/dev/null; then
    echo '缺少系统工具，请在普通终端安装：'
    echo 'sudo apt-get update'
    echo 'sudo apt-get install -y build-essential python3-dev git curl ca-certificates libgl1 libglib2.0-0 libopenblas-dev'
    exit 1
  fi
  bash scripts/setup_linux_minimal.sh
  source scripts/activate_song.sh
fi
python tools/check_training_environment.py
python -m pip freeze > "$RUN_DIR/environment-freeze.txt"
nvidia-smi > "$RUN_DIR/nvidia-smi.txt"
cp configs/train/pointpillars_train.yaml "$RUN_DIR/train-config.yaml"
cp data/processed/kitti_three_class_seed666/configs/dataset.yaml "$RUN_DIR/dataset-config.yaml"
echo '[prepare] 核对三类别数据、划分和采样数据库'
bash scripts/prepare_training.sh
echo '[smoke] 16帧/8帧，1 epoch，独立试跑输出目录'
python scripts/train_pointpillars.py --smoke --batch-size 1 --workers 0 --execute
echo '[train] 三类别重训，batch size=1，workers=0，80 epochs；已有输出需显式指定续训'
python scripts/train_pointpillars.py --batch-size 1 --workers 0 --execute
echo '[eval] 使用正式实验最新 epoch 权重进行 val 集评估'
python scripts/eval_pointpillars.py --train-tag three_class_retrain --workers 0 --execute
echo '[done] 训练和评估完成；请保留本日志、权重与配置。'
