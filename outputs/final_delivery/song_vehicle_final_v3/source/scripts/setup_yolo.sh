#!/usr/bin/env bash
set -euo pipefail
SONG_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$SONG_ROOT"
if command -v conda >/dev/null 2>&1; then
  source "$(conda info --base)/etc/profile.d/conda.sh"
else
  source "$HOME/miniconda3/etc/profile.d/conda.sh"
fi
if ! conda env list --json | python -c 'import json,sys; from pathlib import Path; sys.exit(not any(Path(p).name=="song-yolo" for p in json.load(sys.stdin)["envs"]))'; then
  conda create -n song-yolo --override-channels -c conda-forge python=3.10 pip -y
fi
conda activate song-yolo
# 显式确认安装目标，避免向正在训练的环境安装依赖。
python -c 'import sys; from pathlib import Path; assert Path(sys.prefix).name=="song-yolo",sys.prefix'
python -m pip install --progress-bar on --timeout 60 --retries 3 torch==2.5.1 torchvision==0.20.1 --index-url https://download.pytorch.org/whl/cu124
python -m pip install --progress-bar on --timeout 60 --retries 3 --index-url https://pypi.org/simple -r requirements-yolo.txt
python tools/prepare_yolo_weights.py
python tools/check_yolo_environment.py --load-model
