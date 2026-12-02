#!/usr/bin/env bash
# 仅在独立YOLO环境激活，不修改song环境。
if command -v conda >/dev/null 2>&1; then
  source "$(conda info --base)/etc/profile.d/conda.sh"
else
  source "$HOME/miniconda3/etc/profile.d/conda.sh"
fi
conda activate song-yolo
