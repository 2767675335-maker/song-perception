#!/usr/bin/env bash
set -euo pipefail
project_dir="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)"
road_python="${ROAD_PYTHON:-/home/sti/miniconda3/envs/song-yolo/bin/python}"
if [[ ! -x "$road_python" ]]; then
  echo "请设置 ROAD_PYTHON 为安装了 PyTorch、OpenCV、NumPy 的 Python 路径。" >&2
  exit 1
fi
exec "$road_python" "$project_dir/tools/train_road_pilot.py" \
  --mode pilot-fit --device auto --epochs 20 --width 480 --execute "$@"
