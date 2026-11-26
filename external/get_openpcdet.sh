#!/usr/bin/env bash
set -euo pipefail

PROJECT_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
TARGET_DIR="$PROJECT_ROOT/external/OpenPCDet"
REPO_URL="https://github.com/open-mmlab/OpenPCDet.git"

if [ -d "$TARGET_DIR/.git" ]; then
  echo "[exists] $TARGET_DIR"
  echo "[next] cd $PROJECT_ROOT && python tools/setup_openpcdet.py"
  exit 0
fi

mkdir -p "$PROJECT_ROOT/external"

echo "[clone] $REPO_URL -> $TARGET_DIR"
git clone "$REPO_URL" "$TARGET_DIR"

echo "[next] cd $PROJECT_ROOT && python tools/setup_openpcdet.py"
echo "[next] cd $TARGET_DIR && python -m pcdet.datasets.kitti.kitti_dataset create_kitti_infos $TARGET_DIR/tools/cfgs/dataset_configs/song_kitti_dataset.yaml"
