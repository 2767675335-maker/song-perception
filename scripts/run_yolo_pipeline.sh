#!/usr/bin/env bash
set -euo pipefail
SONG_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$SONG_ROOT"
source scripts/activate_yolo.sh
python -u scripts/run_yolo_pipeline.py "$@"
