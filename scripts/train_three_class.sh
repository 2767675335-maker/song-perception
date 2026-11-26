#!/usr/bin/env bash
set -euo pipefail
SONG_PROJECT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
SONG_CONDA_BIN="$(command -v conda || true)"
if [[ -z "$SONG_CONDA_BIN" ]]; then SONG_CONDA_BIN="/home/sti/miniconda3/bin/conda"; fi
exec "$SONG_CONDA_BIN" run --no-capture-output -n song python "$SONG_PROJECT_DIR/scripts/train_three_class.py" all --execute
