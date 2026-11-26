#!/usr/bin/env bash
set -euo pipefail
SONG_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$SONG_ROOT"
source scripts/activate_song.sh
python -u scripts/run_localization_experiment.py "$@"
