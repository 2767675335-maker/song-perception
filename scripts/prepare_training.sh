#!/usr/bin/env bash
set -euo pipefail
PROJECT_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$PROJECT_ROOT"
python tools/check_training_environment.py
python tools/check_kitti_dataset.py --split train
python tools/check_kitti_dataset.py --split val
python tools/setup_openpcdet.py
# Rebuild on this machine: pickles generated with a different NumPy may not load.
(cd external/OpenPCDet && python -m pcdet.datasets.kitti.kitti_dataset create_kitti_infos tools/cfgs/dataset_configs/song_kitti_dataset.yaml)
python tools/prepare_smoke_test.py
python scripts/train_pointpillars.py --dry-run
python scripts/eval_pointpillars.py --dry-run
