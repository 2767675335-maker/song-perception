#!/usr/bin/env bash
set -euo pipefail
PROJECT_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$PROJECT_ROOT"
python tools/check_training_environment.py
python scripts/train_three_class.py pointpillars
python tools/setup_openpcdet.py
python scripts/train_pointpillars.py --dry-run
python scripts/eval_pointpillars.py --dry-run
