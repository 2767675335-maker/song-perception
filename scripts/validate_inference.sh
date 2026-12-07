#!/usr/bin/env bash
# Eight validation frames, FOV parity, fresh inference and saved-result comparison.
set -euo pipefail
SONG_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$SONG_ROOT"
source scripts/activate_song.sh
python - <<'PY'
from pathlib import Path
import subprocess
import sys
import tempfile
import time
import torch
from src.utils.detection_defaults import DATA

root = Path.cwd()
if not torch.cuda.is_available():
    raise SystemExit('CUDA不可用，请在可访问GPU的普通终端执行；未启动推理。')
data = DATA
ids = (data / 'ImageSets/val.txt').read_text().split()
selected = [ids[i*(len(ids)-1)//7] for i in range(8)]
output = root / 'outputs/inference_acceptance' / time.strftime('%Y%m%d-%H%M%S')
with tempfile.TemporaryDirectory(prefix='song_acceptance_') as temporary:
    folder = Path(temporary)
    for sample in selected:
        (folder / f'{sample}.bin').symlink_to(data / 'training/velodyne' / f'{sample}.bin')
    command = [sys.executable, 'scripts/predict_pointcloud.py', '--input', str(folder),
               '--kitti-training-dir', str(data / 'training'), '--output', str(output),
               '--score-thresh', '0.5']
    subprocess.run(command + ['--dry-run'], check=True)
    subprocess.run(command, check=True)
    subprocess.run([sys.executable, 'tools/verify_inference.py', '--predictions', str(output)], check=True)
print('验收结果:', output / 'verification.json')
PY
