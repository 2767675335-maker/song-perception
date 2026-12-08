#!/usr/bin/env bash
set -euo pipefail

cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.."
python=/home/sti/miniconda3/envs/song/bin/python
data_root="$PWD/data/processed/kitti_three_class_seed666"
upgrade="$PWD/outputs/three_class/upgrade_v2"
old_cache="$upgrade/u1_uint8_labels"
seg_weights="$upgrade/weights/yolov8s-seg.pt"
checkpoint="$upgrade/u1_pointpainting_pp012_bs2_amp_seed666/ckpt/checkpoint_epoch_80.pth"

if [[ $# -gt 1 || ( $# -eq 1 && $1 != --check ) ]]; then
    echo "Usage: bash $0 [--check]" >&2
    exit 2
fi

"$python" -B - "$data_root" "$old_cache" "$seg_weights" "$checkpoint" <<'PY'
import importlib.metadata
import pickle
import sys
from pathlib import Path

data, cache, segmentation_weights, checkpoint = map(Path, sys.argv[1:])
version = importlib.metadata.version('ultralytics')
if version != '8.4.216':
    raise SystemExit(f'This comparison requires Ultralytics 8.4.216. Found {version}.')
for weights in (segmentation_weights, checkpoint):
    if not weights.is_file() or weights.stat().st_size == 0:
        raise SystemExit(f'Missing weights {weights}')
ids = (data / 'ImageSets/val.txt').read_text().split()
with (data / 'kitti_infos_val.pkl').open('rb') as stream:
    info_ids = [info['point_cloud']['lidar_idx'] for info in pickle.load(stream)]
if len(set(ids)) != 1218 or ids != info_ids:
    raise SystemExit('Validation frame list or metadata differs from the 1,218-frame split.')
for frame in ids:
    cloud = data / 'training/velodyne' / f'{frame}.bin'
    labels = cache / 'velodyne_u8' / f'{frame}.u8'
    if not labels.is_file() or labels.stat().st_size * 16 != cloud.stat().st_size:
        raise SystemExit(f'Old cache has missing or misaligned labels for {frame}.')
    for folder, suffix in (('image_2', 'png'), ('calib', 'txt')):
        source = data / 'training' / folder / f'{frame}.{suffix}'
        if not source.is_file():
            raise SystemExit(f'Missing validation input {source}')
print(f'[inputs] Ultralytics {version}, {len(ids)} validation frames, aligned old cache')
PY

if [[ ${1:-} == --check ]]; then
    exit 0
fi

"$python" -B - <<'PY'
import torch

if not torch.cuda.is_available():
    raise SystemExit('CUDA is unavailable. Run this script in the Linux terminal with GPU access.')
print(f'[cuda] {torch.cuda.get_device_name(0)} / PyTorch {torch.__version__}')
PY

out=$(mktemp -d "$upgrade/u1_painting_84216_val.XXXXXXXX")
echo "[output] $out"
export YOLO_CONFIG_DIR="$out/ultralytics"
export NUMBA_CACHE_DIR="$out/numba_cache"

sha256sum "$seg_weights" "$checkpoint" "configs/planb_pointpillar_012.yaml" \
    "$data_root/ImageSets/val.txt" "$data_root/kitti_infos_val.pkl" > "$out/inputs.sha256"

"$python" -B tools/prepare_pointpainting_labels.py --val-only --data-root "$data_root" \
    --out-root "$out/new_cache" --manifest "$out/cache_manifest.json" \
    --seg-weights "$seg_weights" --device 0 --imgsz 1024 --conf 0.15 \
    2>&1 | tee "$out/cache.log"

"$python" -B tools/evaluate_u1_val_fusion.py --stage pure-val --data-root "$data_root" \
    --u8-root "$old_cache" --ckpt "$checkpoint" --out-dir "$out/old" \
    2>&1 | tee "$out/old_cache_eval.log"
"$python" -B tools/evaluate_u1_val_fusion.py --stage pure-val --data-root "$data_root" \
    --u8-root "$out/new_cache" --ckpt "$checkpoint" --out-dir "$out/new" \
    2>&1 | tee "$out/new_cache_eval.log"

"$python" -B - "$out" "$upgrade" "$data_root" "$old_cache" <<'PY'
import json
import sys
from pathlib import Path

import numpy as np

out, upgrade, data, old_cache = map(Path, sys.argv[1:])

def metrics(path):
    return json.loads(path.read_text(encoding='utf-8'))['u1_pure_val']

references = {
    'linux_legacy': upgrade / 'u1_val_fusion_yolo11m_1024/s1_car_cyc.json',
    'windows': upgrade / 'u1_val_fusion_yolov8s_1024/s1_car_cyc.json',
}
results = {name: metrics(path) for name, path in references.items()}
results['linux_old'] = metrics(out / 'old/u1_pure_val.json')
results['linux_new'] = metrics(out / 'new/u1_pure_val.json')
keys = ('Car_3d', 'Ped_3d', 'Cyc_3d', 'mAP_3d')

ids = (data / 'ImageSets/val.txt').read_text().split()
changed_frames = changed_points = total_points = 0
for frame in ids:
    old = np.fromfile(old_cache / 'velodyne_u8' / f'{frame}.u8', dtype=np.uint8)
    new = np.fromfile(out / 'new_cache/velodyne_u8' / f'{frame}.u8', dtype=np.uint8)
    if old.shape != new.shape or np.any(new > 3):
        raise SystemExit(f'New labels failed validation for frame {frame}')
    differences = int(np.count_nonzero(old != new))
    changed_frames += int(differences > 0)
    changed_points += differences
    total_points += len(old)

summary = {
    'split': 'val', 'frames': len(ids), 'metrics': results,
    'new_minus_old_pp': {key: round(results['linux_new'][key] - results['linux_old'][key], 4) for key in keys},
    'new_minus_windows_pp': {key: round(results['linux_new'][key] - results['windows'][key], 4) for key in keys},
    'old_minus_linux_legacy_pp': {key: round(results['linux_old'][key] - results['linux_legacy'][key], 4) for key in keys},
    'changed_frames': changed_frames, 'changed_points': changed_points, 'total_points': total_points,
}
report = json.dumps(summary, indent=2) + '\n'
(out / 'comparison.json').write_text(report, encoding='utf-8')
print(report, end='')
PY

echo "[done] $out/comparison.json"
