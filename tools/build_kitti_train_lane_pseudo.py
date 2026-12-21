#!/usr/bin/env python3
"""Generate 300 strictly drive-disjoint KITTI train pseudo-labels using Mapillary Sem+Pan."""
from __future__ import annotations

from collections import defaultdict
import csv
import hashlib
import json
import random
import sys
import time
from pathlib import Path

import cv2

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.models.lane_mapillary import MapillaryEnsembleLaneDetector

SIZE = (960, 540)
KITTI_IMG = ROOT / 'data/processed/kitti_format/training/image_2'
SPLITS = ROOT / 'data/processed/kitti_three_class_seed666/ImageSets'
MAPPING = ROOT / 'outputs/sequence_audit/current_split/frame_mapping.csv'
OUT_DIR = ROOT / 'data/processed/lane_kitti_train_m2f_pseudo_300'
TARGET_N = 300
SEED = 666


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open('rb') as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b''):
            h.update(chunk)
    return h.hexdigest()


def collect_excluded_drives_and_frames() -> tuple[set[str], set[str], dict[str, dict]]:
    with MAPPING.open(newline='', encoding='utf-8') as f:
        id_to_row = {r['object_id']: r for r in csv.DictReader(f)}

    val_ids = set((SPLITS / 'val.txt').read_text().split())
    hold_ids = set((SPLITS / 'holdout.txt').read_text().split())
    excluded_drives = {id_to_row[k]['drive'] for k in (val_ids | hold_ids) if k in id_to_row}
    excluded_frames = set(val_ids | hold_ids)

    for mpath in (
        ROOT / 'outputs/road_training/lane_independent_kitti/blind/manifest.json',
        ROOT / 'data/processed/lane_day_kitti_six_drives_1211/manifest.json',
        ROOT / 'data/processed/lane_day_kitti_reserve_1211/manifest.json',
        ROOT / 'data/processed/lane_kitti_curb_negatives_train/manifest.json',
    ):
        if not mpath.is_file():
            continue
        m = json.loads(mpath.read_text(encoding='utf-8'))
        for entry in m.get('frames', []):
            sf = entry.get('source_file') or ''
            fid = Path(sf).stem if sf else entry.get('frame', '')
            if fid in id_to_row:
                if 'curb_negatives' in str(mpath):
                    excluded_frames.add(fid)
                else:
                    excluded_drives.add(id_to_row[fid]['drive'])
                    excluded_frames.add(fid)
    return excluded_drives, excluded_frames, id_to_row


def main():
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    train_ids = (SPLITS / 'train.txt').read_text().split()
    excluded_drives, excluded_frames, id_to_row = collect_excluded_drives_and_frames()

    by_drive: dict[str, list[str]] = defaultdict(list)
    for fid in train_ids:
        row = id_to_row.get(fid)
        if row is None or fid in excluded_frames or row['drive'] in excluded_drives:
            continue
        if (KITTI_IMG / f'{fid}.png').is_file():
            by_drive[row['drive']].append(fid)

    rng = random.Random(SEED)
    drives = sorted(by_drive.keys())
    for d in drives:
        rng.shuffle(by_drive[d])

    # Round-robin across drives for maximum visual/route diversity
    chosen: list[str] = []
    idx = 0
    while len(chosen) < TARGET_N:
        added = False
        for d in drives:
            if idx < len(by_drive[d]):
                chosen.append(by_drive[d][idx])
                added = True
                if len(chosen) >= TARGET_N:
                    break
        if not added:
            break
        idx += 1

    # Strict zero-leakage assertions
    val_ids = set((SPLITS / 'val.txt').read_text().split())
    hold_ids = set((SPLITS / 'holdout.txt').read_text().split())
    chosen_drives = {id_to_row[f]['drive'] for f in chosen}
    assert not (set(chosen) & val_ids), 'Val frame leakage!'
    assert not (set(chosen) & hold_ids), 'Holdout frame leakage!'
    assert not (chosen_drives & excluded_drives), 'Excluded drive leakage!'
    print(f'Selected {len(chosen)} strictly train-only KITTI frames across {len(chosen_drives)} drives (val_ov=0, hold_ov=0, blind_drive_ov=0)', flush=True)

    det = MapillaryEnsembleLaneDetector()
    manifest_frames = []
    ann_frames = {}
    pos_frames = 0
    total_lines = 0
    t0 = time.perf_counter()

    for i, fid in enumerate(chosen, 1):
        img_path = KITTI_IMG / f'{fid}.png'
        orig = cv2.imread(str(img_path))
        if orig is None:
            raise FileNotFoundError(img_path)
        work = cv2.resize(orig, SIZE, interpolation=cv2.INTER_AREA)
        res = det.detect(work)
        lines = [{'points': [[round(x, 1), round(y, 1)] for x, y in ln['points']], 'score': ln['score']} for ln in res['lines']]
        # Only keep positive pseudo-labels with >= 1 lane (curb negatives come from verified 21-frame set!)
        if len(lines) >= 1:
            pos_frames += 1
            total_lines += len(lines)
            manifest_frames.append({
                'frame': fid,
                'drive': id_to_row[fid]['drive'],
                'source_file': f'{fid}.png',
                'source_sha256': sha256_file(img_path),
            })
            ann_frames[fid] = {'lines': lines}
        if i % 50 == 0 or i == len(chosen):
            elapsed = time.perf_counter() - t0
            print(f'  [{i:3d}/{len(chosen)}] pos_kept={pos_frames} total_lines={total_lines} elapsed={elapsed:.1f}s', flush=True)

    manifest = {
        'schema': 'song_kitti_train_m2f_pseudo_v1',
        'teacher': 'Mask2Former-Swin-Large Semantic+Panoptic (Mapillary Vistas ID 24)',
        'image_size': list(SIZE),
        'seed': SEED,
        'scanned_train_frames': len(chosen),
        'kept_positive_frames': pos_frames,
        'total_pseudo_lines': total_lines,
        'val_overlap': 0,
        'holdout_overlap': 0,
        'blind_drive_overlap': 0,
        'frames': manifest_frames,
    }
    ann = {'schema': 'song_kitti_train_m2f_pseudo_ann_v1', 'image_size': list(SIZE), 'frames': ann_frames}
    (OUT_DIR / 'manifest.json').write_text(json.dumps(manifest, indent=2) + '\n', encoding='utf-8')
    (OUT_DIR / 'annotations.json').write_text(json.dumps(ann, indent=2) + '\n', encoding='utf-8')
    print(f'Saved {pos_frames} positive pseudo-labeled frames ({total_lines} lines) -> {OUT_DIR}', flush=True)


if __name__ == '__main__':
    main()
