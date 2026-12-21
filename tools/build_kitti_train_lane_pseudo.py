#!/usr/bin/env python3
"""Generate 300 strictly drive-disjoint KITTI train pseudo-labels using Mapillary Sem+Pan."""
from __future__ import annotations

import argparse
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
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--target-n', type=int, default=TARGET_N)
    ap.add_argument('--out-dir', type=Path, default=OUT_DIR)
    ap.add_argument('--use-adaptive', action='store_true', help='Use AdaptiveLaneDetector (0.7013 teacher)')
    ap.add_argument('--max-negatives', type=int, default=0, help='Also save up to N consensus zero-lane hard negatives')
    ap.add_argument('--seed', type=int, default=SEED)
    args = ap.parse_args()

    out_dir = args.out_dir
    target_n = int(args.target_n)
    seed = int(args.seed)
    out_dir.mkdir(parents=True, exist_ok=True)
    train_ids = (SPLITS / 'train.txt').read_text().split()
    excluded_drives, excluded_frames, id_to_row = collect_excluded_drives_and_frames()

    by_drive: dict[str, list[str]] = defaultdict(list)
    for fid in train_ids:
        row = id_to_row.get(fid)
        if row is None or fid in excluded_frames or row['drive'] in excluded_drives:
            continue
        if (KITTI_IMG / f'{fid}.png').is_file():
            by_drive[row['drive']].append(fid)

    rng = random.Random(seed)
    drives = sorted(by_drive.keys())
    for d in drives:
        rng.shuffle(by_drive[d])

    # Round-robin across drives for maximum visual/route diversity
    chosen: list[str] = []
    idx = 0
    while len(chosen) < target_n:
        added = False
        for d in drives:
            if idx < len(by_drive[d]):
                chosen.append(by_drive[d][idx])
                added = True
                if len(chosen) >= target_n:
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

    veto_det = None
    rescue_det = None
    if args.use_adaptive:
        from src.models.lane_adaptive import AdaptiveLaneDetector

        det = AdaptiveLaneDetector()
        veto_det = det._get_veto_detector()
        rescue_det = det._get_rescue_detector()
        teacher_name = 'AdaptiveLaneDetector (M2F Sem+Pan + B2 valley-split/veto + B4 rescue 0.7407)'
    else:
        det = MapillaryEnsembleLaneDetector()
        teacher_name = 'Mask2Former-Swin-Large Semantic+Panoptic (Mapillary Vistas ID 24)'

    manifest_frames = []
    ann_frames = {}
    neg_manifest_frames = []
    neg_ann_frames = {}
    pos_frames = 0
    neg_frames = 0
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
        elif args.max_negatives > 0 and neg_frames < args.max_negatives:
            keep_neg = True
            if veto_det is not None:
                seg_p = veto_det.infer_prob(work, out_size=SIZE)
                keep_neg = float(seg_p.max()) < 0.35
            if keep_neg and rescue_det is not None:
                b4_p = rescue_det.infer_prob(work, out_size=SIZE)
                keep_neg = float(b4_p.max()) < 0.35
            if keep_neg:
                neg_frames += 1
                neg_manifest_frames.append({
                    'frame': fid,
                    'drive': id_to_row[fid]['drive'],
                    'source_file': f'{fid}.png',
                    'source_sha256': sha256_file(img_path),
                })
                neg_ann_frames[fid] = {'lines': []}
        if i % 50 == 0 or i == len(chosen):
            elapsed = time.perf_counter() - t0
            print(f'  [{i:4d}/{len(chosen)}] pos_kept={pos_frames} neg_kept={neg_frames} total_lines={total_lines} elapsed={elapsed:.1f}s', flush=True)

    manifest = {
        'schema': 'song_kitti_train_m2f_pseudo_v1',
        'teacher': teacher_name,
        'image_size': list(SIZE),
        'seed': seed,
        'scanned_train_frames': len(chosen),
        'kept_positive_frames': pos_frames,
        'kept_consensus_negatives': neg_frames,
        'total_pseudo_lines': total_lines,
        'val_overlap': 0,
        'holdout_overlap': 0,
        'blind_drive_overlap': 0,
        'frames': manifest_frames,
    }
    ann = {'schema': 'song_kitti_train_m2f_pseudo_ann_v1', 'image_size': list(SIZE), 'frames': ann_frames}
    (out_dir / 'manifest.json').write_text(json.dumps(manifest, indent=2) + '\n', encoding='utf-8')
    (out_dir / 'annotations.json').write_text(json.dumps(ann, indent=2) + '\n', encoding='utf-8')
    print(f'Saved {pos_frames} positive pseudo-labeled frames ({total_lines} lines) -> {out_dir}', flush=True)
    if args.max_negatives > 0:
        n_manifest = {
            'schema': 'song_kitti_train_consensus_neg_v1',
            'teacher': teacher_name,
            'image_size': list(SIZE),
            'seed': seed,
            'kept_negative_frames': neg_frames,
            'val_overlap': 0,
            'holdout_overlap': 0,
            'blind_drive_overlap': 0,
            'frames': neg_manifest_frames,
        }
        n_ann = {'schema': 'song_kitti_train_consensus_neg_ann_v1', 'image_size': list(SIZE), 'frames': neg_ann_frames}
        (out_dir / 'manifest_neg.json').write_text(json.dumps(n_manifest, indent=2) + '\n', encoding='utf-8')
        (out_dir / 'annotations_neg.json').write_text(json.dumps(n_ann, indent=2) + '\n', encoding='utf-8')
        print(f'Saved {neg_frames} consensus zero-lane negative frames -> {out_dir}', flush=True)


if __name__ == '__main__':
    main()
