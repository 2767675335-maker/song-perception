#!/usr/bin/env python3
"""Verify AdaptiveLaneDetector as a SINGLE unified entrypoint on KITTI Day + CULane Night."""
from __future__ import annotations

from collections import Counter
import json
import sys
import time
from pathlib import Path

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
if str(ROOT / 'tools') not in sys.path:
    sys.path.insert(0, str(ROOT / 'tools'))

from evaluate_lane_holdout import counts, metrics, rasterize
from src.models.lane_adaptive import AdaptiveLaneDetector

SIZE = (960, 540)
KITTI_IMG = ROOT / 'data/processed/kitti_format/training/image_2'
CULANE_DIR = Path('/mnt/c/Users/27676/AI/datasets/culane_night_hard_160')
OUT_DIR = ROOT / 'outputs/road_training/lane_adaptive_unified'


def load_kitti_set(manifest_path: Path, ann_path: Path):
    m = json.loads(manifest_path.read_text(encoding='utf-8'))
    a = json.loads(ann_path.read_text(encoding='utf-8'))
    af = a.get('frames', {})
    rows = []
    for entry in m['frames']:
        fid = entry['frame']
        if fid not in af:
            continue
        fname = entry.get('source_file') or f'{fid}.png'
        img = cv2.resize(cv2.imread(str(KITTI_IMG / fname)), SIZE, interpolation=cv2.INTER_AREA)
        gt = [
            ln['points'] if isinstance(ln, dict) else ln
            for ln in af[fid].get('lines', [])
            if (ln.get('points') if isinstance(ln, dict) else ln)
        ]
        rows.append({'frame': fid, 'image': img, 'ref': rasterize(gt)})
    return rows


def load_culane_night():
    m = json.loads((CULANE_DIR / 'manifest.json').read_text(encoding='utf-8'))
    rows = []
    for entry in m['frames']:
        if entry['split'] != 'night':
            continue
        orig = cv2.imread(str(CULANE_DIR / entry['image']))
        oh, ow = orig.shape[:2]
        img = cv2.resize(orig, SIZE, interpolation=cv2.INTER_AREA)
        sx, sy = SIZE[0] / float(ow), SIZE[1] / float(oh)
        lbl = CULANE_DIR / entry['label']
        gt = []
        for row in lbl.read_text(encoding='utf-8', errors='ignore').splitlines():
            vals = [float(v) for v in row.strip().split()]
            if len(vals) >= 4 and len(vals) % 2 == 0:
                pts = [[min(max(vals[i] * sx, 0.0), SIZE[0] - 1.0), min(max(vals[i + 1] * sy, 0.0), SIZE[1] - 1.0)]
                       for i in range(0, len(vals), 2)]
                gt.append(pts)
        rows.append({'frame': entry['frame'], 'image': img, 'ref': rasterize(gt)})
    return rows


def eval_group(det: AdaptiveLaneDetector, rows: list[dict], expected_route: str):
    tot = Counter()
    routes = Counter()
    latencies = []
    for r in rows:
        t0 = time.perf_counter()
        res = det.detect(r['image'])
        latencies.append((time.perf_counter() - t0) * 1000.0)
        routes[res['route']] += 1
        pts_list = [ln['points'] for ln in res['lines']]
        tot.update(counts(rasterize(pts_list), r['ref']))
    acc = routes[expected_route] / float(max(1, len(rows)))
    return {
        'frames': len(rows),
        'routes': dict(routes),
        'route_accuracy': round(acc, 4),
        'avg_ms': round(float(np.mean(latencies)), 1),
        'metrics': metrics(tot),
    }


def main():
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    det = AdaptiveLaneDetector()

    k_ind = load_kitti_set(
        ROOT / 'outputs/road_training/lane_independent_kitti/blind/manifest.json',
        ROOT / 'outputs/road_training/lane_independent_kitti/annotations_assistant_audit_v2.json',
    )
    k_ind_codex = load_kitti_set(
        ROOT / 'outputs/road_training/lane_independent_kitti/blind/manifest.json',
        ROOT / 'outputs/road_training/lane_independent_kitti/annotations_codex.json',
    )
    k_six = load_kitti_set(
        ROOT / 'data/processed/lane_day_kitti_six_drives_1211/manifest.json',
        ROOT / 'data/processed/lane_day_kitti_six_drives_1211/annotations.json',
    )
    k_res = load_kitti_set(
        ROOT / 'data/processed/lane_day_kitti_reserve_1211/manifest.json',
        ROOT / 'data/processed/lane_day_kitti_reserve_1211/annotations.json',
    )
    k_neg = load_kitti_set(
        ROOT / 'data/processed/lane_kitti_curb_negatives_train/manifest.json',
        ROOT / 'data/processed/lane_kitti_curb_negatives_train/annotations.json',
    )
    c_night = load_culane_night()

    report = {
        'schema': 'song_adaptive_lane_unified_v1',
        'thresholds': {
            'dark_road_thr': det.dark_road_thr,
            'dim_sky_thr': det.dim_sky_thr,
            'dim_road_thr': det.dim_road_thr,
        },
        'kitti_day_22fr_audit_v2': eval_group(det, k_ind + k_six + k_res, 'mapillary'),
        'kitti_day_ind12_codex': eval_group(det, k_ind_codex, 'mapillary'),
        'kitti_curb_neg_21fr': eval_group(det, k_neg, 'mapillary'),
        'culane_night_60fr': eval_group(det, c_night, 'clrernet'),
    }
    for k in ('kitti_day_22fr_audit_v2', 'kitti_day_ind12_codex', 'kitti_curb_neg_21fr', 'culane_night_60fr'):
        g = report[k]
        m = g['metrics']
        print(
            f"[{k:24s}] ({g['frames']:2d}fr) route_acc={g['route_accuracy']*100:5.1f}% {g['routes']} "
            f"| F1={(m['f1'] or 0.0):.4f} (P={(m['precision'] or 0.0):.4f} R={(m['recall'] or 0.0):.4f} TP={m['tp']} FP={m['fp']} FN={m['fn']}) | {g['avg_ms']}ms/fr",
            flush=True,
        )
    out_p = OUT_DIR / 'report.json'
    out_p.write_text(json.dumps(report, indent=2) + '\n', encoding='utf-8')
    print('Saved:', out_p, flush=True)


if __name__ == '__main__':
    main()
