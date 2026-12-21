#!/usr/bin/env python3
"""Stage 4: Test original-resolution paint-gap splitting on Mask2Former v3."""
from __future__ import annotations

from collections import Counter
import json
import sys
from pathlib import Path

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
if str(ROOT / 'tools') not in sys.path:
    sys.path.insert(0, str(ROOT / 'tools'))

from evaluate_clrernet_paint_trim import supported_fragments
from evaluate_lane_holdout import counts, metrics, rasterize
from src.models.lane_mapillary import CLASS_LANE_GENERAL, MapillaryLaneDetector, decode_lane_segments

SIZE = (960, 540)
KITTI_IMG = ROOT / 'data/processed/kitti_format/training/image_2'
OUT_DIR = ROOT / 'outputs/road_training/lane_mask2former_zero_shot'


def load_blind_set(name: str, manifest_path: Path, ann_path: Path, img_dir: Path):
    m = json.loads(manifest_path.read_text(encoding='utf-8'))
    a = json.loads(ann_path.read_text(encoding='utf-8'))
    ann_frames = a.get('frames', {})
    rows = []
    for entry in m['frames']:
        fid = entry['frame']
        if fid not in ann_frames:
            continue
        fname = entry.get('source_file') or f'{fid}.png'
        img = cv2.imread(str(img_dir / fname))
        if img is None:
            raise FileNotFoundError(img_dir / fname)
        if img.shape[1] != SIZE[0] or img.shape[0] != SIZE[1]:
            img = cv2.resize(img, SIZE, interpolation=cv2.INTER_AREA)
        gt_lines = [
            ln['points'] if isinstance(ln, dict) else ln
            for ln in ann_frames[fid].get('lines', [])
            if (ln.get('points') if isinstance(ln, dict) else ln)
        ]
        rows.append({'frame': fid, 'image': img, 'gt': gt_lines, 'ref': rasterize(gt_lines)})
    return name, rows


def apply_paint_split(lines: list[list[list[float]]], image_bgr: np.ndarray, contrast: int, max_gap: int, split_only: bool):
    lightness = cv2.cvtColor(image_bgr, cv2.COLOR_BGR2HLS)[:, :, 1].astype(np.float32)
    out = []
    for pts in lines:
        frags = supported_fragments({'points': pts}, lightness, contrast, max_gap)
        if split_only:
            if len(frags) >= 2:
                out.extend([f['points'] for f in frags])
            else:
                out.append(pts)
        else:
            out.extend([f['points'] for f in frags])
    return out


def main():
    det = MapillaryLaneDetector(multiscale=True, road_top_frac=0.36)
    sets = [
        load_blind_set(
            'lane_independent_kitti_audit_v2',
            ROOT / 'outputs/road_training/lane_independent_kitti/blind/manifest.json',
            ROOT / 'outputs/road_training/lane_independent_kitti/annotations_assistant_audit_v2.json',
            KITTI_IMG,
        ),
        load_blind_set(
            'lane_day_kitti_six_drives_1211',
            ROOT / 'data/processed/lane_day_kitti_six_drives_1211/manifest.json',
            ROOT / 'data/processed/lane_day_kitti_six_drives_1211/annotations.json',
            KITTI_IMG,
        ),
        load_blind_set(
            'lane_day_kitti_reserve_1211',
            ROOT / 'data/processed/lane_day_kitti_reserve_1211/manifest.json',
            ROOT / 'data/processed/lane_day_kitti_reserve_1211/annotations.json',
            KITTI_IMG,
        ),
    ]
    _, neg_rows = load_blind_set(
        'lane_kitti_curb_negatives_train',
        ROOT / 'data/processed/lane_kitti_curb_negatives_train/manifest.json',
        ROOT / 'data/processed/lane_kitti_curb_negatives_train/annotations.json',
        KITTI_IMG,
    )
    codex_ann = json.loads((ROOT / 'outputs/road_training/lane_independent_kitti/annotations_codex.json').read_text(encoding='utf-8'))['frames']
    codex_refs = {
        fid: rasterize([ln['points'] if isinstance(ln, dict) else ln for ln in entry.get('lines', []) if (ln.get('points') if isinstance(ln, dict) else ln)])
        for fid, entry in codex_ann.items()
    }

    base_kw = dict(semantic_guard=True, max_side_edge_thr=0.15, min_mean_prob=0.65)
    base_blind = {}
    for sname, rows in sets:
        for r in rows:
            lp, am = det.infer_maps(r['image'])
            segs = decode_lane_segments(am == CLASS_LANE_GENERAL, lp, am, r['image'], **base_kw)
            base_blind[r['frame']] = {'segs': segs, 'image': r['image'], 'ref': r['ref'], 'set': sname}
    base_neg = {}
    for r in neg_rows:
        lp, am = det.infer_maps(r['image'])
        segs = decode_lane_segments(am == CLASS_LANE_GENERAL, lp, am, r['image'], **base_kw)
        base_neg[r['frame']] = {'segs': segs, 'image': r['image']}

    variants = [('v3_baseline', None)]
    for contrast in (6, 8, 10):
        for max_gap in (6, 8, 12, 16):
            variants.append((f'trim_c{contrast}_g{max_gap}', (contrast, max_gap, False)))
            variants.append((f'splitonly_c{contrast}_g{max_gap}', (contrast, max_gap, True)))

    results = {}
    best_name, best_key = None, (-1.0, 0)
    for vname, params in variants:
        agg = Counter()
        codex_tot = Counter()
        for sname, rows in sets:
            for r in rows:
                d = base_blind[r['frame']]
                segs = d['segs'] if params is None else apply_paint_split(d['segs'], d['image'], *params)
                c = counts(rasterize(segs), d['ref'])
                agg.update(c)
                if sname == 'lane_independent_kitti_audit_v2' and r['frame'] in codex_refs:
                    codex_tot.update(counts(rasterize(segs), codex_refs[r['frame']]))
        neg_fp = 0
        for d in base_neg.values():
            segs = d['segs'] if params is None else apply_paint_split(d['segs'], d['image'], *params)
            neg_fp += len(segs)
        am, cm = metrics(agg), metrics(codex_tot)
        results[vname] = {'AGG_22FR': am, 'ind12_codex': cm, 'curb21_FP': neg_fp}
        print(
            f"[{vname:20s}] AGG_22FR F1={am['f1']:.4f} (P={am['precision']:.4f} R={am['recall']:.4f} TP={am['tp']} FP={am['fp']} FN={am['fn']}) "
            f"| ind12_codex={cm['f1']:.4f} | curb21_FP={neg_fp}",
            flush=True,
        )
        key = (am['f1'], -neg_fp)
        if key > best_key:
            best_key = key
            best_name = vname

    out_path = OUT_DIR / 'ablation_v4_paint_split.json'
    out_path.write_text(json.dumps({'best': best_name, 'variants': results}, indent=2) + '\n', encoding='utf-8')
    print(f'Best v4: {best_name} (AGG_22FR F1={best_key[0]:.4f}, curb21_FP={-best_key[1]}) -> {out_path}', flush=True)


if __name__ == '__main__':
    main()
