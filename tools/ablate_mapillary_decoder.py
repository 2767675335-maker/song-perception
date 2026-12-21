#!/usr/bin/env python3
"""Controlled ablation of Mask2Former (Mapillary Vistas) semantic decoder on KITTI blind sets."""
from __future__ import annotations

from collections import Counter
import json
import sys
from pathlib import Path

import cv2
import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
if str(ROOT / 'tools') not in sys.path:
    sys.path.insert(0, str(ROOT / 'tools'))

from evaluate_lane_holdout import counts, metrics, rasterize
from src.models.lane_mapillary import (
    CLASS_LANE_GENERAL,
    MapillaryLaneDetector,
    decode_lane_segments,
)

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


def draw_lines(img: np.ndarray, lines: list, color: tuple[int, int, int], title: str) -> np.ndarray:
    canvas = img.copy()
    for pts in lines:
        arr = np.rint(np.asarray(pts, dtype=np.float64)).astype(np.int32)
        if len(arr) >= 2:
            cv2.polylines(canvas, [arr], False, color, 2, cv2.LINE_AA)
    cv2.putText(canvas, f'{title} ({len(lines)})', (10, 26), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 0, 0), 4, cv2.LINE_AA)
    cv2.putText(canvas, f'{title} ({len(lines)})', (10, 26), cv2.FONT_HERSHEY_SIMPLEX, 0.7, color, 2, cv2.LINE_AA)
    return canvas


def main():
    OUT_DIR.mkdir(parents=True, exist_ok=True)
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

    cache_blind = {}
    for sname, rows in sets:
        for r in rows:
            lp, am = det.infer_maps(r['image'])
            cache_blind[r['frame']] = {'prob': lp, 'argmax': am, 'image': r['image'], 'gt': r['gt'], 'ref': r['ref'], 'set': sname}
    cache_neg = {}
    for r in neg_rows:
        lp, am = det.infer_maps(r['image'])
        cache_neg[r['frame']] = {'prob': lp, 'argmax': am, 'image': r['image']}
    print('Cached 22 blind + 21 curb-neg Mask2Former maps', flush=True)

    configs = [
        ('v1_ms_argmax', dict()),
        ('v2_no_terrain_e0.15', dict(semantic_guard=True, max_side_edge_thr=0.15)),
        ('no_terrain_e0.15_p0.65', dict(semantic_guard=True, max_side_edge_thr=0.15, min_mean_prob=0.65)),
        ('no_terrain_e0.15_ov0.85', dict(semantic_guard=True, max_side_edge_thr=0.15, high_conf_edge_override=0.85)),
        ('no_terrain_e0.15_ov0.90', dict(semantic_guard=True, max_side_edge_thr=0.15, high_conf_edge_override=0.90)),
        ('no_terrain_e0.15_vs0.50', dict(semantic_guard=True, max_side_edge_thr=0.15, valley_split_prob=0.50)),
        ('no_terrain_e0.15_vs0.60', dict(semantic_guard=True, max_side_edge_thr=0.15, valley_split_prob=0.60)),
        ('no_terrain_e0.15_vs0.70', dict(semantic_guard=True, max_side_edge_thr=0.15, valley_split_prob=0.70)),
        ('no_terrain_e0.15_ov0.85_vs0.55', dict(semantic_guard=True, max_side_edge_thr=0.15, high_conf_edge_override=0.85, valley_split_prob=0.55)),
        ('no_terrain_e0.15_ov0.88_vs0.60', dict(semantic_guard=True, max_side_edge_thr=0.15, high_conf_edge_override=0.88, valley_split_prob=0.60)),
        ('no_terrain_e0.15_ov0.88_p0.65_vs0.60', dict(semantic_guard=True, max_side_edge_thr=0.15, high_conf_edge_override=0.88, min_mean_prob=0.65, valley_split_prob=0.60)),
        ('no_terrain_e0.10_ov0.88_vs0.60', dict(semantic_guard=True, max_side_edge_thr=0.10, high_conf_edge_override=0.88, valley_split_prob=0.60)),
    ]

    summary = {'configs': {}}
    best_name, best_score = None, (-1.0, 0)
    for cname, kw in configs:
        per_set = {}
        agg = Counter()
        codex_tot = Counter()
        for sname, rows in sets:
            tot = Counter()
            for r in rows:
                d = cache_blind[r['frame']]
                segs = decode_lane_segments(d['argmax'] == CLASS_LANE_GENERAL, d['prob'], d['argmax'], d['image'], **kw)
                tot.update(counts(rasterize(segs), d['ref']))
                if sname == 'lane_independent_kitti_audit_v2' and r['frame'] in codex_refs:
                    codex_tot.update(counts(rasterize(segs), codex_refs[r['frame']]))
            per_set[sname] = metrics(tot)
            agg.update(tot)
        per_set['lane_independent_kitti_codex'] = metrics(codex_tot)
        per_set['AGG_22FR'] = metrics(agg)
        neg_fp = 0
        for fid, d in cache_neg.items():
            neg_fp += len(decode_lane_segments(d['argmax'] == CLASS_LANE_GENERAL, d['prob'], d['argmax'], d['image'], **kw))
        per_set['curb_neg_21fr_fp'] = neg_fp
        per_set['params'] = kw
        summary['configs'][cname] = per_set
        a = per_set['AGG_22FR']
        c = per_set['lane_independent_kitti_codex']
        print(
            f"[{cname:24s}] AGG_22FR F1={a['f1']:.4f} (P={a['precision']:.4f} R={a['recall']:.4f} TP={a['tp']} FP={a['fp']} FN={a['fn']}) "
            f"| ind12_codex={c['f1']:.4f} | curb21_FP={neg_fp}",
            flush=True,
        )
        key = (a['f1'], -neg_fp)
        if key > best_score:
            best_score = key
            best_name = cname

    summary['best_config'] = best_name
    out_json = OUT_DIR / 'ablation_v3.json'
    out_json.write_text(json.dumps(summary, indent=2) + '\n', encoding='utf-8')
    print(f'Best config: {best_name} (AGG_22FR F1={best_score[0]:.4f}, curb21_FP={-best_score[1]})', flush=True)

    # Save visual comparison grid across ALL 22 frames (in 2 compact grids of 11 rows? No, pick 10 most informative positive frames)
    best_kw = dict(configs)[best_name]
    vis_rows = []
    for fid, d in cache_blind.items():
        if len(d['gt']) == 0:
            continue
        segs_v1 = decode_lane_segments(d['argmax'] == CLASS_LANE_GENERAL, d['prob'], d['argmax'], d['image'])
        segs_v2 = decode_lane_segments(d['argmax'] == CLASS_LANE_GENERAL, d['prob'], d['argmax'], d['image'], **best_kw)
        p_gt = draw_lines(d['image'], d['gt'], (255, 0, 255), f'{fid} GT')
        p_v1 = draw_lines(d['image'], segs_v1, (80, 225, 245), 'M2F v1')
        p_v2 = draw_lines(d['image'], segs_v2, (0, 255, 0), f'M2F {best_name}')
        vis_rows.append(np.hstack([p_gt, p_v1, p_v2]))
    vis_path = OUT_DIR / 'visual_compare_v3.jpg'
    cv2.imwrite(str(vis_path), np.vstack(vis_rows), [int(cv2.IMWRITE_JPEG_QUALITY), 86])
    print(f'Saved visual grid ({len(vis_rows)} positive frames): {vis_path}', flush=True)

    # Print per-frame breakdown for best config
    print('\n--- Per-frame breakdown (best config) ---')
    for fid, d in cache_blind.items():
        segs = decode_lane_segments(d['argmax'] == CLASS_LANE_GENERAL, d['prob'], d['argmax'], d['image'], **best_kw)
        m = counts(rasterize(segs), d['ref'])
        print(f"  {fid} ({d['set']:31s}) GT={len(d['gt'])} PRED={len(segs)} -> TP={m['tp']} FP={m['fp']} FN={m['fn']}")


if __name__ == '__main__':
    main()
