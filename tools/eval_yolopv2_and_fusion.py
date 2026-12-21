#!/usr/bin/env python3
"""Benchmark YOLOPv2 (BDD100K) standalone and fusion with Mask2Former on 22fr KITTI blind."""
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

from evaluate_clrernet_paint_trim import supported_fragments
from evaluate_lane_holdout import counts, metrics, rasterize
from src.models.lane_mapillary import CLASS_LANE_GENERAL, MapillaryLaneDetector, decode_lane_segments
from src.models.lane_yolopv2 import Yolopv2LaneDetector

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
        if img.shape[1] != SIZE[0] or img.shape[0] != SIZE[1]:
            img = cv2.resize(img, SIZE, interpolation=cv2.INTER_AREA)
        gt_lines = [
            ln['points'] if isinstance(ln, dict) else ln
            for ln in ann_frames[fid].get('lines', [])
            if (ln.get('points') if isinstance(ln, dict) else ln)
        ]
        rows.append({'frame': fid, 'image': img, 'gt': gt_lines, 'ref': rasterize(gt_lines)})
    return name, rows


def main():
    yp = Yolopv2LaneDetector()
    m2f = MapillaryLaneDetector(multiscale=True, road_top_frac=0.36)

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

    # Cache predictions once
    t0 = time.perf_counter()
    cache_blind = {}
    for sname, rows in sets:
        for r in rows:
            yp_prob = yp.infer_lane_prob(r['image'])
            cache_blind[r['frame']] = {'yp_prob': yp_prob, 'image': r['image'], 'ref': r['ref'], 'set': sname}
    yp_ms = (time.perf_counter() - t0) * 1000.0 / len(cache_blind)
    print(f'YOLOPv2 inferred 22 frames in avg {yp_ms:.1f} ms/frame (prob range [{yp_prob.min():.3f}, {yp_prob.max():.3f}])', flush=True)

    for sname, rows in sets:
        for r in rows:
            mp, ma = m2f.infer_maps(r['image'])
            cache_blind[r['frame']]['m2f_prob'] = mp
            cache_blind[r['frame']]['m2f_argmax'] = ma

    cache_neg = {}
    for r in neg_rows:
        yp_prob = yp.infer_lane_prob(r['image'])
        mp, ma = m2f.infer_maps(r['image'])
        cache_neg[r['frame']] = {'yp_prob': yp_prob, 'm2f_prob': mp, 'm2f_argmax': ma, 'image': r['image']}

    results = {'yolopv2_ms_per_frame': round(yp_ms, 2), 'variants': {}}

    def eval_variant(vname, fn):
        agg = Counter()
        codex_tot = Counter()
        for sname, rows in sets:
            for r in rows:
                d = cache_blind[r['frame']]
                segs = fn(d)
                agg.update(counts(rasterize(segs), d['ref']))
                if sname == 'lane_independent_kitti_audit_v2' and r['frame'] in codex_refs:
                    codex_tot.update(counts(rasterize(segs), codex_refs[r['frame']]))
        neg_fp = sum(len(fn(d)) for d in cache_neg.values())
        am, cm = metrics(agg), metrics(codex_tot)
        results['variants'][vname] = {'AGG_22FR': am, 'ind12_codex': cm, 'curb21_FP': neg_fp}
        print(
            f"[{vname:26s}] AGG_22FR F1={am['f1']:.4f} (P={am['precision']:.4f} R={am['recall']:.4f} TP={am['tp']} FP={am['fp']} FN={am['fn']}) "
            f"| ind12_codex={cm['f1']:.4f} | curb21_FP={neg_fp}",
            flush=True,
        )

    # 1. Standalone YOLOPv2 sweep
    for th in (0.30, 0.40, 0.50, 0.60, 0.70):
        eval_variant(f'yolopv2_th{th:.2f}', lambda d, t=th: decode_lane_segments(d['yp_prob'] >= t, d['yp_prob'], image_bgr=d['image']))

    # 2. YOLOPv2 + Mask2Former semantic guard (kill curb/rail FPs using M2F context!)
    for th in (0.40, 0.50, 0.60):
        eval_variant(
            f'yolopv2_th{th:.2f}+m2f_guard',
            lambda d, t=th: decode_lane_segments(
                d['yp_prob'] >= t, d['yp_prob'], d['m2f_argmax'], d['image'],
                semantic_guard=True, max_side_edge_thr=0.15, min_mean_prob=0.55,
            ),
        )

    # 3. Mask2Former + YOLOPv2 weighted probability fusion
    for w_m2f in (0.5, 0.6, 0.7, 0.8):
        def _fuse_fn(d, wm=w_m2f):
            fused = wm * d['m2f_prob'] + (1.0 - wm) * d['yp_prob']
            # Keep mask where fused >= 0.50 AND M2F semantic guard passes
            return decode_lane_segments(
                fused >= 0.50, fused, d['m2f_argmax'], d['image'],
                semantic_guard=True, max_side_edge_thr=0.15, min_mean_prob=0.60,
            )
        eval_variant(f'fusion_wM2F_{w_m2f:.1f}_p0.50', _fuse_fn)

    # 4. Mask2Former v4 (argmax + paint trim c8 g16) + YOLOPv2 confirmation
    def _m2f_trim(d):
        segs = decode_lane_segments(d['m2f_argmax'] == CLASS_LANE_GENERAL, d['m2f_prob'], d['m2f_argmax'], d['image'],
                                    semantic_guard=True, max_side_edge_thr=0.15, min_mean_prob=0.65)
        lightness = cv2.cvtColor(d['image'], cv2.COLOR_BGR2HLS)[:, :, 1].astype(np.float32)
        out = []
        for pts in segs:
            frags = supported_fragments({'points': pts}, lightness, 8, 16)
            out.extend([f['points'] for f in frags])
        return out

    eval_variant('m2f_v4_trim_c8_g16', _m2f_trim)

    out_path = OUT_DIR / 'yolopv2_and_fusion_eval.json'
    out_path.write_text(json.dumps(results, indent=2) + '\n', encoding='utf-8')
    print('Saved:', out_path, flush=True)


if __name__ == '__main__':
    main()
