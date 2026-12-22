#!/usr/bin/env python3
"""Controlled full-precision Stage 9 benchmark: SegFormer-B5 + M2F Sem+Pan + B2 + B4."""
from __future__ import annotations

from collections import Counter
import gc
import json
import sys
import time
from pathlib import Path

import cv2
import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
if str(ROOT / 'tools') not in sys.path:
    sys.path.insert(0, str(ROOT / 'tools'))

from eval_segformer_lanes import KITTI_IMG, SIZE, draw_lines, load_blind_set
from evaluate_lane_holdout import counts, metrics, rasterize
from src.models.lane_mapillary import (
    CLASS_LANE_GENERAL,
    MapillaryEnsembleLaneDetector,
    decode_lane_segments,
)
from src.models.lane_segformer import (
    SegFormerLaneDetector,
    merge_non_overlapping_rescue_lines,
    split_and_veto_lines_with_prob_map,
    veto_lines_with_prob_map,
)

B2_W = ROOT / 'outputs/road_training/segformer_b2_lanes_v1/segformer_b2_lanes_best.pth'
B2_C = Path('/mnt/c/Users/27676/AI/hf_cache/segformer-b2-config')
B4_W = ROOT / 'outputs/road_training/segformer_b4_lanes_v1/segformer_b4_lanes_best.pth'
B4_C = Path('/mnt/c/Users/27676/AI/hf_cache/segformer-b4-config')
B5_W = ROOT / 'outputs/road_training/segformer_b5_lanes_v1/segformer_b5_lanes_best.pth'
B5_C = Path('/mnt/c/Users/27676/AI/hf_cache/segformer-b5-config')
OUT_DIR = ROOT / 'outputs/road_training/segformer_b5_lanes_v1'


def eval_preds(sets, neg_rows, codex_refs, pb: dict, pn: dict) -> dict:
    agg = Counter()
    codex_tot = Counter()
    by_set = {}
    for sname, rows in sets:
        sc = Counter()
        for r in rows:
            fid = r['frame']
            segs = [it['points'] for it in pb[fid]]
            c = counts(rasterize(segs), r['ref'])
            sc.update(c)
            agg.update(c)
            if sname == 'ind12' and fid in codex_refs:
                codex_tot.update(counts(rasterize(segs), codex_refs[fid]))
        by_set[sname] = metrics(sc)
    neg_fp = sum(len(pn[r['frame']]) for r in neg_rows)
    return {'AGG_22FR': metrics(agg), 'ind12_codex': metrics(codex_tot), 'curb21_FP': neg_fp, 'by_set': by_set}


def print_res(tag: str, res: dict) -> None:
    am, cm, bs = res['AGG_22FR'], res['ind12_codex'], res['by_set']
    print(
        f"[{tag:44s}] AGG={am['f1']:.4f} (P={am['precision']:.3f} R={am['recall']:.3f} "
        f"{am['tp']}/{am['fp']}/{am['fn']}) | codex={cm['f1']:.4f} | curb21={res['curb21_FP']:2d} "
        f"| ind={bs['ind12']['f1']:.3f} six={bs['six6']['f1']:.3f} res={bs['res4']['f1']:.3f}",
        flush=True,
    )


def main():
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    sets = [
        load_blind_set(
            'ind12',
            ROOT / 'outputs/road_training/lane_independent_kitti/blind/manifest.json',
            ROOT / 'outputs/road_training/lane_independent_kitti/annotations_assistant_audit_v2.json',
            KITTI_IMG,
        ),
        load_blind_set(
            'six6',
            ROOT / 'data/processed/lane_day_kitti_six_drives_1211/manifest.json',
            ROOT / 'data/processed/lane_day_kitti_six_drives_1211/annotations.json',
            KITTI_IMG,
        ),
        load_blind_set(
            'res4',
            ROOT / 'data/processed/lane_day_kitti_reserve_1211/manifest.json',
            ROOT / 'data/processed/lane_day_kitti_reserve_1211/annotations.json',
            KITTI_IMG,
        ),
    ]
    blind_rows = [r for _, rows in sets for r in rows]
    _, neg_rows = load_blind_set(
        'curb21',
        ROOT / 'data/processed/lane_kitti_curb_negatives_train/manifest.json',
        ROOT / 'data/processed/lane_kitti_curb_negatives_train/annotations.json',
        KITTI_IMG,
    )
    codex_ann = json.loads((ROOT / 'outputs/road_training/lane_independent_kitti/annotations_codex.json').read_text(encoding='utf-8'))['frames']
    codex_refs = {
        fid: rasterize([ln['points'] if isinstance(ln, dict) else ln for ln in entry.get('lines', []) if (ln.get('points') if isinstance(ln, dict) else ln)])
        for fid, entry in codex_ann.items()
    }

    # Sequential full-precision caching (tiny VRAM on 4 GB RTX 3050)
    def cache_seg(w, c, label):
        det = SegFormerLaneDetector(weights_path=w, config_dir=c)
        t0 = time.perf_counter()
        pb = {r['frame']: det.infer_prob(r['image'], out_size=SIZE) for r in blind_rows}
        ms = (time.perf_counter() - t0) * 1000.0 / max(1, len(blind_rows))
        pn = {r['frame']: det.infer_prob(r['image'], out_size=SIZE) for r in neg_rows}
        print(f'[{label}] cached 22 blind + {len(neg_rows)} neg ({ms:.1f} ms/fr)', flush=True)
        del det; gc.collect(); torch.cuda.empty_cache()
        return pb, pn, ms

    b2_b, b2_n, _ = cache_seg(B2_W, B2_C, 'B2')
    b4_b, b4_n, b4_ms = cache_seg(B4_W, B4_C, 'B4')
    b5_b, b5_n, b5_ms = cache_seg(B5_W, B5_C, 'B5')

    ens = MapillaryEnsembleLaneDetector()
    m2f_v3_b, m2f_v4_b, am_b, m2f_v3_n, m2f_v4_n, am_n = {}, {}, {}, {}, {}, {}
    v3_kw = dict(semantic_guard=True, max_side_edge_thr=0.15, min_mean_prob=0.65, return_meta=True)
    v4_kw = dict(**v3_kw, paint_trim_contrast=8.0, paint_trim_max_gap=16)
    for r in blind_rows:
        fid, img = r['frame'], r['image']
        sem = ens.semantic.infer_sem_tensor(img).float()
        pan = ens.panoptic.infer_sem_tensor(img).float()
        merged = 0.5 * (sem + pan)
        lp = merged[CLASS_LANE_GENERAL].clamp(0.0, 1.0).numpy()
        am = merged.argmax(dim=0).numpy().astype(np.int32)
        am_b[fid] = am
        m2f_v3_b[fid] = decode_lane_segments(am == CLASS_LANE_GENERAL, lp, am, img, **v3_kw)
        m2f_v4_b[fid] = decode_lane_segments(am == CLASS_LANE_GENERAL, lp, am, img, **v4_kw)
    for r in neg_rows:
        fid, img = r['frame'], r['image']
        sem = ens.semantic.infer_sem_tensor(img).float()
        pan = ens.panoptic.infer_sem_tensor(img).float()
        merged = 0.5 * (sem + pan)
        lp = merged[CLASS_LANE_GENERAL].clamp(0.0, 1.0).numpy()
        am = merged.argmax(dim=0).numpy().astype(np.int32)
        am_n[fid] = am
        m2f_v3_n[fid] = decode_lane_segments(am == CLASS_LANE_GENERAL, lp, am, img, **v3_kw)
        m2f_v4_n[fid] = decode_lane_segments(am == CLASS_LANE_GENERAL, lp, am, img, **v4_kw)
    del ens; gc.collect(); torch.cuda.empty_cache()

    def decode_guard(pm_b, pm_n, mask_thr: float):
        cb = {r['frame']: decode_lane_segments(pm_b[r['frame']] >= mask_thr, pm_b[r['frame']], am_b[r['frame']], r['image'], semantic_guard=True, max_side_edge_thr=0.15, return_meta=True) for r in blind_rows}
        cn = {r['frame']: decode_lane_segments(pm_n[r['frame']] >= mask_thr, pm_n[r['frame']], am_n[r['frame']], r['image'], semantic_guard=True, max_side_edge_thr=0.15, return_meta=True) for r in neg_rows}
        return cb, cn

    def apply_rescue(vb, vn, cb, cn, min_score: float):
        pb = {fid: merge_non_overlapping_rescue_lines(vb[fid], cb[fid], min_score=min_score, max_overlap=0.30, tol_px=10.0, img_size=SIZE) for fid in vb}
        pn = {fid: merge_non_overlapping_rescue_lines(vn[fid], cn[fid], min_score=min_score, max_overlap=0.30, tol_px=10.0, img_size=SIZE) for fid in vn}
        return pb, pn

    avg45_b = {fid: 0.5 * (b4_b[fid] + b5_b[fid]) for fid in b4_b}
    avg45_n = {fid: 0.5 * (b4_n[fid] + b5_n[fid]) for fid in b4_n}
    max45_b = {fid: np.maximum(b4_b[fid], b5_b[fid]) for fid in b4_b}
    max45_n = {fid: np.maximum(b4_n[fid], b5_n[fid]) for fid in b4_n}

    base_b = {fid: split_and_veto_lines_with_prob_map(m2f_v3_b[fid], b2_b[fid], split_thr=0.25, max_gap=16, veto_thr=0.20) for fid in m2f_v3_b}
    base_n = {fid: split_and_veto_lines_with_prob_map(m2f_v3_n[fid], b2_n[fid], split_thr=0.25, max_gap=16, veto_thr=0.20) for fid in m2f_v3_n}

    b4_c55_b, b4_c55_n = decode_guard(b4_b, b4_n, 0.55)
    b5_c55_b, b5_c55_n = decode_guard(b5_b, b5_n, 0.55)
    avg_c55_b, avg_c55_n = decode_guard(avg45_b, avg45_n, 0.55)
    max_c55_b, max_c55_n = decode_guard(max45_b, max45_n, 0.55)

    report = {'schema': 'song_b5_ensemble_eval_v1', 'b4_ms_per_fr': round(b4_ms, 1), 'b5_ms_per_fr': round(b5_ms, 1), 'variants': {}}
    best_key, best_tag, best_pb, ref_pb = (-1.0, -1.0, 0), None, None, None

    def register(tag: str, pb: dict, pn: dict):
        nonlocal best_key, best_tag, best_pb, ref_pb
        res = eval_preds(sets, neg_rows, codex_refs, pb, pn)
        report['variants'][tag] = res
        print_res(tag, res)
        if tag == 'baseline_07407':
            ref_pb = pb
            am, cm = res['AGG_22FR'], res['ind12_codex']
            assert abs(am['f1'] - 0.7407407407407407) < 1e-4 and am['tp'] == 30 and am['fp'] == 8 and am['fn'] == 13, res
            assert abs(cm['f1'] - 0.7000) < 1e-4 and res['curb21_FP'] == 12, res
            report['baseline_repro_ok'] = True
        k = (res['AGG_22FR']['f1'], res['ind12_codex']['f1'], -res['curb21_FP'])
        if k > best_key:
            best_key, best_tag, best_pb = k, tag, pb

    # 0. Exact baseline 0.7407
    b0_b, b0_n = apply_rescue(base_b, base_n, b4_c55_b, b4_c55_n, 0.85)
    register('baseline_07407', b0_b, b0_n)

    # 1. B5 standalone (raw & M2F guard)
    for thr in (0.45, 0.55, 0.65, 0.70):
        register(
            f'B5_raw|t{thr:.2f}',
            {r['frame']: decode_lane_segments(b5_b[r['frame']] >= thr, b5_b[r['frame']], image_bgr=r['image'], return_meta=True) for r in blind_rows},
            {r['frame']: decode_lane_segments(b5_n[r['frame']] >= thr, b5_n[r['frame']], image_bgr=r['image'], return_meta=True) for r in neg_rows},
        )
        register(f'B5+M2F_guard|t{thr:.2f}', *decode_guard(b5_b, b5_n, thr))

    # 2. M2F v3 + B2 valley + B5 / avg(B4,B5) / max(B4,B5) rescue
    for name, cb, cn in (('B5', b5_c55_b, b5_c55_n), ('avg45', avg_c55_b, avg_c55_n), ('max45', max_c55_b, max_c55_n)):
        for rs in (0.75, 0.80, 0.85, 0.90):
            register(f'rescue|B2+{name}_s{rs:.2f}', *apply_rescue(base_b, base_n, cb, cn, rs))

    # 3. 5-model cascade: M2F v3 + B2 valley + B4(0.85) + B5(0.85/0.90)
    for rs in (0.80, 0.85, 0.90):
        register(f'cascade5|B2+B4(0.85)+B5({rs:.2f})', *apply_rescue(b0_b, b0_n, b5_c55_b, b5_c55_n, rs))

    # 4. M2F v3 + B5 valley-split/veto (and + B4/B5 rescue)
    for st in (0.20, 0.25, 0.35):
        vb = {fid: split_and_veto_lines_with_prob_map(m2f_v3_b[fid], b5_b[fid], split_thr=st, max_gap=16, veto_thr=0.20) for fid in m2f_v3_b}
        vn = {fid: split_and_veto_lines_with_prob_map(m2f_v3_n[fid], b5_n[fid], split_thr=st, max_gap=16, veto_thr=0.20) for fid in m2f_v3_n}
        register(f'v3+B5_valley(s{st:.2f})', vb, vn)
        register(f'v3+B5_valley(s{st:.2f})+B5_s0.85', *apply_rescue(vb, vn, b5_c55_b, b5_c55_n, 0.85))
        register(f'v3+B5_valley(s{st:.2f})+avg45_s0.85', *apply_rescue(vb, vn, avg_c55_b, avg_c55_n, 0.85))

    # 5. M2F v4 + B5 veto
    for vt in (0.15, 0.20, 0.25):
        register(
            f'v4+B5_veto(t{vt:.2f})',
            {fid: veto_lines_with_prob_map(m2f_v4_b[fid], b5_b[fid], veto_thr=vt) for fid in m2f_v4_b},
            {fid: veto_lines_with_prob_map(m2f_v4_n[fid], b5_n[fid], veto_thr=vt) for fid in m2f_v4_n},
        )

    # 6. B4+B5 standalone ensemble (+ M2F guard)
    register('standalone|avg45+M2Fg_t0.65', *decode_guard(avg45_b, avg45_n, 0.65))
    register('standalone|avg45+M2Fg_t0.70', *decode_guard(avg45_b, avg45_n, 0.70))

    report['best_variant'] = best_tag
    out_json = OUT_DIR / 'b5_ensemble_eval.json'
    out_json.write_text(json.dumps(report, indent=2) + '\n', encoding='utf-8')
    print(f'BEST STAGE 9: {best_tag} | AGG={best_key[0]:.4f} codex={best_key[1]:.4f} curb21={-best_key[2]} -> {out_json}', flush=True)

    vis_rows = []
    for r in blind_rows:
        if not r['gt']:
            continue
        fid = r['frame']
        vis_rows.append(np.hstack([
            draw_lines(r['image'], r['gt'], (255, 0, 255), f'{fid} GT'),
            draw_lines(r['image'], [it['points'] for it in ref_pb[fid]], (80, 225, 245), 'Current (0.7407)'),
            draw_lines(r['image'], [it['points'] for it in best_pb[fid]], (0, 255, 0), best_tag),
        ]))
    if vis_rows:
        vis_p = OUT_DIR / 'visual_compare_b5_ensemble.jpg'
        cv2.imwrite(str(vis_p), np.vstack(vis_rows), [int(cv2.IMWRITE_JPEG_QUALITY), 85])
        print(f'Saved visual comparison: {vis_p}', flush=True)


if __name__ == '__main__':
    main()
