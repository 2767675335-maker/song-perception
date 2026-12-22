#!/usr/bin/env python3
"""Controlled Phase 1 ablation: overexposure-recovery dual-view TTA on locked 0.7500 champion."""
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

from eval_segformer_lanes import KITTI_IMG, SIZE, load_blind_set
from evaluate_lane_holdout import counts, metrics, rasterize
from src.models.lane_adaptive import classify_lighting
from src.models.lane_mapillary import (
    CLASS_LANE_GENERAL,
    MapillaryEnsembleLaneDetector,
    decode_lane_segments,
)
from src.models.lane_segformer import (
    SegFormerLaneDetector,
    merge_non_overlapping_rescue_lines,
    split_and_veto_lines_with_prob_map,
)

B2_W = ROOT / 'outputs/road_training/segformer_b2_lanes_v1/segformer_b2_lanes_best.pth'
B2_C = Path('/mnt/c/Users/27676/AI/hf_cache/segformer-b2-config')
B4_W = ROOT / 'outputs/road_training/segformer_b4_lanes_v1/segformer_b4_lanes_best.pth'
B4_C = Path('/mnt/c/Users/27676/AI/hf_cache/segformer-b4-config')
B5_W = ROOT / 'outputs/road_training/segformer_b5_lanes_v1/segformer_b5_lanes_best.pth'
B5_C = Path('/mnt/c/Users/27676/AI/hf_cache/segformer-b5-config')
OUT_JSON = ROOT / 'outputs/road_training/segformer_b5_lanes_v1/overexposure_tta_ablation.json'


def make_clahe_lab(bgr: np.ndarray, clip_limit: float = 3.0) -> np.ndarray:
    lab = cv2.cvtColor(bgr, cv2.COLOR_BGR2LAB)
    l_ch, a_ch, b_ch = cv2.split(lab)
    clahe = cv2.createCLAHE(clipLimit=clip_limit, tileGridSize=(8, 8))
    return cv2.cvtColor(cv2.merge([clahe.apply(l_ch), a_ch, b_ch]), cv2.COLOR_LAB2BGR)


def make_gamma_16_clahe(bgr: np.ndarray) -> np.ndarray:
    lut = np.clip(((np.arange(256, dtype=np.float32) / 255.0) ** 1.6) * 255.0, 0, 255).astype(np.uint8)
    lab = cv2.cvtColor(bgr, cv2.COLOR_BGR2LAB)
    l_ch, a_ch, b_ch = cv2.split(lab)
    clahe = cv2.createCLAHE(clipLimit=2.5, tileGridSize=(8, 8))
    l_enh = clahe.apply(cv2.LUT(l_ch, lut))
    return cv2.cvtColor(cv2.merge([l_enh, a_ch, b_ch]), cv2.COLOR_LAB2BGR)


def make_gamma_20(bgr: np.ndarray) -> np.ndarray:
    lut = np.clip(((np.arange(256, dtype=np.float32) / 255.0) ** 2.0) * 255.0, 0, 255).astype(np.uint8)
    return cv2.LUT(bgr, lut)


TRANSFORMS = {
    'orig': lambda im: im,
    'clahe_lab': make_clahe_lab,
    'gamma_16': make_gamma_16_clahe,
    'gamma_20': make_gamma_20,
}


def eval_preds(sets, neg_rows, codex_refs, pb: dict, pn: dict) -> tuple[dict, dict]:
    agg = Counter()
    codex_tot = Counter()
    by_set = {}
    per_frame = {}
    for sname, rows in sets:
        sc = Counter()
        for r in rows:
            fid = r['frame']
            segs = [it['points'] for it in pb[fid]]
            c = counts(rasterize(segs), r['ref'])
            sc.update(c)
            agg.update(c)
            per_frame[fid] = {'set': sname, 'tp': int(c['tp']), 'fp': int(c['fp']), 'fn': int(c['fn'])}
            if sname == 'ind12' and fid in codex_refs:
                codex_tot.update(counts(rasterize(segs), codex_refs[fid]))
        by_set[sname] = metrics(sc)
    neg_fp = sum(len(pn[r['frame']]) for r in neg_rows)
    return {'AGG_22FR': metrics(agg), 'ind12_codex': metrics(codex_tot), 'curb21_FP': int(neg_fp), 'by_set': by_set}, per_frame


def print_res(tag: str, res: dict) -> None:
    am, cm, bs = res['AGG_22FR'], res['ind12_codex'], res['by_set']
    gate = ' *** PASSES GATE ***' if (am['f1'] > 0.75 + 1e-6 and cm['f1'] >= 0.75 - 1e-6 and res['curb21_FP'] <= 12) else ''
    print(
        f"[{tag:44s}] AGG={am['f1']:.4f} (P={am['precision']:.3f} R={am['recall']:.3f} "
        f"{am['tp']}/{am['fp']}/{am['fn']}) | codex={cm['f1']:.4f} | curb21={res['curb21_FP']:2d} "
        f"| ind={bs['ind12']['f1']:.3f} six={bs['six6']['f1']:.3f} res={bs['res4']['f1']:.3f}{gate}",
        flush=True,
    )


def main():
    OUT_JSON.parent.mkdir(parents=True, exist_ok=True)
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

    luma_b = {r['frame']: classify_lighting(r['image'])['road_luma'] for r in blind_rows}
    luma_n = {r['frame']: classify_lighting(r['image'])['road_luma'] for r in neg_rows}

    imgs_b = {tname: {r['frame']: fn(r['image']) for r in blind_rows} for tname, fn in TRANSFORMS.items()}
    imgs_n = {tname: {r['frame']: fn(r['image']) for r in neg_rows} for tname, fn in TRANSFORMS.items()}

    def cache_seg_views(w, c, label, view_names):
        det = SegFormerLaneDetector(weights_path=w, config_dir=c)
        t0 = time.perf_counter()
        out_b, out_n = {}, {}
        for v in view_names:
            out_b[v] = {r['frame']: det.infer_prob(imgs_b[v][r['frame']], out_size=SIZE) for r in blind_rows}
            out_n[v] = {r['frame']: det.infer_prob(imgs_n[v][r['frame']], out_size=SIZE) for r in neg_rows}
        dt = time.perf_counter() - t0
        print(f'[{label}] cached views {list(view_names)} in {dt:.1f}s', flush=True)
        del det; gc.collect(); torch.cuda.empty_cache()
        return out_b, out_n

    b2_b_all, b2_n_all = cache_seg_views(B2_W, B2_C, 'B2', ['orig'])
    b4_b_all, b4_n_all = cache_seg_views(B4_W, B4_C, 'B4', list(TRANSFORMS.keys()))
    b5_b_all, b5_n_all = cache_seg_views(B5_W, B5_C, 'B5', list(TRANSFORMS.keys()))

    ens = MapillaryEnsembleLaneDetector()
    m2f_v3_b, am_b, m2f_v3_n, am_n = {}, {}, {}, {}
    v3_kw = dict(semantic_guard=True, max_side_edge_thr=0.15, min_mean_prob=0.65, return_meta=True)
    for r in blind_rows:
        fid, img = r['frame'], r['image']
        merged = 0.5 * (ens.semantic.infer_sem_tensor(img).float() + ens.panoptic.infer_sem_tensor(img).float())
        lp = merged[CLASS_LANE_GENERAL].clamp(0.0, 1.0).numpy()
        am = merged.argmax(dim=0).numpy().astype(np.int32)
        am_b[fid] = am
        m2f_v3_b[fid] = decode_lane_segments(am == CLASS_LANE_GENERAL, lp, am, img, **v3_kw)
    for r in neg_rows:
        fid, img = r['frame'], r['image']
        merged = 0.5 * (ens.semantic.infer_sem_tensor(img).float() + ens.panoptic.infer_sem_tensor(img).float())
        lp = merged[CLASS_LANE_GENERAL].clamp(0.0, 1.0).numpy()
        am = merged.argmax(dim=0).numpy().astype(np.int32)
        am_n[fid] = am
        m2f_v3_n[fid] = decode_lane_segments(am == CLASS_LANE_GENERAL, lp, am, img, **v3_kw)
    del ens; gc.collect(); torch.cuda.empty_cache()

    base_b = {fid: split_and_veto_lines_with_prob_map(m2f_v3_b[fid], b2_b_all['orig'][fid], split_thr=0.25, max_gap=16, veto_thr=0.20) for fid in m2f_v3_b}
    base_n = {fid: split_and_veto_lines_with_prob_map(m2f_v3_n[fid], b2_n_all['orig'][fid], split_thr=0.25, max_gap=16, veto_thr=0.20) for fid in m2f_v3_n}

    avg45_b = {v: {fid: 0.5 * (b4_b_all[v][fid] + b5_b_all[v][fid]) for fid in b4_b_all[v]} for v in TRANSFORMS}
    avg45_n = {v: {fid: 0.5 * (b4_n_all[v][fid] + b5_n_all[v][fid]) for fid in b4_n_all[v]} for v in TRANSFORMS}

    def run_rescue(pm_b, pm_n, min_score: float = 0.85, mask_thr: float = 0.55):
        pb, pn = {}, {}
        for r in blind_rows:
            fid = r['frame']
            cand = decode_lane_segments(pm_b[fid] >= mask_thr, pm_b[fid], am_b[fid], r['image'], semantic_guard=True, max_side_edge_thr=0.15, return_meta=True)
            pb[fid] = merge_non_overlapping_rescue_lines(base_b[fid], cand, min_score=min_score, max_overlap=0.30, tol_px=10.0, img_size=SIZE)
        for r in neg_rows:
            fid = r['frame']
            cand = decode_lane_segments(pm_n[fid] >= mask_thr, pm_n[fid], am_n[fid], r['image'], semantic_guard=True, max_side_edge_thr=0.15, return_meta=True)
            pn[fid] = merge_non_overlapping_rescue_lines(base_n[fid], cand, min_score=min_score, max_overlap=0.30, tol_px=10.0, img_size=SIZE)
        return eval_preds(sets, neg_rows, codex_refs, pb, pn)

    report = {
        'schema': 'song_overexposure_tta_ablation_v1',
        'road_luma_blind': luma_b,
        'variants': {},
        'gate_passers': [],
    }

    # Exact baseline verification
    base_res, base_pf = run_rescue(avg45_b['orig'], avg45_n['orig'], min_score=0.85)
    report['variants']['baseline_07500'] = base_res
    report['baseline_per_frame'] = base_pf
    print_res('baseline_07500', base_res)
    am0, cm0 = base_res['AGG_22FR'], base_res['ind12_codex']
    assert abs(am0['f1'] - 0.7500) < 1e-4 and am0['tp'] == 30 and am0['fp'] == 7 and am0['fn'] == 13, base_res
    assert abs(cm0['f1'] - 0.7500) < 1e-4 and base_res['curb21_FP'] == 12, base_res
    report['baseline_repro_ok'] = True

    print('\n--- Per-frame diagnostic on baseline_07500 (FP > 0 or FN > 0) ---', flush=True)
    print(f"{'frame':10s} | {'set':6s} | {'road_luma':9s} | TP/FP/FN", flush=True)
    for fid, info in sorted(base_pf.items(), key=lambda kv: (-(kv[1]['fn'] + kv[1]['fp']), -luma_b[kv[0]])):
        if info['fp'] > 0 or info['fn'] > 0:
            print(f"{fid:10s} | {info['set']:6s} | {luma_b[fid]:9.2f} | {info['tp']}/{info['fp']}/{info['fn']}", flush=True)
    print('', flush=True)

    def register(tag: str, pm_b, pm_n, min_score: float):
        res, pf = run_rescue(pm_b, pm_n, min_score=min_score)
        report['variants'][tag] = res
        print_res(tag, res)
        am, cm = res['AGG_22FR'], res['ind12_codex']
        if am['f1'] > 0.75 + 1e-6 and cm['f1'] >= 0.75 - 1e-6 and res['curb21_FP'] <= 12:
            diff = {
                fid: {'base': [base_pf[fid]['tp'], base_pf[fid]['fp'], base_pf[fid]['fn']],
                      'new': [pf[fid]['tp'], pf[fid]['fp'], pf[fid]['fn']],
                      'road_luma': luma_b[fid]}
                for fid in pf
                if (pf[fid]['tp'], pf[fid]['fp'], pf[fid]['fn']) != (base_pf[fid]['tp'], base_pf[fid]['fp'], base_pf[fid]['fn'])
            }
            report['gate_passers'].append({'tag': tag, 'metrics': res, 'per_frame_diff': diff})
            print(f'   -> diff vs 0.7500: {diff}', flush=True)

    for tname in ('clahe_lab', 'gamma_16', 'gamma_20'):
        g_avg_b = {fid: 0.5 * (avg45_b['orig'][fid] + avg45_b[tname][fid]) for fid in avg45_b['orig']}
        g_avg_n = {fid: 0.5 * (avg45_n['orig'][fid] + avg45_n[tname][fid]) for fid in avg45_n['orig']}
        for rs in (0.80, 0.85):
            register(f'global_avg|{tname}|s{rs:.2f}', g_avg_b, g_avg_n, rs)

        for bthr in (115.0, 125.0, 135.0):
            bm_b = {fid: np.maximum(avg45_b['orig'][fid], avg45_b[tname][fid]) if luma_b[fid] >= bthr else avg45_b['orig'][fid] for fid in avg45_b['orig']}
            bm_n = {fid: np.maximum(avg45_n['orig'][fid], avg45_n[tname][fid]) if luma_n[fid] >= bthr else avg45_n['orig'][fid] for fid in avg45_n['orig']}
            ba_b = {fid: 0.5 * (avg45_b['orig'][fid] + avg45_b[tname][fid]) if luma_b[fid] >= bthr else avg45_b['orig'][fid] for fid in avg45_b['orig']}
            ba_n = {fid: 0.5 * (avg45_n['orig'][fid] + avg45_n[tname][fid]) if luma_n[fid] >= bthr else avg45_n['orig'][fid] for fid in avg45_n['orig']}
            for rs in (0.80, 0.85):
                register(f'bright_max|{tname}|L{int(bthr)}|s{rs:.2f}', bm_b, bm_n, rs)
                register(f'bright_avg|{tname}|L{int(bthr)}|s{rs:.2f}', ba_b, ba_n, rs)

    OUT_JSON.write_text(json.dumps(report, indent=2) + '\n', encoding='utf-8')
    print(f'\nSaved: {OUT_JSON} (gate_passers={len(report["gate_passers"])})', flush=True)


if __name__ == '__main__':
    main()
