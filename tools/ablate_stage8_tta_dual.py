#!/usr/bin/env python3
"""Stage 8.5 zero-training ablation: B4 hflip TTA, B4 road-crop multiscale, B4 dual-veto, B2 rescue."""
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

B2_WEIGHTS = ROOT / 'outputs/road_training/segformer_b2_lanes_v1/segformer_b2_lanes_best.pth'
B2_CFG = Path('/mnt/c/Users/27676/AI/hf_cache/segformer-b2-config')
B4_WEIGHTS = ROOT / 'outputs/road_training/segformer_b4_lanes_v1/segformer_b4_lanes_best.pth'
B4_CFG = Path('/mnt/c/Users/27676/AI/hf_cache/segformer-b4-config')
OUT_DIR = ROOT / 'outputs/road_training/segformer_b4_lanes_v1'
ROAD_Y0 = 162  # 0.30 * 540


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


def infer_b4_views(det: SegFormerLaneDetector, img: np.ndarray):
    w, h = SIZE
    orig = det.infer_prob(img, out_size=SIZE)
    flip_img = np.ascontiguousarray(img[:, ::-1, :])
    hf = 0.5 * (orig + np.ascontiguousarray(det.infer_prob(flip_img, out_size=SIZE)[:, ::-1]))
    crop_img = img[ROAD_Y0:, :, :]
    crop_p = det.infer_prob(crop_img, out_size=(w, h - ROAD_Y0))
    ms_avg = orig.copy()
    ms_avg[ROAD_Y0:, :] = 0.5 * (orig[ROAD_Y0:, :] + crop_p)
    ms_max = orig.copy()
    ms_max[ROAD_Y0:, :] = np.maximum(orig[ROAD_Y0:, :], crop_p)
    return orig, hf, ms_avg, ms_max


def main():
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

    t0 = time.perf_counter()
    b2_det = SegFormerLaneDetector(weights_path=B2_WEIGHTS, config_dir=B2_CFG)
    b2_b = {r['frame']: b2_det.infer_prob(r['image'], out_size=SIZE) for r in blind_rows}
    b2_n = {r['frame']: b2_det.infer_prob(r['image'], out_size=SIZE) for r in neg_rows}
    del b2_det; gc.collect(); torch.cuda.empty_cache()

    b4_det = SegFormerLaneDetector(weights_path=B4_WEIGHTS, config_dir=B4_CFG)
    b4o_b, b4h_b, b4a_b, b4m_b = {}, {}, {}, {}
    b4o_n, b4h_n, b4a_n, b4m_n = {}, {}, {}, {}
    for r in blind_rows:
        fid = r['frame']
        b4o_b[fid], b4h_b[fid], b4a_b[fid], b4m_b[fid] = infer_b4_views(b4_det, r['image'])
    for r in neg_rows:
        fid = r['frame']
        b4o_n[fid], b4h_n[fid], b4a_n[fid], b4m_n[fid] = infer_b4_views(b4_det, r['image'])
    del b4_det; gc.collect(); torch.cuda.empty_cache()

    ens = MapillaryEnsembleLaneDetector()
    m2f_v3_b, am_b, m2f_v3_n, am_n = {}, {}, {}, {}
    v3_kw = dict(semantic_guard=True, max_side_edge_thr=0.15, min_mean_prob=0.65, return_meta=True)
    for r in blind_rows:
        fid, img = r['frame'], r['image']
        sem = ens.semantic.infer_sem_tensor(img).float()
        pan = ens.panoptic.infer_sem_tensor(img).float()
        merged = 0.5 * (sem + pan)
        lp = merged[CLASS_LANE_GENERAL].clamp(0.0, 1.0).numpy()
        am = merged.argmax(dim=0).numpy().astype(np.int32)
        am_b[fid] = am
        m2f_v3_b[fid] = decode_lane_segments(am == CLASS_LANE_GENERAL, lp, am, img, **v3_kw)
    for r in neg_rows:
        fid, img = r['frame'], r['image']
        sem = ens.semantic.infer_sem_tensor(img).float()
        pan = ens.panoptic.infer_sem_tensor(img).float()
        merged = 0.5 * (sem + pan)
        lp = merged[CLASS_LANE_GENERAL].clamp(0.0, 1.0).numpy()
        am = merged.argmax(dim=0).numpy().astype(np.int32)
        am_n[fid] = am
        m2f_v3_n[fid] = decode_lane_segments(am == CLASS_LANE_GENERAL, lp, am, img, **v3_kw)
    del ens; gc.collect(); torch.cuda.empty_cache()
    print(f'[cache] all models cached in {time.perf_counter()-t0:.1f}s', flush=True)

    def decode_guard(pm_b, pm_n, mask_thr: float):
        cb = {r['frame']: decode_lane_segments(pm_b[r['frame']] >= mask_thr, pm_b[r['frame']], am_b[r['frame']], r['image'], semantic_guard=True, max_side_edge_thr=0.15, return_meta=True) for r in blind_rows}
        cn = {r['frame']: decode_lane_segments(pm_n[r['frame']] >= mask_thr, pm_n[r['frame']], am_n[r['frame']], r['image'], semantic_guard=True, max_side_edge_thr=0.15, return_meta=True) for r in neg_rows}
        return cb, cn

    base_b = {fid: split_and_veto_lines_with_prob_map(m2f_v3_b[fid], b2_b[fid], split_thr=0.25, max_gap=16, veto_thr=0.20) for fid in m2f_v3_b}
    base_n = {fid: split_and_veto_lines_with_prob_map(m2f_v3_n[fid], b2_n[fid], split_thr=0.25, max_gap=16, veto_thr=0.20) for fid in m2f_v3_n}

    b4o_c55_b, b4o_c55_n = decode_guard(b4o_b, b4o_n, 0.55)
    b4h_c55_b, b4h_c55_n = decode_guard(b4h_b, b4h_n, 0.55)
    b4a_c55_b, b4a_c55_n = decode_guard(b4a_b, b4a_n, 0.55)
    b4m_c55_b, b4m_c55_n = decode_guard(b4m_b, b4m_n, 0.55)
    b2_c65_b, b2_c65_n = decode_guard(b2_b, b2_n, 0.65)

    def apply_rescue(vb, vn, cb, cn, min_score: float):
        pb = {fid: merge_non_overlapping_rescue_lines(vb[fid], cb[fid], min_score=min_score, max_overlap=0.30, tol_px=10.0, img_size=SIZE) for fid in vb}
        pn = {fid: merge_non_overlapping_rescue_lines(vn[fid], cn[fid], min_score=min_score, max_overlap=0.30, tol_px=10.0, img_size=SIZE) for fid in vn}
        return pb, pn

    report = {'schema': 'song_stage8_5_tta_dual_ablation', 'variants': {}}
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

    # 0. Exact baseline
    register('baseline_07407', *apply_rescue(base_b, base_n, b4o_c55_b, b4o_c55_n, 0.85))

    # T1 & T2: B4 standalone (orig, hflip, roadcrop avg/max)
    for name, pm_b, pm_n in (('B4_orig', b4o_b, b4o_n), ('B4_hflip', b4h_b, b4h_n), ('B4_ms_avg', b4a_b, b4a_n), ('B4_ms_max', b4m_b, b4m_n)):
        sb, sn = decode_guard(pm_b, pm_n, 0.65)
        register(f'standalone|{name}+M2Fg_t0.65', sb, sn)

    # T1 & T2: B4 TTA/MS as rescue inside 4-model ensemble
    for name, cb, cn in (('B4_hflip', b4h_c55_b, b4h_c55_n), ('B4_ms_avg', b4a_c55_b, b4a_c55_n), ('B4_ms_max', b4m_c55_b, b4m_c55_n)):
        for rs in (0.80, 0.85):
            register(f'rescue|{name}_s{rs:.2f}', *apply_rescue(base_b, base_n, cb, cn, rs))

    # T3: Conservative B4 dual-veto on M2F lines (before B4 rescue)
    for bv in (0.05, 0.10, 0.15):
        dv_b = {fid: veto_lines_with_prob_map(base_b[fid], b4o_b[fid], veto_thr=bv) for fid in base_b}
        dv_n = {fid: veto_lines_with_prob_map(base_n[fid], b4o_n[fid], veto_thr=bv) for fid in base_n}
        register(f'T3_dualveto|bv{bv:.2f}+B4o_s0.85', *apply_rescue(dv_b, dv_n, b4o_c55_b, b4o_c55_n, 0.85))
        register(f'T3_dualveto|bv{bv:.2f}+B4h_s0.85', *apply_rescue(dv_b, dv_n, b4h_c55_b, b4h_c55_n, 0.85))
        register(f'T3_dualveto|bv{bv:.2f}+B4m_s0.85', *apply_rescue(dv_b, dv_n, b4m_c55_b, b4m_c55_n, 0.85))

    # T4: Complementary B2 high-conf rescue on top of best B4 rescue variants
    for base_tag, cb, cn in (('B4o_s0.85', b4o_c55_b, b4o_c55_n), ('B4h_s0.85', b4h_c55_b, b4h_c55_n), ('B4m_s0.85', b4m_c55_b, b4m_c55_n)):
        pb0, pn0 = apply_rescue(base_b, base_n, cb, cn, 0.85)
        for b2s in (0.85, 0.90):
            register(f'T4|{base_tag}+B2_s{b2s:.2f}', *apply_rescue(pb0, pn0, b2_c65_b, b2_c65_n, b2s))

    # T3 + T4 combined
    dv_b10 = {fid: veto_lines_with_prob_map(base_b[fid], b4o_b[fid], veto_thr=0.10) for fid in base_b}
    dv_n10 = {fid: veto_lines_with_prob_map(base_n[fid], b4o_n[fid], veto_thr=0.10) for fid in base_n}
    for base_tag, cb, cn in (('B4o_s0.85', b4o_c55_b, b4o_c55_n), ('B4h_s0.85', b4h_c55_b, b4h_c55_n), ('B4m_s0.85', b4m_c55_b, b4m_c55_n)):
        pb0, pn0 = apply_rescue(dv_b10, dv_n10, cb, cn, 0.85)
        for b2s in (0.85, 0.90):
            register(f'T3(0.10)+T4|{base_tag}+B2_s{b2s:.2f}', *apply_rescue(pb0, pn0, b2_c65_b, b2_c65_n, b2s))

    report['best_variant'] = best_tag
    out_json = OUT_DIR / 'tta_dual_ablation.json'
    out_json.write_text(json.dumps(report, indent=2) + '\n', encoding='utf-8')
    print(f'BEST STAGE 8.5: {best_tag} | AGG={best_key[0]:.4f} codex={best_key[1]:.4f} curb21={-best_key[2]} -> {out_json}', flush=True)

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
        vis_p = OUT_DIR / 'visual_compare_tta_dual.jpg'
        cv2.imwrite(str(vis_p), np.vstack(vis_rows), [int(cv2.IMWRITE_JPEG_QUALITY), 85])
        print(f'Saved visual comparison: {vis_p}', flush=True)


if __name__ == '__main__':
    main()
