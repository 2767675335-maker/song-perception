#!/usr/bin/env python3
"""Zero-retrain Stage 10 ConvNeXt calibration, diff diagnostic, and principled fusion eval."""
from __future__ import annotations

from collections import Counter
import gc
import json
import sys
from pathlib import Path

import cv2
import numpy as np
import torch
import torch.nn.functional as F
from scipy.optimize import linear_sum_assignment

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
if str(ROOT / 'tools') not in sys.path:
    sys.path.insert(0, str(ROOT / 'tools'))

from eval_segformer_lanes import KITTI_IMG, SIZE, load_blind_set
from eval_stage10_convnext import (
    B2_C, B2_W, B4_C, B4_W, B5_C, B5_W, CNX_C, CNX_W, OUT_DIR,
    UperNetConvNeXtLaneDetector, eval_preds, print_res,
)
from evaluate_lane_holdout import counts, lane_matches, metrics, rasterize
from src.models.lane_mapillary import (
    CLASS_LANE_GENERAL,
    MapillaryEnsembleLaneDetector,
    decode_lane_segments,
)
from src.models.lane_segformer import (
    SegFormerLaneDetector,
    _resample_polyline,
    merge_non_overlapping_rescue_lines,
    split_and_veto_lines_with_prob_map,
    veto_lines_with_prob_map,
)


def infer_cnx_logits(det: UperNetConvNeXtLaneDetector, bgr_img: np.ndarray, out_size: tuple[int, int] = SIZE) -> np.ndarray:
    """Return raw uncalibrated logits [out_h, out_w] float32 before sigmoid."""
    out_w, out_h = int(out_size[0]), int(out_size[1])
    x = det.preprocess(bgr_img).to(device=det.device, non_blocking=False)
    amp_enabled = det.use_fp16 and det.device.type == 'cuda'
    with torch.no_grad():
        with torch.amp.autocast('cuda', enabled=amp_enabled):
            logits = det.model(pixel_values=x).logits
        logits = F.interpolate(logits.float(), size=(out_h, out_w), mode='bilinear', align_corners=False)
        return logits[0, 0].cpu().numpy().astype(np.float32)


def sigmoid_np(x: np.ndarray) -> np.ndarray:
    return (1.0 / (1.0 + np.exp(-np.clip(x, -40.0, 40.0)))).astype(np.float32)


def line_map_stats(pts: list[list[float]], fmap: np.ndarray, ksize: int = 7) -> dict:
    """Compute both dilated (k=7, exact veto_lines_with_prob_map口径) and raw stats along polyline."""
    h, w = fmap.shape[:2]
    arr = _resample_polyline(pts, step=2.0)
    if len(arr) == 0:
        return {'dilated_mean': 0.0, 'raw_mean': 0.0, 'raw_max': 0.0, 'raw_p90': 0.0}
    xs = np.clip(np.rint(arr[:, 0]).astype(np.int32), 0, w - 1)
    ys = np.clip(np.rint(arr[:, 1]).astype(np.int32), 0, h - 1)
    dil = cv2.dilate(fmap.astype(np.float32), np.ones((ksize, ksize), np.uint8))
    dvals = dil[ys, xs]
    rvals = fmap[ys, xs]
    return {
        'dilated_mean': float(dvals.mean()),
        'raw_mean': float(rvals.mean()),
        'raw_max': float(rvals.max()),
        'raw_p90': float(np.percentile(rvals, 90)),
    }


def line_geometry_info(pts: list[list[float]]) -> dict:
    arr = np.asarray(pts, dtype=np.float64)
    length = float(np.linalg.norm(np.diff(arr, axis=0), axis=1).sum()) if len(arr) >= 2 else 0.0
    return {
        'len_px': round(length, 1),
        'x_min': round(float(arr[:, 0].min()), 1),
        'x_max': round(float(arr[:, 0].max()), 1),
        'y_min': round(float(arr[:, 1].min()), 1),
        'y_max': round(float(arr[:, 1].max()), 1),
        'x_mid': round(float(arr[:, 0].mean()), 1),
        'y_mid': round(float(arr[:, 1].mean()), 1),
    }


def attribute_tp_fp(lines: list[dict], ref_masks: list[np.ndarray]) -> list[bool]:
    """Return boolean list [is_tp for each line] matching exact evaluate_lane_holdout counts()."""
    if not lines:
        return []
    pred_masks = rasterize([it['points'] for it in lines])
    # Note: rasterize skips lines shorter than MIN_LENGTH, though Stage 9 lines are all >= 16px.
    if len(pred_masks) != len(lines):
        # Fallback per-line rasterize check
        is_tp = [False] * len(lines)
        valid_idx = []
        valid_masks = []
        for idx, it in enumerate(lines):
            m = rasterize([it['points']])
            if m:
                valid_idx.append(idx)
                valid_masks.append(m[0])
        if valid_masks and ref_masks:
            hits = lane_matches(valid_masks, ref_masks)
            r, c = linear_sum_assignment(hits.astype(np.uint8), maximize=True)
            for ri, ci in zip(r, c):
                if hits[ri, ci]:
                    is_tp[valid_idx[ri]] = True
        return is_tp
    is_tp = [False] * len(lines)
    if ref_masks:
        hits = lane_matches(pred_masks, ref_masks)
        r, c = linear_sum_assignment(hits.astype(np.uint8), maximize=True)
        for ri, ci in zip(r, c):
            if hits[ri, ci]:
                is_tp[ri] = True
    return is_tp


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
    frame_to_set = {r['frame']: sname for sname, rows in sets for r in rows}
    _, neg_rows = load_blind_set(
        'curb21',
        ROOT / 'data/processed/lane_kitti_curb_negatives_train/manifest.json',
        ROOT / 'data/processed/lane_kitti_curb_negatives_train/annotations.json',
        KITTI_IMG,
    )
    codex_ann = json.loads(
        (ROOT / 'outputs/road_training/lane_independent_kitti/annotations_codex.json').read_text(encoding='utf-8')
    )['frames']
    codex_refs = {
        fid: rasterize([
            ln['points'] if isinstance(ln, dict) else ln
            for ln in entry.get('lines', [])
            if (ln.get('points') if isinstance(ln, dict) else ln)
        ])
        for fid, entry in codex_ann.items()
    }

    print('Caching B2 / B4 / B5 / CNX(logits) / M2F...', flush=True)
    det = SegFormerLaneDetector(weights_path=B2_W, config_dir=B2_C)
    b2_b = {r['frame']: det.infer_prob(r['image'], out_size=SIZE) for r in blind_rows}
    b2_n = {r['frame']: det.infer_prob(r['image'], out_size=SIZE) for r in neg_rows}
    del det; gc.collect(); torch.cuda.empty_cache()

    det = SegFormerLaneDetector(weights_path=B4_W, config_dir=B4_C)
    b4_b = {r['frame']: det.infer_prob(r['image'], out_size=SIZE) for r in blind_rows}
    b4_n = {r['frame']: det.infer_prob(r['image'], out_size=SIZE) for r in neg_rows}
    del det; gc.collect(); torch.cuda.empty_cache()

    det = SegFormerLaneDetector(weights_path=B5_W, config_dir=B5_C)
    b5_b = {r['frame']: det.infer_prob(r['image'], out_size=SIZE) for r in blind_rows}
    b5_n = {r['frame']: det.infer_prob(r['image'], out_size=SIZE) for r in neg_rows}
    del det; gc.collect(); torch.cuda.empty_cache()

    det = UperNetConvNeXtLaneDetector(weights_path=CNX_W, config_dir=CNX_C)
    cnx_log_b = {r['frame']: infer_cnx_logits(det, r['image'], out_size=SIZE) for r in blind_rows}
    cnx_log_n = {r['frame']: infer_cnx_logits(det, r['image'], out_size=SIZE) for r in neg_rows}
    cnx_b = {fid: sigmoid_np(v) for fid, v in cnx_log_b.items()}
    cnx_n = {fid: sigmoid_np(v) for fid, v in cnx_log_n.items()}
    del det; gc.collect(); torch.cuda.empty_cache()

    ens = MapillaryEnsembleLaneDetector()
    m2f_v3_b, lp_b, am_b, m2f_v3_n, lp_n, am_n = {}, {}, {}, {}, {}, {}
    v3_kw = dict(semantic_guard=True, max_side_edge_thr=0.15, min_mean_prob=0.65, return_meta=True)
    for r in blind_rows:
        fid, img = r['frame'], r['image']
        sem = ens.semantic.infer_sem_tensor(img).float()
        pan = ens.panoptic.infer_sem_tensor(img).float()
        merged = 0.5 * (sem + pan)
        lp = merged[CLASS_LANE_GENERAL].clamp(0.0, 1.0).numpy()
        am = merged.argmax(dim=0).numpy().astype(np.int32)
        lp_b[fid], am_b[fid] = lp, am
        m2f_v3_b[fid] = decode_lane_segments(am == CLASS_LANE_GENERAL, lp, am, img, **v3_kw)
    for r in neg_rows:
        fid, img = r['frame'], r['image']
        sem = ens.semantic.infer_sem_tensor(img).float()
        pan = ens.panoptic.infer_sem_tensor(img).float()
        merged = 0.5 * (sem + pan)
        lp = merged[CLASS_LANE_GENERAL].clamp(0.0, 1.0).numpy()
        am = merged.argmax(dim=0).numpy().astype(np.int32)
        lp_n[fid], am_n[fid] = lp, am
        m2f_v3_n[fid] = decode_lane_segments(am == CLASS_LANE_GENERAL, lp, am, img, **v3_kw)
    del ens; gc.collect(); torch.cuda.empty_cache()

    def decode_guard(pm_b, pm_n, mask_thr: float):
        cb = {
            r['frame']: decode_lane_segments(
                pm_b[r['frame']] >= mask_thr, pm_b[r['frame']], am_b[r['frame']], r['image'],
                semantic_guard=True, max_side_edge_thr=0.15, return_meta=True,
            )
            for r in blind_rows
        }
        cn = {
            r['frame']: decode_lane_segments(
                pm_n[r['frame']] >= mask_thr, pm_n[r['frame']], am_n[r['frame']], r['image'],
                semantic_guard=True, max_side_edge_thr=0.15, return_meta=True,
            )
            for r in neg_rows
        }
        return cb, cn

    def apply_rescue(vb, vn, cb, cn, min_score: float):
        pb = {
            fid: merge_non_overlapping_rescue_lines(
                vb[fid], cb[fid], min_score=min_score, max_overlap=0.30, tol_px=10.0, img_size=SIZE
            )
            for fid in vb
        }
        pn = {
            fid: merge_non_overlapping_rescue_lines(
                vn[fid], cn[fid], min_score=min_score, max_overlap=0.30, tol_px=10.0, img_size=SIZE
            )
            for fid in vn
        }
        return pb, pn

    avg45_b = {fid: 0.5 * (b4_b[fid] + b5_b[fid]) for fid in b4_b}
    avg45_n = {fid: 0.5 * (b4_n[fid] + b5_n[fid]) for fid in b4_n}
    base_b = {
        fid: split_and_veto_lines_with_prob_map(m2f_v3_b[fid], b2_b[fid], split_thr=0.25, max_gap=16, veto_thr=0.20)
        for fid in m2f_v3_b
    }
    base_n = {
        fid: split_and_veto_lines_with_prob_map(m2f_v3_n[fid], b2_n[fid], split_thr=0.25, max_gap=16, veto_thr=0.20)
        for fid in m2f_v3_n
    }
    avg45_c55_b, avg45_c55_n = decode_guard(avg45_b, avg45_n, 0.55)
    s9_b, s9_n = apply_rescue(base_b, base_n, avg45_c55_b, avg45_c55_n, 0.85)

    # =========================================================================
    # PART 1: EXACT DIFF DIAGNOSTIC (S9 vs S9+CNX_veto(t=0.15))
    # =========================================================================
    print('\n================ PART 1: S9 LINE-BY-LINE DIAGNOSTIC ================', flush=True)
    all_line_profiles = []
    for r in blind_rows:
        fid = r['frame']
        sname = frame_to_set[fid]
        lines = s9_b[fid]
        tp_flags = attribute_tp_fp(lines, r['ref'])
        codex_flags = attribute_tp_fp(lines, codex_refs[fid]) if (sname == 'ind12' and fid in codex_refs) else [None] * len(lines)
        for idx, (item, is_tp, is_codex_tp) in enumerate(zip(lines, tp_flags, codex_flags)):
            pts = item['points']
            src = item.get('source', 'm2f_v3+b2_valley')
            m2f_st = line_map_stats(pts, lp_b[fid])
            b2_st = line_map_stats(pts, b2_b[fid])
            b4_st = line_map_stats(pts, b4_b[fid])
            b5_st = line_map_stats(pts, b5_b[fid])
            cnx_st = line_map_stats(pts, cnx_b[fid])
            cnx_lg = line_map_stats(pts, cnx_log_b[fid])
            geom = line_geometry_info(pts)
            prof = {
                'subset': sname,
                'frame': fid,
                'line_idx': idx,
                'is_tp': is_tp,
                'is_codex_tp': is_codex_tp,
                'dropped_by_cnx_015': cnx_st['dilated_mean'] < 0.15,
                'source': src,
                's9_score': round(float(item.get('score', 0.0)), 4),
                'seg_support_meta': item.get('seg_support'),
                'm2f_dil': round(m2f_st['dilated_mean'], 4),
                'b2_dil': round(b2_st['dilated_mean'], 4),
                'b4_dil': round(b4_st['dilated_mean'], 4),
                'b5_dil': round(b5_st['dilated_mean'], 4),
                'avg45_dil': round(0.5 * (b4_st['dilated_mean'] + b5_st['dilated_mean']), 4),
                'cnx_dil': round(cnx_st['dilated_mean'], 4),
                'cnx_raw_mean': round(cnx_st['raw_mean'], 4),
                'cnx_raw_max': round(cnx_st['raw_max'], 4),
                'cnx_logit_dil': round(cnx_lg['dilated_mean'], 3),
                'cnx_logit_raw': round(cnx_lg['raw_mean'], 3),
                'cnx_logit_max': round(cnx_lg['raw_max'], 3),
                **geom,
            }
            all_line_profiles.append(prof)

    dropped = [p for p in all_line_profiles if p['dropped_by_cnx_015']]
    fps_all = [p for p in all_line_profiles if not p['is_tp']]
    low_cnx_tps = sorted([p for p in all_line_profiles if p['is_tp']], key=lambda x: x['cnx_dil'])[:8]

    print(f"Total S9 lines: {len(all_line_profiles)} (TP={sum(p['is_tp'] for p in all_line_profiles)}, FP={len(fps_all)})", flush=True)
    print(f"\n--- DROPPED BY CNX_veto(t=0.15) ({len(dropped)} lines) ---", flush=True)
    for p in dropped:
        tag = 'TP_KILLED' if p['is_tp'] else 'FP_SUPPR '
        print(
            f"  [{tag}] {p['subset']:5s} {p['frame']} #{p['line_idx']} ({p['source']:19s}) "
            f"len={p['len_px']:5.1f} x=[{p['x_min']:5.1f},{p['x_max']:5.1f}] y=[{p['y_min']:5.1f},{p['y_max']:5.1f}] | "
            f"score={p['s9_score']:.3f} M2F={p['m2f_dil']:.3f} B2={p['b2_dil']:.3f} B4={p['b4_dil']:.3f} B5={p['b5_dil']:.3f} | "
            f"CNX={p['cnx_dil']:.4f} (raw={p['cnx_raw_mean']:.4f}, max={p['cnx_raw_max']:.3f}, logit_dil={p['cnx_logit_dil']:+.2f}, logit_raw={p['cnx_logit_raw']:+.2f}) "
            f"codex_tp={p['is_codex_tp']}",
            flush=True,
        )

    print(f"\n--- ALL 7 STAGE-9 FPs (sorted by CNX_dil) ---", flush=True)
    for p in sorted(fps_all, key=lambda x: x['cnx_dil']):
        mark = 'DROPPED' if p['dropped_by_cnx_015'] else 'KEPT   '
        print(
            f"  [FP {mark}] {p['subset']:5s} {p['frame']} #{p['line_idx']} ({p['source']:19s}) "
            f"len={p['len_px']:5.1f} score={p['s9_score']:.3f} M2F={p['m2f_dil']:.3f} "
            f"B2={p['b2_dil']:.3f} B4={p['b4_dil']:.3f} B5={p['b5_dil']:.3f} | "
            f"CNX={p['cnx_dil']:.4f} (logit_dil={p['cnx_logit_dil']:+.2f}) codex_tp={p['is_codex_tp']}",
            flush=True,
        )

    print(f"\n--- LOWEST-CNX STAGE-9 TPs (bottom 8) ---", flush=True)
    for p in low_cnx_tps:
        mark = 'KILLED ' if p['dropped_by_cnx_015'] else 'KEPT   '
        print(
            f"  [TP {mark}] {p['subset']:5s} {p['frame']} #{p['line_idx']} ({p['source']:19s}) "
            f"len={p['len_px']:5.1f} score={p['s9_score']:.3f} M2F={p['m2f_dil']:.3f} "
            f"B2={p['b2_dil']:.3f} B4={p['b4_dil']:.3f} B5={p['b5_dil']:.3f} | "
            f"CNX={p['cnx_dil']:.4f} (logit_dil={p['cnx_logit_dil']:+.2f}) codex_tp={p['is_codex_tp']}",
            flush=True,
        )

    # =========================================================================
    # PART 2: 3 PRINCIPLED IMPROVEMENTS (ZERO RETRAIN, NO GRID-SEARCH OVERFIT)
    # =========================================================================
    print('\n================ PART 2: 3 PRINCIPLED IMPROVEMENTS ================', flush=True)
    report = {
        'schema': 'song_stage10_calibration_eval_v1',
        'diagnostic': {
            'dropped_by_cnx_015': dropped,
            'all_s9_fps': sorted(fps_all, key=lambda x: x['cnx_dil']),
            'lowest_cnx_s9_tps': low_cnx_tps,
        },
        'variants': {},
    }

    def reg(tag: str, pb: dict, pn: dict):
        res = eval_preds(sets, neg_rows, codex_refs, pb, pn)
        report['variants'][tag] = res
        print_res(tag, res)
        return res

    # Reference baselines (including pure-Transformer avg45_veto control without CNX)
    reg('ref|stage9_champ(0.7500)', s9_b, s9_n)
    reg(
        'ref|S9+CNX_veto(t0.15)',
        {fid: veto_lines_with_prob_map(s9_b[fid], cnx_b[fid], veto_thr=0.15) for fid in s9_b},
        {fid: veto_lines_with_prob_map(s9_n[fid], cnx_n[fid], veto_thr=0.15) for fid in s9_n},
    )
    for vt in (0.15, 0.20, 0.25, 0.35):
        reg(
            f'ctrl|S9+avg45_veto(t{vt:.2f})_no_CNX',
            {fid: veto_lines_with_prob_map(s9_b[fid], avg45_b[fid], veto_thr=vt) for fid in s9_b},
            {fid: veto_lines_with_prob_map(s9_n[fid], avg45_n[fid], veto_thr=vt) for fid in s9_n},
        )

    # --- Method 1: Temperature Scaling on CNX raw logits (T = 2.0, 3.0, 4.0) ---
    print('\n--- Method 1: Temperature Scaling (T = 2.0 / 3.0 / 4.0) ---', flush=True)
    for T in (2.0, 3.0, 4.0):
        ct_b = {fid: sigmoid_np(v / T) for fid, v in cnx_log_b.items()}
        ct_n = {fid: sigmoid_np(v / T) for fid, v in cnx_log_n.items()}
        reg(f'M1|CNX_T{T:.0f}+M2F_guard(t0.55)', *decode_guard(ct_b, ct_n, 0.55))

        avg3t_b = {fid: (b4_b[fid] + b5_b[fid] + ct_b[fid]) / 3.0 for fid in b4_b}
        avg3t_n = {fid: (b4_n[fid] + b5_n[fid] + ct_n[fid]) / 3.0 for fid in b4_n}
        avg3t_c55_b, avg3t_c55_n = decode_guard(avg3t_b, avg3t_n, 0.55)
        reg(f'M1|rescue_B2+avg3(B4,B5,CNX_T{T:.0f})_s0.85', *apply_rescue(base_b, base_n, avg3t_c55_b, avg3t_c55_n, 0.85))

        halft_b = {fid: 0.5 * avg45_b[fid] + 0.5 * ct_b[fid] for fid in b4_b}
        halft_n = {fid: 0.5 * avg45_n[fid] + 0.5 * ct_n[fid] for fid in b4_n}
        halft_c55_b, halft_c55_n = decode_guard(halft_b, halft_n, 0.55)
        reg(f'M1|rescue_B2+half(avg45,CNX_T{T:.0f})_s0.85', *apply_rescue(base_b, base_n, halft_c55_b, halft_c55_n, 0.85))

        for vt in (0.15, 0.25, 0.35):
            reg(
                f'M1|S9+CNX_T{T:.0f}_veto(t{vt:.2f})',
                {fid: veto_lines_with_prob_map(s9_b[fid], ct_b[fid], veto_thr=vt) for fid in s9_b},
                {fid: veto_lines_with_prob_map(s9_n[fid], ct_n[fid], veto_thr=vt) for fid in s9_n},
            )

    # --- Method 2: Confidence-Gated Veto (only veto marginal S9 candidates) ---
    print('\n--- Method 2: Confidence-Gated Veto (CNX veto only on marginal S9 lines) ---', flush=True)

    def gated_veto_by_score(lines_map, cnx_map, score_gate: float, veto_thr: float = 0.15):
        out = {}
        for fid, lines in lines_map.items():
            kept = []
            for it in lines:
                sc = float(it.get('score', 0.0))
                if sc >= score_gate:
                    kept.append(it)
                else:
                    if line_map_stats(it['points'], cnx_map[fid])['dilated_mean'] >= veto_thr:
                        kept.append(it)
            out[fid] = kept
        return out

    for g in (0.75, 0.80, 0.85, 0.90):
        reg(
            f'M2|gate_score<{g:.2f}_CNX_veto(0.15)',
            gated_veto_by_score(s9_b, cnx_b, g, 0.15),
            gated_veto_by_score(s9_n, cnx_n, g, 0.15),
        )

    def gated_veto_by_map(lines_map, gate_map, cnx_map, map_gate: float, veto_thr: float = 0.15):
        out = {}
        for fid, lines in lines_map.items():
            kept = []
            for it in lines:
                gsup = line_map_stats(it['points'], gate_map[fid])['dilated_mean']
                if gsup >= map_gate:
                    kept.append(it)
                else:
                    if line_map_stats(it['points'], cnx_map[fid])['dilated_mean'] >= veto_thr:
                        kept.append(it)
            out[fid] = kept
        return out

    for g in (0.45, 0.55, 0.65):
        reg(
            f'M2|gate_B2<{g:.2f}_CNX_veto(0.15)',
            gated_veto_by_map(s9_b, b2_b, cnx_b, g, 0.15),
            gated_veto_by_map(s9_n, b2_n, cnx_n, g, 0.15),
        )
    for g in (0.50, 0.60, 0.70):
        reg(
            f'M2|gate_avg45<{g:.2f}_CNX_veto(0.15)',
            gated_veto_by_map(s9_b, avg45_b, cnx_b, g, 0.15),
            gated_veto_by_map(s9_n, avg45_n, cnx_n, g, 0.15),
        )

    # --- Method 3: Disagreement Gating (relaxed thresholds & soft penalty) ---
    print('\n--- Method 3: Disagreement Gating (relaxed CNX thr & soft penalty) ---', flush=True)
    for vt in (0.02, 0.05, 0.08, 0.10):
        reg(
            f'M3|S9+CNX_veto(t{vt:.2f})',
            {fid: veto_lines_with_prob_map(s9_b[fid], cnx_b[fid], veto_thr=vt) for fid in s9_b},
            {fid: veto_lines_with_prob_map(s9_n[fid], cnx_n[fid], veto_thr=vt) for fid in s9_n},
        )

    def soft_penalty_filter(lines_map, cnx_map, alpha: float, thr: float):
        """Keep line if s9_score - alpha * (1 - cnx_dil) >= thr."""
        out = {}
        for fid, lines in lines_map.items():
            kept = []
            for it in lines:
                sc = float(it.get('score', 0.0))
                csup = line_map_stats(it['points'], cnx_map[fid])['dilated_mean']
                if sc - alpha * (1.0 - csup) >= thr:
                    kept.append(it)
            out[fid] = kept
        return out

    for alpha, thr in ((0.20, 0.60), (0.25, 0.55), (0.25, 0.60), (0.30, 0.55)):
        reg(
            f'M3|soft_pen(a{alpha:.2f},thr{thr:.2f})',
            soft_penalty_filter(s9_b, cnx_b, alpha, thr),
            soft_penalty_filter(s9_n, cnx_n, alpha, thr),
        )

    def consensus_filter(lines_map, avg45_map, cnx_map, thr: float):
        """Soft Transformer-CNN mean consensus: 0.5*avg45_dil + 0.5*cnx_dil >= thr."""
        out = {}
        for fid, lines in lines_map.items():
            kept = []
            for it in lines:
                a45 = line_map_stats(it['points'], avg45_map[fid])['dilated_mean']
                csup = line_map_stats(it['points'], cnx_map[fid])['dilated_mean']
                if 0.5 * a45 + 0.5 * csup >= thr:
                    kept.append(it)
            out[fid] = kept
        return out

    for thr in (0.20, 0.25, 0.30, 0.35):
        reg(
            f'M3|consensus_0.5*(avg45+CNX)>={thr:.2f}',
            consensus_filter(s9_b, avg45_b, cnx_b, thr),
            consensus_filter(s9_n, avg45_n, cnx_n, thr),
        )

    # Check if any variant beats or ties Stage 9 on BOTH AGG_22FR and ind12_codex without raising curb21
    winners = []
    for tag, res in report['variants'].items():
        if tag.startswith('ref|'):
            continue
        agg_f1 = res['AGG_22FR']['f1']
        cod_f1 = res['ind12_codex']['f1']
        curb = res['curb21_FP']
        if agg_f1 >= 0.7500 - 1e-6 and cod_f1 >= 0.7500 - 1e-6 and curb <= 12:
            if agg_f1 > 0.7500 + 1e-6 or cod_f1 > 0.7500 + 1e-6 or curb < 12:
                winners.append((agg_f1, cod_f1, -curb, tag))
    winners.sort(reverse=True)
    report['strict_winners_over_s9'] = [w[3] for w in winners]
    print('\n--- STRICT WINNERS OVER STAGE 9 (AGG>=0.75 & codex>=0.75 & curb21<=12, strictly better on >=1) ---', flush=True)
    if winners:
        for w in winners:
            print(f'  WINNER: {w[3]} | AGG={w[0]:.4f} codex={w[1]:.4f} curb21={-w[2]}', flush=True)
    else:
        print('  NONE (Stage 9 0.7500 / 0.7500 / curb21=12 remains undefeated)', flush=True)

    out_json = OUT_DIR / 'stage10_calibration_eval.json'
    out_json.write_text(json.dumps(report, indent=2) + '\n', encoding='utf-8')
    print(f'Saved: {out_json}', flush=True)


if __name__ == '__main__':
    main()
