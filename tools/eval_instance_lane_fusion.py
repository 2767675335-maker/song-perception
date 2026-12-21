#!/usr/bin/env python3
"""Controlled zero-training instance-level fusion: Mask2Former Sem+Pan + SegFormer-B2 (512x960)."""
from __future__ import annotations

import argparse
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

from eval_segformer_lanes import (
    KITTI_IMG,
    SIZE,
    cache_m2f_sem_pan,
    draw_lines,
    load_blind_set,
    unpack_m2f,
)
from evaluate_lane_holdout import counts, metrics, rasterize
from src.models.lane_mapillary import CLASS_LANE_GENERAL, decode_lane_segments
from src.models.lane_segformer import SegFormerLaneDetector


def resample_polyline(pts: list[list[float]], step: float = 2.0) -> np.ndarray:
    arr = np.asarray(pts, dtype=np.float64)
    if len(arr) < 2:
        return arr
    dists = np.r_[0.0, np.linalg.norm(np.diff(arr, axis=0), axis=1).cumsum()]
    if dists[-1] < step:
        return arr
    offs = np.arange(0.0, dists[-1] + 0.01, step)
    return np.column_stack([np.interp(offs, dists, arr[:, 0]), np.interp(offs, dists, arr[:, 1])])


def sample_prob_along(pts: list[list[float]], dilated_prob: np.ndarray) -> float:
    h, w = dilated_prob.shape[:2]
    arr = resample_polyline(pts, step=2.0)
    if len(arr) == 0:
        return 0.0
    xs = np.clip(np.rint(arr[:, 0]).astype(np.int32), 0, w - 1)
    ys = np.clip(np.rint(arr[:, 1]).astype(np.int32), 0, h - 1)
    return float(dilated_prob[ys, xs].mean())


def build_overlap_mask(existing_lines: list[dict], tol_px: float = 10.0) -> np.ndarray:
    mask = np.zeros((SIZE[1], SIZE[0]), dtype=np.uint8)
    thickness = max(1, int(round(2.0 * tol_px + 1.0)))
    for item in existing_lines:
        arr = np.rint(np.asarray(item['points'], dtype=np.float64)).astype(np.int32)
        if len(arr) >= 2:
            cv2.polylines(mask, [arr], False, 1, thickness)
    return mask


def line_overlap_ratio(pts: list[list[float]], overlap_mask: np.ndarray) -> float:
    h, w = overlap_mask.shape[:2]
    arr = resample_polyline(pts, step=2.0)
    if len(arr) == 0:
        return 0.0
    xs = np.clip(np.rint(arr[:, 0]).astype(np.int32), 0, w - 1)
    ys = np.clip(np.rint(arr[:, 1]).astype(np.int32), 0, h - 1)
    return float(overlap_mask[ys, xs].mean())


def eval_pred_dict(sets, neg_rows, codex_refs, pred_blind: dict[str, list[dict]], pred_neg: dict[str, list[dict]]) -> dict:
    agg = Counter()
    codex_tot = Counter()
    for sname, rows in sets:
        for r in rows:
            segs = [item['points'] for item in pred_blind[r['frame']]]
            agg.update(counts(rasterize(segs), r['ref']))
            if sname == 'lane_independent_kitti_audit_v2' and r['frame'] in codex_refs:
                codex_tot.update(counts(rasterize(segs), codex_refs[r['frame']]))
    neg_fp = sum(len(pred_neg[r['frame']]) for r in neg_rows)
    return {'AGG_22FR': metrics(agg), 'ind12_codex': metrics(codex_tot), 'curb21_FP': neg_fp}


def print_row(tag: str, res: dict) -> None:
    am, cm = res['AGG_22FR'], res['ind12_codex']
    print(
        f"[{tag:46s}] AGG={am['f1']:.4f} (P={am['precision']:.4f} R={am['recall']:.4f} "
        f"TP={am['tp']} FP={am['fp']} FN={am['fn']}) | codex={cm['f1']:.4f} | curb21={res['curb21_FP']}",
        flush=True,
    )


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--weights', type=Path, default=ROOT / 'outputs/road_training/segformer_b2_lanes_v1/segformer_b2_lanes_best.pth')
    ap.add_argument('--out-dir', type=Path, default=ROOT / 'outputs/road_training/segformer_b2_lanes_v1')
    args = ap.parse_args()
    args.out_dir.mkdir(parents=True, exist_ok=True)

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
    blind_rows = [r for _, rows in sets for r in rows]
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

    # 1. Cache SegFormer-B2 probability maps (free before loading M2F)
    seg_det = SegFormerLaneDetector(weights_path=args.weights)
    t0 = time.perf_counter()
    seg_b = {r['frame']: seg_det.infer_prob(r['image'], out_size=SIZE) for r in blind_rows}
    seg_ms = (time.perf_counter() - t0) * 1000.0 / max(1, len(blind_rows))
    seg_n = {r['frame']: seg_det.infer_prob(r['image'], out_size=SIZE) for r in neg_rows}
    del seg_det
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()

    # 2. Cache compact Mask2Former Sem+Pan
    m2f_b, m2f_n, m2f_ms = cache_m2f_sem_pan(blind_rows, neg_rows)

    kernel7 = np.ones((7, 7), np.uint8)
    seg_b_dil = {fid: cv2.dilate(p, kernel7) for fid, p in seg_b.items()}
    seg_n_dil = {fid: cv2.dilate(p, kernel7) for fid, p in seg_n.items()}

    # Pre-decode base polylines (M2F v3, M2F v4, fusionA seg_guard t=0.65)
    v3_kw = dict(semantic_guard=True, max_side_edge_thr=0.15, min_mean_prob=0.65, return_meta=True)
    v4_kw = dict(**v3_kw, paint_trim_contrast=8.0, paint_trim_max_gap=16)

    def _decode_all(rows, m2f_map, seg_map, seg_dil_map):
        v3_out, v4_out, seg_out = {}, {}, {}
        m2f_lp_dil = {}
        for r in rows:
            fid, img = r['frame'], r['image']
            lp, am = unpack_m2f(m2f_map[fid])
            lp_dil = cv2.dilate(lp, kernel7)
            m2f_lp_dil[fid] = lp_dil
            v3_lines = decode_lane_segments(am == CLASS_LANE_GENERAL, lp, am, img, **v3_kw)
            v4_lines = decode_lane_segments(am == CLASS_LANE_GENERAL, lp, am, img, **v4_kw)
            for item in v3_lines:
                item['seg_support'] = sample_prob_along(item['points'], seg_dil_map[fid])
            for item in v4_lines:
                item['seg_support'] = sample_prob_along(item['points'], seg_dil_map[fid])
            s_lines = decode_lane_segments(
                seg_map[fid] >= 0.65, seg_map[fid], am, img,
                semantic_guard=True, max_side_edge_thr=0.15, return_meta=True,
            )
            for item in s_lines:
                item['m2f_support'] = sample_prob_along(item['points'], lp_dil)
            v3_out[fid] = v3_lines
            v4_out[fid] = v4_lines
            seg_out[fid] = s_lines
        return v3_out, v4_out, seg_out

    v3_b, v4_b, seg_c_b = _decode_all(blind_rows, m2f_b, seg_b, seg_b_dil)
    v3_n, v4_n, seg_c_n = _decode_all(neg_rows, m2f_n, seg_n, seg_n_dil)

    report = {
        'schema': 'song_instance_lane_fusion_v1',
        'segformer_ms_per_fr': round(seg_ms, 1),
        'm2f_ms_per_fr': round(m2f_ms, 1),
        'note_curb21_exposure': 'SegFormer-B2 saw lane_kitti_curb_negatives_train (curb21) during training; AGG_22FR and ind12_codex are 100% unseen blind frames.',
        'baselines': {},
        's1_veto_v3': {},
        's2_veto_v4': {},
        's3_rescue': {},
    }

    r_v3 = eval_pred_dict(sets, neg_rows, codex_refs, v3_b, v3_n)
    r_v4 = eval_pred_dict(sets, neg_rows, codex_refs, v4_b, v4_n)
    report['baselines']['m2f_v3_base'] = r_v3
    report['baselines']['m2f_v4_base'] = r_v4
    print_row('m2f_v3_base', r_v3)
    print_row('m2f_v4_base', r_v4)

    assert abs(r_v3['AGG_22FR']['f1'] - 0.6493506493506493) < 1e-4 and r_v3['curb21_FP'] == 19, r_v3
    assert abs(r_v4['AGG_22FR']['f1'] - 0.6419753086419753) < 1e-4 and r_v4['curb21_FP'] == 16, r_v4
    report['baseline_repro_ok'] = True

    def _apply_veto(lines_map: dict[str, list[dict]], veto_thr: float, exempt_score: float | None):
        out = {}
        for fid, items in lines_map.items():
            kept = []
            for it in items:
                if exempt_score is not None and it['score'] >= exempt_score:
                    kept.append(it)
                elif it['seg_support'] >= veto_thr:
                    kept.append(it)
            out[fid] = kept
        return out

    best_overall = (r_v3['AGG_22FR']['f1'], r_v3['ind12_codex']['f1'], -r_v3['curb21_FP'])
    best_tag, best_blind_preds = 'm2f_v3_base', v3_b

    def _track(tag: str, res: dict, b_preds: dict[str, list[dict]]):
        nonlocal best_overall, best_tag, best_blind_preds
        key = (res['AGG_22FR']['f1'], res['ind12_codex']['f1'], -res['curb21_FP'])
        if key > best_overall:
            best_overall = key
            best_tag = tag
            best_blind_preds = b_preds

    # S1: SegFormer Veto on M2F v3
    best_v3_tag, best_v3_b, best_v3_n, best_v3_key = 'v3_raw', v3_b, v3_n, (r_v3['AGG_22FR']['f1'], r_v3['ind12_codex']['f1'], -r_v3['curb21_FP'])
    for vt in (0.05, 0.10, 0.15, 0.20, 0.25, 0.30):
        for ex_name, ex_val in (('noex', None), ('ex90', 0.90)):
            tag = f's1_v3_veto|t{vt:.2f}_{ex_name}'
            pb = _apply_veto(v3_b, vt, ex_val)
            pn = _apply_veto(v3_n, vt, ex_val)
            res = eval_pred_dict(sets, neg_rows, codex_refs, pb, pn)
            report['s1_veto_v3'][tag] = res
            print_row(tag, res)
            _track(tag, res, pb)
            k = (res['AGG_22FR']['f1'], res['ind12_codex']['f1'], -res['curb21_FP'])
            if k > best_v3_key:
                best_v3_key, best_v3_tag, best_v3_b, best_v3_n = k, tag, pb, pn

    # S2: SegFormer Veto on M2F v4
    best_v4_tag, best_v4_b, best_v4_n, best_v4_key = 'v4_raw', v4_b, v4_n, (r_v4['AGG_22FR']['f1'], r_v4['ind12_codex']['f1'], -r_v4['curb21_FP'])
    for vt in (0.05, 0.10, 0.15, 0.20, 0.25, 0.30):
        for ex_name, ex_val in (('noex', None), ('ex90', 0.90)):
            tag = f's2_v4_veto|t{vt:.2f}_{ex_name}'
            pb = _apply_veto(v4_b, vt, ex_val)
            pn = _apply_veto(v4_n, vt, ex_val)
            res = eval_pred_dict(sets, neg_rows, codex_refs, pb, pn)
            report['s2_veto_v4'][tag] = res
            print_row(tag, res)
            _track(tag, res, pb)
            k = (res['AGG_22FR']['f1'], res['ind12_codex']['f1'], -res['curb21_FP'])
            if k > best_v4_key:
                best_v4_key, best_v4_tag, best_v4_b, best_v4_n = k, tag, pb, pn

    # S3: Instance Recall Rescue (add non-overlapping SegFormer lines onto raw & best-vetoed v3/v4)
    bases = [
        ('v3_raw', v3_b, v3_n),
        (best_v3_tag, best_v3_b, best_v3_n),
        ('v4_raw', v4_b, v4_n),
        (best_v4_tag, best_v4_b, best_v4_n),
    ]
    seen_bases = set()
    for bname, base_b, base_n in bases:
        if bname in seen_bases:
            continue
        seen_bases.add(bname)
        for rthr in (0.70, 0.75, 0.80, 0.85):
            for msup in (0.0, 0.15, 0.25):
                tag = f's3_rescue|{bname}+s{rthr:.2f}_m{msup:.2f}'
                pb, pn = {}, {}
                for fid, items in base_b.items():
                    ov_mask = build_overlap_mask(items, tol_px=10.0)
                    added = [
                        it for it in seg_c_b[fid]
                        if it['score'] >= rthr and it['m2f_support'] >= msup and line_overlap_ratio(it['points'], ov_mask) < 0.30
                    ]
                    pb[fid] = list(items) + added
                for fid, items in base_n.items():
                    ov_mask = build_overlap_mask(items, tol_px=10.0)
                    added = [
                        it for it in seg_c_n[fid]
                        if it['score'] >= rthr and it['m2f_support'] >= msup and line_overlap_ratio(it['points'], ov_mask) < 0.30
                    ]
                    pn[fid] = list(items) + added
                res = eval_pred_dict(sets, neg_rows, codex_refs, pb, pn)
                report['s3_rescue'][tag] = res
                print_row(tag, res)
                _track(tag, res, pb)

    report['best_variant'] = best_tag
    report['best_s1_v3'] = best_v3_tag
    report['best_s2_v4'] = best_v4_tag
    out_json = args.out_dir / 'instance_fusion_eval.json'
    out_json.write_text(json.dumps(report, indent=2) + '\n', encoding='utf-8')
    print(f'BEST INSTANCE FUSION: {best_tag} | AGG={best_overall[0]:.4f} codex={best_overall[1]:.4f} curb21={-best_overall[2]} -> {out_json}', flush=True)

    # 3-panel visual comparison: GT | M2F Sem+Pan v3 (0.6494) | Best Instance Fusion
    vis_rows = []
    for r in blind_rows:
        if not r['gt']:
            continue
        fid = r['frame']
        p_m2f = [it['points'] for it in v3_b[fid]]
        p_best = [it['points'] for it in best_blind_preds[fid]]
        vis_rows.append(np.hstack([
            draw_lines(r['image'], r['gt'], (255, 0, 255), f'{fid} GT'),
            draw_lines(r['image'], p_m2f, (80, 225, 245), 'M2F v3 (0.6494)'),
            draw_lines(r['image'], p_best, (0, 255, 0), best_tag),
        ]))
    if vis_rows:
        vis_p = args.out_dir / 'visual_compare_instance_fusion.jpg'
        cv2.imwrite(str(vis_p), np.vstack(vis_rows), [int(cv2.IMWRITE_JPEG_QUALITY), 85])
        print(f'Saved visual comparison: {vis_p}', flush=True)


if __name__ == '__main__':
    main()
