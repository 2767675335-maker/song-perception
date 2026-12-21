#!/usr/bin/env python3
"""Phase 1 (Plan A): Controlled full-precision Decoder v2 & dual-model consensus ablation.

Tests 3 forensically proven fixes on top of the locked champion (0.6753 / 0.7568 / curb21=11):
  A1a: SegFormer probability valley splitting (replaces blind HLS paint trim)
  A1b: Shadow-protected paint trim (high SegFormer prob protects real lines in shade)
  A2 : Dual-model consensus road-edge override (rescues painted edges like 005839/K04)
  A3 : Multi-run per-row centerline tracking (splits parallel touching double lines like B02)
"""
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
    _paint_crest_ratio,
    _polyline_length,
    _segment_side_ratios,
    _smooth_and_subsample,
)
from src.models.lane_segformer import (
    SegFormerLaneDetector,
    _resample_polyline,
    veto_lines_with_prob_map,
)

OUT_DIR = ROOT / 'outputs/road_training/segformer_b2_lanes_v1'


def _sample_dilated_mean(pts: np.ndarray, pmap: np.ndarray) -> float:
    h, w = pmap.shape[:2]
    arr = _resample_polyline(pts, step=2.0)
    if len(arr) == 0:
        return 0.0
    xs = np.clip(np.rint(arr[:, 0]).astype(np.int32), 0, w - 1)
    ys = np.clip(np.rint(arr[:, 1]).astype(np.int32), 0, h - 1)
    return float(pmap[ys, xs].mean())


def _supported_paint_fragments_v2(
    pts: np.ndarray,
    lightness: np.ndarray,
    threshold: float,
    maximum_gap: int,
    aux_prob_dilated: np.ndarray | None = None,
    aux_protect_thr: float = 0.0,
) -> list[np.ndarray]:
    distance = np.r_[0.0, np.linalg.norm(np.diff(pts, axis=0), axis=1).cumsum()]
    if distance[-1] < 16.0:
        return []
    offsets = np.arange(0.0, distance[-1] + 0.01, 2.0)
    points = np.column_stack([np.interp(offsets, distance, axis) for axis in pts.T])
    direction = np.gradient(points, axis=0)
    normal = direction[:, ::-1] * np.array([-1.0, 1.0])
    normal /= np.maximum(np.linalg.norm(normal, axis=1, keepdims=True), 0.01)
    coordinates = points[:, None] + normal[:, None] * np.arange(-12, 13)[None, :, None]
    x, y = coordinates.transpose(2, 0, 1).astype(np.float32)
    profile = cv2.remap(lightness, x, y, cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)
    contrasts = []
    for centre in (9, 12, 15):
        ridge = profile[:, centre - 1:centre + 2].max(axis=1)
        left = np.median(profile[:, centre - 8:centre - 4], axis=1)
        right = np.median(profile[:, centre + 5:centre + 9], axis=1)
        contrasts.append(ridge - np.maximum(left, right))
    hit_mask = np.max(contrasts, axis=0) >= threshold
    if aux_prob_dilated is not None and aux_protect_thr > 0.0:
        h, w = aux_prob_dilated.shape[:2]
        px = np.clip(np.rint(points[:, 0]).astype(np.int32), 0, w - 1)
        py = np.clip(np.rint(points[:, 1]).astype(np.int32), 0, h - 1)
        hit_mask = hit_mask | (aux_prob_dilated[py, px] >= aux_protect_thr)
    hits = np.flatnonzero(hit_mask)
    if len(hits) == 0:
        return []
    runs = np.split(hits, np.flatnonzero(np.diff(hits) > maximum_gap) + 1)
    return [
        points[run[0]:run[-1] + 1]
        for run in runs
        if len(run) >= 5 and run[-1] - run[0] >= 8 and len(run) / (run[-1] - run[0] + 1) >= 0.33
    ]


def _aux_valley_fragments(
    pts: np.ndarray,
    aux_prob_dilated: np.ndarray,
    split_thr: float,
    maximum_gap: int,
) -> list[np.ndarray]:
    distance = np.r_[0.0, np.linalg.norm(np.diff(pts, axis=0), axis=1).cumsum()]
    if distance[-1] < 16.0:
        return []
    offsets = np.arange(0.0, distance[-1] + 0.01, 2.0)
    points = np.column_stack([np.interp(offsets, distance, axis) for axis in pts.T])
    h, w = aux_prob_dilated.shape[:2]
    px = np.clip(np.rint(points[:, 0]).astype(np.int32), 0, w - 1)
    py = np.clip(np.rint(points[:, 1]).astype(np.int32), 0, h - 1)
    hits = np.flatnonzero(aux_prob_dilated[py, px] >= split_thr)
    if len(hits) == 0:
        return []
    runs = np.split(hits, np.flatnonzero(np.diff(hits) > maximum_gap) + 1)
    return [
        points[run[0]:run[-1] + 1]
        for run in runs
        if len(run) >= 5 and run[-1] - run[0] >= 8
    ]


def _trace_multi_runs(
    ys_all: np.ndarray,
    xs_all: np.ndarray,
    unique_ys: np.ndarray,
    max_row_jump: float,
    max_row_width: int,
    max_dy: int = 4,
) -> list[np.ndarray]:
    """Split each row into 1D contiguous horizontal runs and greedily link multi-tracks."""
    active: list[list[list[float]]] = []
    finished: list[np.ndarray] = []

    for y_raw in unique_ys:
        y = int(y_raw)
        # Flush stale tracks
        still_active = []
        for tr in active:
            if y - tr[-1][1] > max_dy:
                if len(tr) >= 2:
                    finished.append(np.asarray(tr, dtype=np.float64))
            else:
                still_active.append(tr)
        active = still_active

        row_xs = np.sort(xs_all[ys_all == y_raw])
        if len(row_xs) == 0 or (row_xs[-1] - row_xs[0]) > max_row_width:
            for tr in active:
                if len(tr) >= 2:
                    finished.append(np.asarray(tr, dtype=np.float64))
            active = []
            continue

        # Split into contiguous x runs (gap > 1 px means separated parallel lines!)
        splits = np.flatnonzero(np.diff(row_xs) > 1) + 1
        runs = np.split(row_xs, splits)
        run_cxs = [float(r.mean()) for r in runs if len(r) > 0]
        if not run_cxs:
            continue

        # Build candidate (dist, track_idx, run_idx) pairs and greedily match 1-to-1
        pairs = []
        for ti, tr in enumerate(active):
            prev_x = tr[-1][0]
            for ri, cx in enumerate(run_cxs):
                d = abs(cx - prev_x)
                if d <= max_row_jump:
                    pairs.append((d, ti, ri))
        pairs.sort(key=lambda t: t[0])

        used_t, used_r = set(), set()
        for _, ti, ri in pairs:
            if ti in used_t or ri in used_r:
                continue
            active[ti].append([run_cxs[ri], float(y)])
            used_t.add(ti)
            used_r.add(ri)

        for ri, cx in enumerate(run_cxs):
            if ri not in used_r:
                active.append([[cx, float(y)]])

    for tr in active:
        if len(tr) >= 2:
            finished.append(np.asarray(tr, dtype=np.float64))
    return finished


def decode_lane_segments_v2(
    mask: np.ndarray,
    lane_prob: np.ndarray,
    argmax_map: np.ndarray,
    image_bgr: np.ndarray,
    *,
    min_area: int = 24,
    min_length: float = 16.0,
    min_angle_deg: float = 10.0,
    max_row_jump: float = 16.0,
    max_row_width: int = 85,
    min_mean_prob: float = 0.65,
    semantic_guard: bool = True,
    max_side_edge_thr: float = 0.15,
    max_rail_near_thr: float = 0.12,
    max_crosswalk_near_thr: float = 0.45,
    paint_trim_contrast: float = 8.0,
    paint_trim_max_gap: int = 16,
    # v2 flags
    multi_run_track: bool = False,
    aux_prob_dilated: np.ndarray | None = None,
    edge_aux_override: float = 0.0,
    edge_override_min_road: float = 0.35,
    paint_trim_aux_protect: float = 0.0,
    aux_valley_split_thr: float = 0.0,
    aux_valley_max_gap: int = 12,
) -> list[dict]:
    h, w = mask.shape[:2]
    work = mask.astype(np.uint8)
    lightness = None
    if paint_trim_contrast > 0.0:
        lightness = cv2.cvtColor(image_bgr, cv2.COLOR_BGR2HLS)[:, :, 1].astype(np.float32)

    num_labels, labels, stats, _ = cv2.connectedComponentsWithStats(work, connectivity=8)
    results = []
    for cid in range(1, num_labels):
        area = int(stats[cid, cv2.CC_STAT_AREA])
        if area < min_area:
            continue
        x0 = int(stats[cid, cv2.CC_STAT_LEFT])
        y0 = int(stats[cid, cv2.CC_STAT_TOP])
        bw = int(stats[cid, cv2.CC_STAT_WIDTH])
        bh = int(stats[cid, cv2.CC_STAT_HEIGHT])
        if bh < 4 and bw < 16:
            continue

        comp_mask = labels[y0:y0 + bh, x0:x0 + bw] == cid
        ys_local, xs_local = np.nonzero(comp_mask)
        ys_all = ys_local + y0
        xs_all = xs_local + x0
        if len(ys_all) < min_area:
            continue

        comp_mean_prob = float(lane_prob[y0:y0 + bh, x0:x0 + bw][comp_mask].mean())
        if min_mean_prob > 0.0 and comp_mean_prob < min_mean_prob:
            continue

        pts_raw = np.column_stack([xs_all.astype(np.float64), ys_all.astype(np.float64)])
        centered = pts_raw - pts_raw.mean(axis=0, keepdims=True)
        cov = np.cov(centered.T)
        eigvals, eigvecs = np.linalg.eigh(cov)
        major_vec = eigvecs[:, 1]
        minor_std = float(np.sqrt(max(eigvals[0], 1e-6)))
        major_std = float(np.sqrt(max(eigvals[1], 1e-6)))
        angle_from_horiz = float(np.degrees(np.arctan2(abs(major_vec[1]), abs(major_vec[0]))))
        if angle_from_horiz < min_angle_deg and bh < 18:
            continue
        if major_std / minor_std < 1.8 and area > 200:
            continue

        unique_ys = np.unique(ys_all)
        if len(unique_ys) >= 4:
            if multi_run_track:
                raw_pieces = _trace_multi_runs(ys_all, xs_all, unique_ys, max_row_jump, max_row_width, max_dy=4)
            else:
                raw_pieces = []
                sub_pts = []
                prev_x = None
                prev_y = None
                for y in unique_ys:
                    row_xs = xs_all[ys_all == y]
                    if len(row_xs) == 0 or (row_xs.max() - row_xs.min()) > max_row_width:
                        if len(sub_pts) >= 2:
                            raw_pieces.append(np.asarray(sub_pts, dtype=np.float64))
                        sub_pts = []
                        prev_x, prev_y = None, None
                        continue
                    cx = float(row_xs.mean())
                    if prev_x is not None and (abs(cx - prev_x) > max_row_jump or (y - prev_y) > 4):
                        if len(sub_pts) >= 2:
                            raw_pieces.append(np.asarray(sub_pts, dtype=np.float64))
                        sub_pts = []
                    sub_pts.append([cx, float(y)])
                    prev_x, prev_y = cx, int(y)
                if len(sub_pts) >= 2:
                    raw_pieces.append(np.asarray(sub_pts, dtype=np.float64))
        else:
            proj = centered @ major_vec
            p_min = pts_raw.mean(axis=0) + proj.min() * major_vec
            p_max = pts_raw.mean(axis=0) + proj.max() * major_vec
            raw_pieces = [np.vstack([p_min, p_max])]

        for piece in raw_pieces:
            arr = _smooth_and_subsample(piece, w, h, step=3 if len(piece) > 3 else 1)
            if _polyline_length(arr) < min_length:
                continue

            if semantic_guard:
                ratios = _segment_side_ratios(arr, argmax_map)
                if ratios['rail_near'] >= max_rail_near_thr:
                    continue
                if ratios['max_side_edge'] >= max_side_edge_thr:
                    max_road = max(ratios['left_road'], ratios['right_road'])
                    allow = False
                    if edge_aux_override > 0.0 and aux_prob_dilated is not None:
                        if comp_mean_prob >= min_mean_prob and max_road >= edge_override_min_road:
                            if _sample_dilated_mean(arr, aux_prob_dilated) >= edge_aux_override:
                                allow = True
                    if not allow:
                        continue
                if ratios['crosswalk_near'] >= max_crosswalk_near_thr and angle_from_horiz < 28.0:
                    continue

            if aux_prob_dilated is not None and aux_valley_split_thr > 0.0:
                pieces_out = _aux_valley_fragments(arr, aux_prob_dilated, aux_valley_split_thr, aux_valley_max_gap)
            elif lightness is not None and paint_trim_contrast > 0.0:
                pieces_out = _supported_paint_fragments_v2(
                    arr, lightness, paint_trim_contrast, paint_trim_max_gap,
                    aux_prob_dilated=aux_prob_dilated, aux_protect_thr=paint_trim_aux_protect,
                )
            else:
                pieces_out = [arr]

            for final_arr in pieces_out:
                if _polyline_length(final_arr) < min_length:
                    continue
                results.append({'points': final_arr.tolist(), 'score': round(comp_mean_prob, 4), 'source': 'm2f_v2'})
    return results


def eval_variant(sets, neg_rows, codex_refs, cache_b, cache_n, seg_dil_b, seg_dil_n, dec_kw, veto_thr: float):
    agg = Counter()
    codex_tot = Counter()
    by_set = {}
    pred_blind = {}
    for sname, rows in sets:
        sc = Counter()
        for r in rows:
            fid, img = r['frame'], r['image']
            lp, am = cache_b[fid]
            lines = decode_lane_segments_v2(am == CLASS_LANE_GENERAL, lp, am, img, aux_prob_dilated=seg_dil_b[fid], **dec_kw)
            kept = veto_lines_with_prob_map(lines, seg_dil_b[fid], veto_thr=veto_thr, ksize=1)
            pred_blind[fid] = [it['points'] for it in kept]
            c = counts(rasterize(pred_blind[fid]), r['ref'])
            sc.update(c)
            agg.update(c)
            if sname == 'ind12' and fid in codex_refs:
                codex_tot.update(counts(rasterize(pred_blind[fid]), codex_refs[fid]))
        by_set[sname] = metrics(sc)

    neg_fp = 0
    for r in neg_rows:
        fid, img = r['frame'], r['image']
        lp, am = cache_n[fid]
        lines = decode_lane_segments_v2(am == CLASS_LANE_GENERAL, lp, am, img, aux_prob_dilated=seg_dil_n[fid], **dec_kw)
        kept = veto_lines_with_prob_map(lines, seg_dil_n[fid], veto_thr=veto_thr, ksize=1)
        neg_fp += len(kept)

    return {
        'AGG_22FR': metrics(agg),
        'ind12_codex': metrics(codex_tot),
        'curb21_FP': neg_fp,
        'by_set': by_set,
    }, pred_blind


def print_res(tag: str, res: dict):
    am, cm = res['AGG_22FR'], res['ind12_codex']
    bs = res['by_set']
    print(
        f"[{tag:38s}] AGG={am['f1']:.4f} (P={am['precision']:.3f} R={am['recall']:.3f} "
        f"{am['tp']}/{am['fp']}/{am['fn']}) | codex={cm['f1']:.4f} | curb21={res['curb21_FP']:2d} "
        f"| ind={bs['ind12']['f1']:.3f} six={bs['six6']['f1']:.3f} res={bs['res4']['f1']:.3f}",
        flush=True,
    )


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

    # Sequential full-precision caching (tiny VRAM + ~260 MB RAM, zero uint8 quantization!)
    seg_det = SegFormerLaneDetector()
    k7 = np.ones((7, 7), np.uint8)
    seg_dil_b = {r['frame']: cv2.dilate(seg_det.infer_prob(r['image'], out_size=SIZE), k7) for r in blind_rows}
    seg_dil_n = {r['frame']: cv2.dilate(seg_det.infer_prob(r['image'], out_size=SIZE), k7) for r in neg_rows}
    del seg_det
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()

    ens = MapillaryEnsembleLaneDetector()
    cache_b, cache_n = {}, {}
    t0 = time.perf_counter()
    for r in blind_rows:
        sem = ens.semantic.infer_sem_tensor(r['image']).float()
        pan = ens.panoptic.infer_sem_tensor(r['image']).float()
        merged = 0.5 * (sem + pan)
        cache_b[r['frame']] = (merged[CLASS_LANE_GENERAL].clamp(0.0, 1.0).numpy(), merged.argmax(dim=0).numpy().astype(np.int32))
    for r in neg_rows:
        sem = ens.semantic.infer_sem_tensor(r['image']).float()
        pan = ens.panoptic.infer_sem_tensor(r['image']).float()
        merged = 0.5 * (sem + pan)
        cache_n[r['frame']] = (merged[CLASS_LANE_GENERAL].clamp(0.0, 1.0).numpy(), merged.argmax(dim=0).numpy().astype(np.int32))
    print(f'[cache] full-precision float32 M2F + SegFormer cached in {time.perf_counter()-t0:.1f}s', flush=True)
    del ens
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()

    configs = [
        ('baseline_v4_veto20', dict(paint_trim_contrast=8.0, paint_trim_max_gap=16), 0.20),
        ('A1a_valley_t025_g10', dict(paint_trim_contrast=0.0, aux_valley_split_thr=0.25, aux_valley_max_gap=10), 0.20),
        ('A1a_valley_t025_g16', dict(paint_trim_contrast=0.0, aux_valley_split_thr=0.25, aux_valley_max_gap=16), 0.20),
        ('A1a_valley_t035_g10', dict(paint_trim_contrast=0.0, aux_valley_split_thr=0.35, aux_valley_max_gap=10), 0.20),
        ('A1a_valley_t035_g16', dict(paint_trim_contrast=0.0, aux_valley_split_thr=0.35, aux_valley_max_gap=16), 0.20),
        ('A1b_trim_protect_070', dict(paint_trim_contrast=8.0, paint_trim_max_gap=16, paint_trim_aux_protect=0.70), 0.20),
        ('A1b_trim_protect_080', dict(paint_trim_contrast=8.0, paint_trim_max_gap=16, paint_trim_aux_protect=0.80), 0.20),
        ('A1b_trim_protect_090', dict(paint_trim_contrast=8.0, paint_trim_max_gap=16, paint_trim_aux_protect=0.90), 0.20),
        ('A2_edge_override_055', dict(paint_trim_contrast=8.0, paint_trim_max_gap=16, edge_aux_override=0.55), 0.20),
        ('A2_edge_override_065', dict(paint_trim_contrast=8.0, paint_trim_max_gap=16, edge_aux_override=0.65), 0.20),
        ('A2_edge_override_075', dict(paint_trim_contrast=8.0, paint_trim_max_gap=16, edge_aux_override=0.75), 0.20),
        ('A3_multi_run_track', dict(paint_trim_contrast=8.0, paint_trim_max_gap=16, multi_run_track=True), 0.20),
        ('A1b(080)+A2(065)', dict(paint_trim_contrast=8.0, paint_trim_max_gap=16, paint_trim_aux_protect=0.80, edge_aux_override=0.65), 0.20),
        ('A1b(080)+A2(075)', dict(paint_trim_contrast=8.0, paint_trim_max_gap=16, paint_trim_aux_protect=0.80, edge_aux_override=0.75), 0.20),
        ('A1b(090)+A2(065)', dict(paint_trim_contrast=8.0, paint_trim_max_gap=16, paint_trim_aux_protect=0.90, edge_aux_override=0.65), 0.20),
        ('A1b(080)+A3', dict(paint_trim_contrast=8.0, paint_trim_max_gap=16, paint_trim_aux_protect=0.80, multi_run_track=True), 0.20),
        ('A2(065)+A3', dict(paint_trim_contrast=8.0, paint_trim_max_gap=16, edge_aux_override=0.65, multi_run_track=True), 0.20),
        ('A1b(080)+A2(065)+A3', dict(paint_trim_contrast=8.0, paint_trim_max_gap=16, paint_trim_aux_protect=0.80, edge_aux_override=0.65, multi_run_track=True), 0.20),
        ('A1b(080)+A2(075)+A3', dict(paint_trim_contrast=8.0, paint_trim_max_gap=16, paint_trim_aux_protect=0.80, edge_aux_override=0.75, multi_run_track=True), 0.20),
        ('A1b(090)+A2(075)+A3', dict(paint_trim_contrast=8.0, paint_trim_max_gap=16, paint_trim_aux_protect=0.90, edge_aux_override=0.75, multi_run_track=True), 0.20),
        ('A1b(080)+A2(065)+A3_v25', dict(paint_trim_contrast=8.0, paint_trim_max_gap=16, paint_trim_aux_protect=0.80, edge_aux_override=0.65, multi_run_track=True), 0.25),
        ('A1b(080)+A2(075)+A3_v25', dict(paint_trim_contrast=8.0, paint_trim_max_gap=16, paint_trim_aux_protect=0.80, edge_aux_override=0.75, multi_run_track=True), 0.25),
        ('A1a(035,10)+A2(065)+A3', dict(paint_trim_contrast=0.0, aux_valley_split_thr=0.35, aux_valley_max_gap=10, edge_aux_override=0.65, multi_run_track=True), 0.20),
        ('A1a(035,10)+A2(075)+A3', dict(paint_trim_contrast=0.0, aux_valley_split_thr=0.35, aux_valley_max_gap=10, edge_aux_override=0.75, multi_run_track=True), 0.20),
    ]

    report = {'schema': 'song_decoder_v2_ablation', 'variants': {}}
    best_key, best_tag, best_preds, base_preds = (-1.0, -1.0, 0), None, None, None
    for tag, kw, vt in configs:
        res, preds = eval_variant(sets, neg_rows, codex_refs, cache_b, cache_n, seg_dil_b, seg_dil_n, kw, vt)
        report['variants'][tag] = res
        print_res(tag, res)
        if tag == 'baseline_v4_veto20':
            base_preds = preds
            am, cm = res['AGG_22FR'], res['ind12_codex']
            assert abs(am['f1'] - 0.6753246753246753) < 1e-4 and am['tp'] == 26 and am['fp'] == 8 and am['fn'] == 17, res
            assert abs(cm['f1'] - 0.7567567567567568) < 1e-4 and res['curb21_FP'] == 11, res
            report['baseline_repro_ok'] = True
        k = (res['AGG_22FR']['f1'], res['ind12_codex']['f1'], -res['curb21_FP'])
        if k > best_key:
            best_key, best_tag, best_preds = k, tag, preds

    report['best_variant'] = best_tag
    out_json = OUT_DIR / 'decoder_v2_ablation.json'
    out_json.write_text(json.dumps(report, indent=2) + '\n', encoding='utf-8')
    print(f"BEST DECODER V2: {best_tag} | AGG={best_key[0]:.4f} codex={best_key[1]:.4f} curb21={-best_key[2]} -> {out_json}", flush=True)

    vis_rows = []
    for r in blind_rows:
        if not r['gt']:
            continue
        fid = r['frame']
        vis_rows.append(np.hstack([
            draw_lines(r['image'], r['gt'], (255, 0, 255), f'{fid} GT'),
            draw_lines(r['image'], base_preds[fid], (80, 225, 245), 'Current (0.6753)'),
            draw_lines(r['image'], best_preds[fid], (0, 255, 0), best_tag),
        ]))
    if vis_rows:
        vis_p = OUT_DIR / 'visual_compare_decoder_v2.jpg'
        cv2.imwrite(str(vis_p), np.vstack(vis_rows), [int(cv2.IMWRITE_JPEG_QUALITY), 85])
        print(f'Saved visual comparison: {vis_p}', flush=True)


if __name__ == '__main__':
    main()
