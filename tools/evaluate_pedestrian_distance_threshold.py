#!/usr/bin/env python3
"""Distance-conditional pedestrian scoring, evaluated on the 1,218-frame Val split.

Two studies on the frozen U1 + YOLOv8s configuration, neither of which retrains
anything or touches the Holdout:

1. Operating point. Split the FP <= 244 budget across forward-depth bins in
   proportion to pedestrian ground truth and pick the best threshold per bin.
   This is what the sealed run effectively does with one global threshold, so the
   comparison is direct.

2. Ranking. Add a per-bin score offset (a piecewise-constant version of the
   ``depth_quality_shift`` already in the frozen rule), then score with the same
   ``summarize`` path the sealed 69.97 came from. Offsets are then refined one bin
   at a time with AP as the objective.

Scores below a bin cut are never written back as -1 for the AP study: doing so
removes the low-precision tail that ``get_thresholds`` samples over, which makes
the 41-point R40 AP incomparable. Offsets keep the population intact.

The script rebuilds the fused frames once, caches them, and gates on reproducing
the sealed Val working point (threshold 1.2 -> 828/240/394, Ped 3D AP 69.9742).
"""
from __future__ import annotations

import argparse
import json
import pickle
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
LOCK_PATH = ROOT / 'configs/u1_final_lock.yaml'
RUN = ROOT / 'outputs/three_class/upgrade_v2/u1_val_fusion_yolov8s_linux_1024_newcache'
FRAMES_CACHE = RUN / 'distance_frames_val.pkl'
THRESHOLDS = np.round(np.arange(0.35, 2.26, 0.025), 4)
BINS = ((0.0, 10.0), (10.0, 20.0), (20.0, 30.0), (30.0, 40.0), (40.0, np.inf))
SEALED = {'threshold': 1.2, 'tp': 828, 'fp': 240, 'fn': 394, '3d_ap_r40_percent': 69.9742}


def bin_index(depths: np.ndarray) -> np.ndarray:
    edges = np.asarray([lo for lo, _ in BINS])
    return np.clip(np.searchsorted(edges, depths, side='right') - 1, 0, len(BINS) - 1)


def filter_frame(match, threshold):
    keep = match[2][:, -1] >= threshold
    return (match[0][keep], match[1], match[2][keep], match[3], match[4][keep], *match[5:])


def sweep(frames, evaluator, thresholds=THRESHOLDS, only_bin=None, depth_bins=None):
    """(threshold, tp, fp, fn) per threshold; optionally with one bin active."""
    stats = evaluator['compute_statistics_jit']
    rows = []
    for th in thresholds:
        filtered = []
        for i, (match, _) in enumerate(frames):
            dt = match[2]
            if only_bin is not None:
                dt = dt.copy()
                dt[:, -1] = np.where(depth_bins[i] == only_bin, dt[:, -1], -1.0)
            filtered.append(filter_frame((match[0], match[1], dt, *match[3:]), float(th)))
        totals = np.sum([stats(*f, float(th), True)[:3] for f in filtered], axis=0)
        rows.append((float(th), int(totals[0]), int(totals[1]), int(totals[2])))
    return rows


def pick(rows, max_fp):
    """Most true positives within the FP budget; ties resolved toward the higher threshold."""
    feasible = [r for r in rows if r[2] <= max_fp]
    return max(feasible, key=lambda r: (r[1], -r[2], r[0])) if feasible else None


def shift_frames(frames, depth_bins, deltas):
    offsets = np.asarray(deltas, dtype=np.float64)
    out = []
    for (match, eligible), bins in zip(frames, depth_bins, strict=True):
        dt = match[2].copy()
        dt[:, -1] = dt[:, -1] + offsets[bins]
        out.append(((match[0], match[1], dt, *match[3:]), eligible))
    return out


def build_frames(lock):
    import cv2
    import numba
    import torch
    import yaml
    for p in (ROOT, ROOT / 'tools', ROOT / 'external/OpenPCDet'):
        if str(p) not in sys.path:
            sys.path.insert(0, str(p))
    import evaluate_pedestrian_refinement as ref_mod
    import evaluate_three_class_holdout as eth_mod
    from analyze_three_class_pedestrians import training_dimensions

    torch.set_num_threads(4)
    cv2.setNumThreads(1)
    rule = lock['fusion']['pedestrian_ranking']
    geom = lock['fusion']['pedestrian_geometry']

    infos = pickle.loads((ROOT / 'data/processed/kitti_three_class_seed666/kitti_infos_val.pkl').read_bytes())
    base = pickle.loads((RUN / 'val_joint_0.01.pkl').read_bytes())
    alt = pickle.loads((RUN / 'val_per_class_ped_0.20.pkl').read_bytes())
    cam_dict = json.loads((ROOT / 'outputs/three_class/final_selection/yolov8s/val.json')
                          .read_text(encoding='utf-8'))['frames']
    cam_list = [cam_dict[r['frame_id']] for r in base]

    ev = ref_mod.functions()
    ev['image_box_overlap'] = numba.njit(ev['image_box_overlap'])
    ev['compute_statistics_jit'] = numba.njit(ev['compute_statistics_jit'])

    ref_model = ref_mod.restore(RUN / 'refiner.pt')
    mean_bf, scale_bf, coef_bf = ref_mod.restore_box_fit(
        json.loads((RUN / 'robust_box_fit.json').read_text(encoding='utf-8')))[0]

    merged = [ref_mod.merge_frame(a, b) for a, b in zip(base, alt, strict=True)]
    dims = training_dimensions([inf['point_cloud']['lidar_idx'] for inf in infos])
    descs = ref_mod.dataset_features(merged)
    _, eval_frames = ref_mod.evaluated_frames(
        infos, base, merged, cam_list, descs, ref_model, dims, ev, (0.0,),
        size_prior_hwl=ref_mod.LENGTH_ONLY_PRIOR)
    ranked = eval_frames[0.0]

    frames, bins_all, gt_counts = [], [], np.zeros(len(BINS), dtype=int)
    for info, fr, desc, cam in zip(infos, ranked, descs, cam_list, strict=True):
        reranked = ref_mod.rerank(fr, rule['camera_weight'], rule['quality_weight'],
                                  rule['other_camera_weight'], rule['new_box_penalty'],
                                  rule['depth_quality_shift'])
        raw, sel = fr[4], fr[5]
        scores = reranked[0][2][sel, -1].copy()
        active = scores >= 0.0
        idxs = sel[active]
        fitted = None
        if len(idxs):
            f176 = ref_mod.with_camera_features(desc, raw, cam)[active]
            std_f = ((f176[:, ref_mod.BOX_FIT_FEATURE_START:] - mean_bf) / scale_bf).clip(-6.0, 6.0)
            fitted = ref_mod.decode_repairs(raw['boxes_lidar'][idxs],
                                            np.column_stack((np.ones(len(f176)), std_f)) @ coef_bf, 1.0)

        adj = eth_mod.resize_pedestrians(raw, info, dims, (0.0, float(geom['W']), float(geom['L'])))
        if float(geom['blend']) > 0.0 and fitted is not None:
            corr = adj['boxes_lidar'][idxs].copy()
            corr[:, :3] += float(geom['blend']) * (fitted[:, :3] - corr[:, :3])
            adj = ref_mod.projected_camera_row(adj, idxs, corr, info)

        det_scores = adj['score'].astype(np.float64).copy()
        det_scores[sel] = scores
        gt = ref_mod.camera_boxes(info['annos'])
        gt_data = np.column_stack((gt['bbox'], gt['alpha']))
        frames.append(ref_mod.make_match(adj, gt, gt_data, det_scores, ev))
        bins_all.append(bin_index(np.asarray(adj['location'])[:, 2].astype(np.float64)))
        pedestrian = np.asarray(info['annos']['name']) == 'Pedestrian'
        np.add.at(gt_counts, bin_index(np.asarray(gt['location'])[pedestrian, 2]), 1)
    return frames, bins_all, gt_counts


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--out', type=Path, default=RUN / 'distance_threshold_val.json')
    ap.add_argument('--max-fp', type=int, default=244)
    ap.add_argument('--ascent-step', type=float, default=0.1)
    ap.add_argument('--ascent-range', type=float, default=0.6)
    ap.add_argument('--ascent-rounds', type=int, default=2)
    ap.add_argument('--rebuild', action='store_true', help='Ignore the cached fused frames')
    args = ap.parse_args()

    import numba
    import yaml
    for p in (ROOT, ROOT / 'tools', ROOT / 'external/OpenPCDet'):
        if str(p) not in sys.path:
            sys.path.insert(0, str(p))
    import evaluate_pedestrian_refinement as ref_mod
    lock = yaml.safe_load(LOCK_PATH.read_text(encoding='utf-8'))
    th_frozen = float(lock['fusion']['pedestrian_score_threshold'])

    ev = ref_mod.functions()
    ev['image_box_overlap'] = numba.njit(ev['image_box_overlap'])
    ev['compute_statistics_jit'] = numba.njit(ev['compute_statistics_jit'])

    if FRAMES_CACHE.is_file() and not args.rebuild:
        frames_k, depth_bins, gt_counts = pickle.loads(FRAMES_CACHE.read_bytes())
        print(f'[cache] {FRAMES_CACHE.relative_to(ROOT)} ({len(frames_k)} frames)', flush=True)
    else:
        t0 = time.monotonic()
        frames_k, depth_bins, gt_counts = build_frames(lock)
        FRAMES_CACHE.write_bytes(pickle.dumps((frames_k, depth_bins, gt_counts), protocol=4))
        print(f'[cache] built {len(frames_k)} frames in {time.monotonic() - t0:.0f}s', flush=True)

    t0 = time.monotonic()
    sealed = ref_mod.summarize(frames_k, ev, th_frozen)
    got = (sealed['tp'], sealed['fp'], sealed['fn'], round(float(sealed['3d_ap_r40_percent']), 4))
    want = (SEALED['tp'], SEALED['fp'], SEALED['fn'], SEALED['3d_ap_r40_percent'])
    if got != want:
        raise SystemExit(f'Reproduction failed at threshold {th_frozen}: got {got}, sealed {want}')
    ev_cost = time.monotonic() - t0
    print(f'[gate] sealed working point reproduced; one summarize() costs {ev_cost:.2f}s', flush=True)

    global_best = pick(sweep(frames_k, ev), args.max_fp)

    # --- study 1: operating point at a shared FP budget
    raw_alloc = args.max_fp * gt_counts / gt_counts.sum()
    alloc = np.floor(raw_alloc).astype(int)
    for i in np.argsort(-(raw_alloc - alloc))[:args.max_fp - int(alloc.sum())]:
        alloc[i] += 1
    per_bin, chosen = [], []
    for i, (lo, hi) in enumerate(BINS):
        rows = sweep(frames_k, ev, only_bin=i, depth_bins=depth_bins)
        best = pick(rows, int(alloc[i])) or rows[0]
        chosen.append(best[0])
        per_bin.append({'bin_m': [lo, None if np.isinf(hi) else hi], 'gt_pedestrians': int(gt_counts[i]),
                        'fp_budget': int(alloc[i]), 'threshold': best[0],
                        'tp_in_bin': best[1], 'fp_in_bin': best[2]})
    binned_shift = [th_frozen - c for c in chosen]
    binned = ref_mod.summarize(shift_frames(frames_k, depth_bins, binned_shift), ev, th_frozen)

    # --- study 2: per-bin score offsets with AP as the objective
    grid = np.round(np.arange(-args.ascent_range, args.ascent_range + 1e-9, args.ascent_step), 4)
    offsets = np.zeros(len(BINS))
    trace = []
    best_ap = float(sealed['3d_ap_r40_percent'])
    for round_index in range(args.ascent_rounds):
        moved = False
        for i in range(len(BINS)):
            scores = []
            for value in grid:
                trial = offsets.copy()
                trial[i] = value
                ap = float(ref_mod.summarize(shift_frames(frames_k, depth_bins, trial), ev, th_frozen)
                           ['3d_ap_r40_percent'])
                scores.append(ap)
            j = int(np.argmax(scores))
            trace.append({'round': round_index + 1, 'bin_m': list(BINS[i]), 'chosen': float(grid[j]),
                          'ap': round(scores[j], 4), 'ap_at_previous': round(
                              float(ref_mod.summarize(shift_frames(frames_k, depth_bins, offsets), ev,
                                                      th_frozen)['3d_ap_r40_percent']), 4)})
            if grid[j] != offsets[i]:
                moved = True
            offsets[i] = grid[j]
        best_ap = float(ref_mod.summarize(shift_frames(frames_k, depth_bins, offsets), ev, th_frozen)
                        ['3d_ap_r40_percent'])
        print(f'[ascent] round {round_index + 1}: offsets {offsets.tolist()} AP {best_ap:.4f}', flush=True)
        if not moved:
            break
    tuned = ref_mod.summarize(shift_frames(frames_k, depth_bins, offsets), ev, th_frozen)

    def block(summary, extra=None):
        out = {'tp': summary['tp'], 'fp': summary['fp'], 'fn': summary['fn'],
               'precision': round(float(summary['precision']), 6),
               'recall': round(float(summary['recall']), 6),
               '3d_ap_r40_percent': round(float(summary['3d_ap_r40_percent']), 4)}
        return {**out, **(extra or {})}

    report = {
        'schema': 'song_pedestrian_distance_threshold_v2',
        'split': 'val', 'frames': len(frames_k),
        'scope': 'Val only. Frozen ranking/geometry/weights. No retraining, no Holdout access.',
        'score_convention': 'Per-bin offsets applied to the reranked score, then summarize() at the '
                            'frozen threshold, identical to how depth_quality_shift is applied.',
        'reproduced_sealed': block(sealed, {'threshold': th_frozen}),
        'global_threshold': block(ref_mod.summarize(frames_k, ev, global_best[0]),
                                  {'threshold': global_best[0], 'search_max_fp': args.max_fp}),
        'operating_point_bins': {'thresholds': per_bin, 'offsets': [round(float(v), 4) for v in binned_shift]},
        'operating_point_binned': block(binned),
        'offset_grid': {'step': args.ascent_step, 'range': [-args.ascent_range, args.ascent_range]},
        'offset_trace': trace,
        'offset_tuned': block(tuned, {'offsets': [round(float(v), 4) for v in offsets.tolist()]}),
        'delta_ap': {
            'operating_point_binned': round(float(binned['3d_ap_r40_percent'])
                                            - SEALED['3d_ap_r40_percent'], 4),
            'offset_tuned': round(float(tuned['3d_ap_r40_percent']) - SEALED['3d_ap_r40_percent'], 4),
        },
    }
    args.out.write_text(json.dumps(report, ensure_ascii=False, indent=2) + '\n', encoding='utf-8')
    print(json.dumps({k: report[k] for k in ('reproduced_sealed', 'global_threshold',
                                             'operating_point_binned', 'offset_tuned', 'delta_ap')},
                     ensure_ascii=False, indent=2), flush=True)


if __name__ == '__main__':
    main()
