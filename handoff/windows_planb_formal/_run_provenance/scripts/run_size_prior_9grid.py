#!/usr/bin/env python3
"""9-way (length_blend x width_blend) prior ablation on Plan B + YOLOv8s@1024 final pipeline.
- Grid: l_blend in {1.0, 0.5, 0.0} (prior 0.84 m) x w_blend in {1.0, 0.5, 0.0} (prior 0.61 m), h_blend = 0.0.
- Frozen models (zero retraining), strict Val-only selection (Val FP <= 250 for threshold, best Val AP/Recall for winner).
- Holdout evaluated ONCE ONLY for the single Val-selected winner at its exact Val-fixed threshold.
- Output strictly under outputs/three_class/recall_study_windows/part2_size_prior_9grid.json."""
from itertools import product
import json
from pathlib import Path
import sys

import cv2
import numba
import numpy as np
import torch

ROOT = Path('/home/song/songui').resolve()
sys.path.insert(0, str(ROOT / 'tools'))

import evaluate_pedestrian_refinement as ref_mod
from evaluate_added_pedestrians import merge_frame
from evaluate_three_class_holdout import load_split, resize_pedestrians
from analyze_three_class_pedestrians import camera_boxes, training_dimensions

DATA = ROOT / 'data/processed/kitti_three_class_seed666'
PED = 'Pedestrian'
B_3D = ROOT / 'outputs/three_class/planb_pillar012_3d'
FUSION = ROOT / 'outputs/three_class/planb_fusion_yolov8s_1024'
STUDY = ROOT / 'outputs/three_class/recall_study_windows'


def best_val_th_under_fp(matches, evaluator, max_fp=250):
    best = None
    for th in np.round(np.arange(0.30, 2.05, 0.025), 4):
        s = ref_mod.summarize(matches, evaluator, float(th))
        if s['fp'] <= max_fp:
            cand = (s['tp'], -s['fp'], float(th), s)
            if best is None or cand[:2] > best[:2]:
                best = cand
    return (best[2], best[3]) if best is not None else (2.05, ref_mod.summarize(matches, evaluator, 2.05))


def main():
    torch.set_num_threads(4)
    cv2.setNumThreads(1)

    evaluator = ref_mod.functions()
    evaluator['image_box_overlap'] = numba.njit(evaluator['image_box_overlap'])
    evaluator['compute_statistics_jit'] = numba.njit(evaluator['compute_statistics_jit'])

    model = ref_mod.restore(FUSION / 'refiner.pt')
    rank_rule = json.loads((FUSION / 'depth_ranking.json').read_text())['selected_on_validation']
    box_fit = ref_mod.restore_box_fit(json.loads((FUSION / 'robust_box_fit.json').read_text()))
    g_bf, f_bf, b_bf = box_fit

    # Precompute split features & scores once (scores depend only on original proposals, independent of size prior!)
    def prepare_split(sp):
        infos, base, ids, _ = load_split(sp, B_3D / f'{sp}_joint_0.01.pkl')
        _, alt, _, _ = load_split(sp, B_3D / f'{sp}_per_class_ped_0.20.pkl')
        cams = list(json.loads((FUSION / f'camera/{sp}.json').read_text())['frames'].values())
        dims = training_dimensions(ids)
        precomp = []
        for info, orig, altr, cam in zip(infos, base, alt, cams, strict=True):
            fid = orig['frame_id']
            pts = np.fromfile(DATA / 'training/velodyne' / f'{fid}.bin', dtype=np.float32).reshape(-1, 4)
            proposals = merge_frame(orig, altr)
            sel = np.flatnonzero(proposals['name'] == PED)
            if len(sel):
                descs = ref_mod.point_features(pts, proposals['boxes_lidar'][sel], proposals['score'][sel])
                _, quality = ref_mod.predict_frame(model, descs, proposals, cam)
                ev = ref_mod.camera_overlap(proposals['bbox'][sel], proposals['name'][sel], cam, score_weighted=True)
                wt = ref_mod.pedestrian_quality_weight(rank_rule['quality_weight'], rank_rule['depth_quality_shift'],
                                                       proposals['location'][sel, 2])
                raw_sc = (proposals['score'][sel].astype(np.float64) + rank_rule['camera_weight'] * ev
                          + wt * quality.astype(np.float64) - rank_rule['new_box_penalty'] * (sel >= len(orig['name'])))
                scores = ref_mod.suppress_duplicate_scores(proposals, sel, raw_sc)
                dw = ref_mod.with_camera_features(descs, proposals, cam)
            else:
                scores, dw = np.empty(0), None
            gt = camera_boxes(info['annos'])
            gt_data = np.column_stack((gt['bbox'], gt['alpha']))
            precomp.append((info, proposals, sel, scores, dw, gt, gt_data))
        return dims, precomp

    def eval_combo(precomp, dims, l_blend, w_blend):
        matches = []
        for info, proposals, sel, scores, dw, gt, gt_data in precomp:
            if len(sel):
                row = proposals if (l_blend == 0.0 and w_blend == 0.0) else resize_pedestrians(
                    proposals, info, dims, (0.0, float(w_blend), float(l_blend)))
                act = scores >= 0.
                if act.any():
                    ch = ref_mod.correct_pedestrian_boxes(proposals, sel[act], row, dw[act], g_bf, f_bf, b_bf)
                    row = ref_mod.projected_camera_row(row, sel[act], ch, info)
            else:
                row = proposals
            det_sc = row['score'].astype(float)
            det_sc[sel] = scores
            matches.append(ref_mod.make_match(row, gt, gt_data, det_sc, evaluator))
        return matches

    print('=== [9-grid Size Prior Ablation] Preparing VAL ===', flush=True)
    val_dims, val_pre = prepare_split('val')
    print(f'[dims hwl_m] {[round(float(x), 4) for x in val_dims]}', flush=True)

    val_grid = {}
    for l_b, w_b in product((1.0, 0.5, 0.0), (1.0, 0.5, 0.0)):
        key = f'L{l_b}_W{w_b}'
        ms = eval_combo(val_pre, val_dims, l_b, w_b)
        th_v, m_v = best_val_th_under_fp(ms, evaluator, max_fp=250)
        val_grid[key] = {'length_blend': l_b, 'width_blend': w_b, 'val_th': th_v, 'val': m_v}
        print(f'  [val] L={l_b:.1f} W={w_b:.1f} | th={th_v:.3f} | TP={m_v["tp"]:3d} FP={m_v["fp"]:3d} FN={m_v["fn"]:3d} '
              f'| R={100*m_v["recall"]:5.2f}% P={100*m_v["precision"]:5.2f}% F1={m_v["f1"]:.4f} | AP={m_v["3d_ap_r40_percent"]:.2f}%', flush=True)

    best_k = max(val_grid, key=lambda k: (val_grid[k]['val']['3d_ap_r40_percent'], val_grid[k]['val']['recall']))
    winner = val_grid[best_k]
    print(f'\n[VAL WINNER] {best_k} (L={winner["length_blend"]}, W={winner["width_blend"]}, val_th={winner["val_th"]:.3f}, '
          f'val_AP={winner["val"]["3d_ap_r40_percent"]:.2f}%)', flush=True)

    # Single-shot Holdout evaluation ONLY for the Val-selected winner at exact Val-fixed threshold!
    print('=== Evaluating single Val-selected winner ONCE on HOLDOUT ===', flush=True)
    hold_dims, hold_pre = prepare_split('holdout')
    ms_h = eval_combo(hold_pre, hold_dims, winner['length_blend'], winner['width_blend'])
    hold_m = ref_mod.summarize(ms_h, evaluator, winner['val_th'])
    print(f'[HOLDOUT @ val_th={winner["val_th"]:.3f}] {best_k} | TP={hold_m["tp"]} FP={hold_m["fp"]} FN={hold_m["fn"]} '
          f'| R={100*hold_m["recall"]:.2f}% P={100*hold_m["precision"]:.2f}% F1={hold_m["f1"]:.4f} | AP={hold_m["3d_ap_r40_percent"]:.2f}%', flush=True)

    out = {
        'training_size_prior_hwl_m': [round(float(x), 4) for x in val_dims],
        'selection_rule': 'Highest Val 3D AP_R40 (tie-break Val Recall at Val FP <= 250); Holdout evaluated ONCE at exact Val-fixed threshold.',
        'baseline_holdout_ref': {'key': 'L1.0_W0.0', 'ap_r40_percent': 59.12, 'tp': 571, 'fp': 204, 'fn': 404, 'recall_percent': 58.56},
        'val_grid': val_grid,
        'selected_on_val': best_k,
        'val_fixed_threshold': winner['val_th'],
        'holdout_winner_at_val_threshold': hold_m,
        'delta_vs_baseline_holdout': {
            'ap_pp': round(hold_m['3d_ap_r40_percent'] - 59.11741960170895, 2),
            'recall_pp': round(hold_m['recall'] * 100.0 - 58.56410256410256, 2),
            'fp_diff': int(hold_m['fp'] - 204),
            'tp_diff': int(hold_m['tp'] - 571),
        },
    }
    out_path = STUDY / 'part2_size_prior_9grid.json'
    out_path.write_text(json.dumps(out, indent=2, allow_nan=False) + '\n', encoding='utf-8')
    print(f'[SAVED] {out_path}', flush=True)


if __name__ == '__main__':
    main()
