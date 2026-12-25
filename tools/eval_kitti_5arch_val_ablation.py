#!/usr/bin/env python3
"""Val-ONLY (1,218 fr) 5-Architecture 3D WBF + RescueUnion ablation with Painted Part-A2-Free.

Strictly NO Holdout access.
1. Verifies exact Val reproduction of 4-Arch 12-Way baseline (86.11%) & RescueUnion champion (86.30%).
2. Evaluates standalone Painted Part-A2-Free (ep80 orig & 4-TTA) and diagnoses 3D proposal complementarity.
3. Evaluates clean, interpretable 5-Arch WBF combinations (13-Way / 14-Way / 15-Way / 16-Way) on Val (FP <= 244),
   comparing frozen 4-Arch refiner vs retrained 5-Arch refiner (880 train frames, seed=666).
"""
from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
import copy
import json
import pickle
import sys
import time
from pathlib import Path

import numba
import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
for _p in (ROOT, ROOT / 'tools', ROOT / 'external/OpenPCDet'):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

import evaluate_pedestrian_refinement as ref_mod
import evaluate_pedestrian_robust_box_fit as robust_fit_mod
import evaluate_three_class_holdout as eth_mod
from analyze_three_class_pedestrians import training_dimensions
from analyze_vehicle_results import overlaps
from ensemble_3d_wbf import eval_kitti_val, wbf_3d_frame
from eval_kitti_ped_2d_router import build_ped_routed_packet, run_or_load_yolo26m_val
from evaluate_u1_val_fusion import select_best_threshold_under_fp
from pcdet.utils import calibration_kitti

DATA = ROOT / 'data/processed/kitti_three_class_seed666'
ENS4_DIR = ROOT / 'outputs/three_class/upgrade_v2/ensemble_4arch_12way_cp70_cp60_perclass_route'
PARTA2_DIR = ROOT / 'outputs/three_class/upgrade_v2/painted_parta2_free_u1_seed666'
BASE_VAL_CAM = ROOT / 'outputs/three_class/camera_corroboration_perclass_route_y11cp_v8cyc/val.json'
BASE_TRAIN_CAM = ROOT / 'outputs/three_class/camera_corroboration_perclass_route_y11cp_v8cyc/train.json'
ENS5_OUT_DIR = ROOT / 'outputs/three_class/upgrade_v2/ensemble_5arch_parta2_val_selected'
OUT_JSON = ROOT / 'docs/kitti_5arch_parta2_val_ablation.json'

BASE_12_DIRS = [
    ROOT / 'outputs/three_class/upgrade_v2/painted_voxel_rcnn_u1_seed666/val_fusion_yolov8s_1024',
    ROOT / 'outputs/three_class/upgrade_v2/painted_voxel_rcnn_u1_seed666/val_fusion_flip_x_yolov8s_1024',
    ROOT / 'outputs/three_class/upgrade_v2/painted_voxel_rcnn_u1_seed666/val_fusion_scale095_yolov8s_1024',
    ROOT / 'outputs/three_class/upgrade_v2/painted_voxel_rcnn_u1_seed666/val_fusion_scale105_yolov8s_1024',
    ROOT / 'outputs/three_class/upgrade_v2/painted_pv_rcnn_u1_seed666/val_fusion_yolov8s_1024',
    ROOT / 'outputs/three_class/upgrade_v2/painted_pv_rcnn_u1_seed666/val_fusion_flip_x_yolov8s_1024',
    ROOT / 'outputs/three_class/upgrade_v2/painted_pv_rcnn_u1_seed666/val_fusion_scale095_yolov8s_1024',
    ROOT / 'outputs/three_class/upgrade_v2/painted_pv_rcnn_u1_seed666/val_fusion_scale105_yolov8s_1024',
    ROOT / 'outputs/three_class/upgrade_v2/u1_val_fusion_yolov8s_1024',
    ROOT / 'outputs/three_class/upgrade_v2/u1_val_fusion_flip_x_yolov8s_1024',
    ROOT / 'outputs/three_class/upgrade_v2/painted_centerpoint_u1_seed666/val_fusion_ep70_perclass_route',
    ROOT / 'outputs/three_class/upgrade_v2/painted_centerpoint_u1_seed666/val_fusion_ep60_perclass_route',
]

PA2_DIRS = {
    'ep80_orig': PARTA2_DIR / 'val_fusion_ep80_orig',
    'ep80_flip_x': PARTA2_DIR / 'val_fusion_ep80_flip_x',
    'ep80_s095': PARTA2_DIR / 'val_fusion_ep80_scale095',
    'ep80_s105': PARTA2_DIR / 'val_fusion_ep80_scale105',
    'ep70_orig': PARTA2_DIR / 'val_fusion_ep70_orig',
}

TTA4_RATIOS = [0.2963, 0.2963, 0.2037, 0.2037]  # matches Voxel R-CNN orig/flip_x vs scale ratio


def fuse_fast(
    model_row_lists: list[list[dict]],
    class_weights: dict[str, list[float]],
    class_iou: dict[str, float],
    calibs_by_fid: dict[str, object],
    shapes_by_fid: dict[str, np.ndarray],
    *,
    pedestrian_only: bool = False,
) -> list[dict]:
    n_frames = len(model_row_lists[0])
    out = []
    for idx in range(n_frames):
        per_m = [rows[idx] for rows in model_row_lists]
        fid = per_m[0]['frame_id']
        out.append(
            wbf_3d_frame(
                fid,
                per_m,
                class_weights,
                class_iou,
                calibs_by_fid[fid],
                shapes_by_fid[fid],
                pedestrian_only=pedestrian_only,
            )
        )
    return out


def compute_descs_cached(entries: list[dict], points_by_fid: dict[str, np.ndarray]) -> list:
    out = []
    for row in entries:
        mask = row['name'] == 'Pedestrian'
        boxes = row['boxes_lidar'][mask]
        if len(boxes):
            out.append(ref_mod.point_features(points_by_fid[row['frame_id']], boxes, row['score'][mask]))
        else:
            out.append(None)
    return out


def diagnose_proposal_complementarity(
    val_infos: list[dict],
    merged_4arch: list[dict],
    merged_pa2: list[dict],
    merged_5arch: list[dict],
) -> dict:
    """Count Moderate GT Pedestrians covered at 3D IoU >= 0.50 by 4-Arch, Part-A2, and 5-Arch."""
    total_mod_gt = 0
    hit_4arch = 0
    hit_pa2 = 0
    hit_5arch = 0
    rescued_by_pa2_raw = 0
    rescued_in_5arch_wbf = 0

    for info, m4, mpa, m5 in zip(val_infos, merged_4arch, merged_pa2, merged_5arch, strict=True):
        ann = info['annos']
        gt_cam = ref_mod.camera_boxes(ann)
        names = ann['name']
        bboxes = ann['bbox']
        occ = ann['occluded']
        trunc = ann['truncated']
        mod_gt_idx = [
            i for i, nm in enumerate(names)
            if nm == 'Pedestrian' and (bboxes[i][3] - bboxes[i][1]) >= 25.0 and int(occ[i]) <= 1 and float(trunc[i]) <= 0.30
        ]
        if not mod_gt_idx:
            continue

        def max_ious(merged_row):
            pm = merged_row['name'] == 'Pedestrian'
            sub = {k: v[pm] for k, v in merged_row.items() if isinstance(v, np.ndarray)}
            sub['name'] = merged_row['name'][pm]
            if len(sub['name']) == 0:
                return np.zeros(len(gt_cam['name']))
            return overlaps(ref_mod.camera_boxes(sub), gt_cam).max(axis=0)

        iou4 = max_ious(m4)
        iou_pa = max_ious(mpa)
        iou5 = max_ious(m5)
        for gi in mod_gt_idx:
            total_mod_gt += 1
            h4 = iou4[gi] >= 0.50
            hpa = iou_pa[gi] >= 0.50
            h5 = iou5[gi] >= 0.50
            if h4:
                hit_4arch += 1
            if hpa:
                hit_pa2 += 1
            if h5:
                hit_5arch += 1
            if (not h4) and hpa:
                rescued_by_pa2_raw += 1
            if (not h4) and h5:
                rescued_in_5arch_wbf += 1

    miss_4arch = total_mod_gt - hit_4arch
    return {
        'total_moderate_ped_gt': total_mod_gt,
        'covered_iou05_4arch_12way': hit_4arch,
        'missing_iou05_4arch_12way': miss_4arch,
        'covered_iou05_parta2_4tta': hit_pa2,
        'covered_iou05_5arch_16way': hit_5arch,
        'missing_4arch_recovered_by_parta2_raw': rescued_by_pa2_raw,
        'missing_4arch_recovered_in_5arch_wbf': rescued_in_5arch_wbf,
        'recall_ceiling_4arch_pct': round(100.0 * hit_4arch / max(1, total_mod_gt), 2),
        'recall_ceiling_5arch_pct': round(100.0 * hit_5arch / max(1, total_mod_gt), 2),
    }


def main():
    t0 = time.monotonic()
    torch.set_num_threads(4)

    val_infos = pickle.loads((DATA / 'kitti_infos_val.pkl').read_bytes())
    val_ids = [inf['point_cloud']['lidar_idx'] for inf in val_infos]
    assert len(val_ids) == 1218
    tr_infos = pickle.loads((DATA / 'kitti_infos_train.pkl').read_bytes())
    tr_info_map = {inf['point_cloud']['lidar_idx']: inf for inf in tr_infos}

    wbf4_cfg = json.loads((ENS4_DIR / 'wbf_config.json').read_text(encoding='utf-8'))
    w4 = wbf4_cfg['class_weights']
    iou_cfg = wbf4_cfg['class_iou_thresh']

    base_cam_pkt = json.loads(BASE_VAL_CAM.read_text(encoding='utf-8'))
    y26_filt_pkt, _, _ = run_or_load_yolo26m_val(val_ids)
    rescue_cam_pkt = build_ped_routed_packet(base_cam_pkt, y26_filt_pkt, 'rescue_union', rescue_conf=0.20)

    # Preload Val calibs, shapes, and raw velodyne point clouds once in 8 threads
    print('[preload] Loading 1,218 Val point clouds & calibs into RAM...', flush=True)
    val_shapes = {inf['point_cloud']['lidar_idx']: inf['image']['image_shape'] for inf in val_infos}

    def _load_val_asset(fid: str):
        cal = calibration_kitti.Calibration(DATA / 'training/calib' / f'{fid}.txt')
        pts = np.fromfile(str(DATA / 'training/velodyne' / f'{fid}.bin'), dtype=np.float32).reshape(-1, 4)
        return fid, cal, pts

    with ThreadPoolExecutor(max_workers=8) as ex:
        loaded = list(ex.map(_load_val_asset, val_ids))
    val_calibs = {fid: cal for fid, cal, _ in loaded}
    val_points = {fid: pts for fid, _, pts in loaded}

    # Load 12-way + 5 Part-A2 Val prediction pickles
    b12_joint = [pickle.loads((d / 'val_joint_0.01.pkl').read_bytes()) for d in BASE_12_DIRS]
    b12_alt = [pickle.loads((d / 'val_per_class_ped_0.20.pkl').read_bytes()) for d in BASE_12_DIRS]
    pa2_joint = {k: pickle.loads((d / 'val_joint_0.01.pkl').read_bytes()) for k, d in PA2_DIRS.items()}
    pa2_alt = {k: pickle.loads((d / 'val_per_class_ped_0.20.pkl').read_bytes()) for k, d in PA2_DIRS.items()}

    dims = training_dimensions(val_ids)
    ref4_model = ref_mod.restore(ENS4_DIR / 'refiner.pt')
    bf4 = ref_mod.restore_box_fit(json.loads((ENS4_DIR / 'robust_box_fit.json').read_text(encoding='utf-8')))[0]

    ev = ref_mod.functions()
    ev['image_box_overlap'] = numba.njit(ev['image_box_overlap'])
    ev['compute_statistics_jit'] = numba.njit(ev['compute_statistics_jit'])
    stats_fn = ev['compute_statistics_jit']

    def eval_stage2(
        tag: str,
        val_base: list[dict],
        val_merged: list[dict],
        val_descs: list,
        cam_pkt: dict,
        *,
        car_ap: float,
        cyc_ap: float,
        ref_model=ref4_model,
        bf_params=bf4,
        cw: float = 0.5,
        qw: float = 0.35,
        dsh: float = -0.30,
    ) -> dict:
        mean_bf, scale_bf, coef_bf = bf_params
        cam_list = [cam_pkt['frames'][r['frame_id']] for r in val_base]
        _, eval_frames = ref_mod.evaluated_frames(
            val_infos, val_base, val_merged, cam_list, val_descs, ref_model, dims, ev, (0.0,),
            size_prior_hwl=ref_mod.LENGTH_ONLY_PRIOR,
        )
        frames0 = eval_frames[0.0]
        frames_final = []
        for info, fr, descs, cam in zip(val_infos, frames0, val_descs, cam_list, strict=True):
            reranked = ref_mod.rerank(fr, cw, qw, 0.0, 0.0, dsh)
            raw, sel = fr[4], fr[5]
            sc = reranked[0][2][sel, -1].copy()
            active = sc >= 0.0
            idxs = sel[active]
            fitted = None
            if len(idxs):
                f176 = ref_mod.with_camera_features(descs, raw, cam)[active]
                std_f = ((f176[:, ref_mod.BOX_FIT_FEATURE_START:] - mean_bf) / scale_bf).clip(-6.0, 6.0)
                fitted = ref_mod.decode_repairs(
                    raw['boxes_lidar'][idxs], np.column_stack((np.ones(len(f176)), std_f)) @ coef_bf, 1.0
                )
            adj = eth_mod.resize_pedestrians(raw, info, dims, (0.0, 0.5, 1.0))
            if fitted is not None:
                corr = adj['boxes_lidar'][idxs].copy()
                corr[:, :3] += 1.0 * (fitted[:, :3] - corr[:, :3])
                adj = ref_mod.projected_camera_row(adj, idxs, corr, info)
            det_sc = adj['score'].astype(np.float64).copy()
            det_sc[sel] = sc
            gt = ref_mod.camera_boxes(info['annos'])
            frames_final.append(ref_mod.make_match(adj, gt, np.column_stack((gt['bbox'], gt['alpha'])), det_sc, ev))

        filt = [
            (m[0][m[2][:, -1] >= 0], m[1], m[2][m[2][:, -1] >= 0], m[3], m[4][m[2][:, -1] >= 0], *m[5:])
            for m, _ in frames_final
        ]
        th_rows = []
        for th in np.arange(0.35, 2.26, 0.025):
            tot = np.sum([stats_fn(*e, float(th), True)[:3] for e in filt], axis=0)
            th_rows.append((float(th), int(tot[0]), int(tot[1])))
        best_th = select_best_threshold_under_fp(th_rows, max_fp=244)
        m_best = ref_mod.summarize(frames_final, ev, best_th)
        ped_ap = float(m_best['3d_ap_r40_percent'])
        map_3d = round((car_ap + ped_ap + cyc_ap) / 3.0, 2)
        print(
            f"[{tag:42s}] Car={car_ap:5.2f}% Ped={ped_ap:5.2f}% Cyc={cyc_ap:5.2f}% mAP={map_3d:5.2f}% | "
            f"th={best_th:.3f} TP={m_best['tp']} FP={m_best['fp']} FN={m_best['fn']} F1={m_best['f1']:.4f}",
            flush=True,
        )
        return {
            'cw': cw, 'qw': qw, 'dsh': dsh,
            'car_3d_ap': round(car_ap, 2),
            'ped_3d_ap': round(ped_ap, 2),
            'cyc_3d_ap': round(cyc_ap, 2),
            'map_3d': map_3d,
            'val_th_fp244': best_th,
            'pedestrian': {
                'tp': int(m_best['tp']),
                'fp': int(m_best['fp']),
                'fn': int(m_best['fn']),
                'precision': round(float(m_best['precision']), 4),
                'recall': round(float(m_best['recall']), 4),
                'f1': round(float(m_best['f1']), 4),
                '3d_ap_r40_percent': round(ped_ap, 4),
            },
        }

    report: dict = {
        'schema': 'song_kitti_5arch_parta2_val_ablation_v1',
        'scope': 'Val-ONLY (1,218 frames) + Train refiner (880 frames). Holdout (986 frames) strictly untouched.',
        'references': {},
        'standalone_parta2': {},
        'stage1_car_cyc_check': {},
        'variants_5arch': {},
    }

    # --- Step A: Exact 4-Arch 12-Way Reference Reproduction ---
    print('\n=== Step A: 4-Arch 12-Way Reference Reproduction ===', flush=True)
    v4_base = pickle.loads((ENS4_DIR / 'val_joint_0.01.pkl').read_bytes())
    v4_alt = pickle.loads((ENS4_DIR / 'val_per_class_ped_0.20.pkl').read_bytes())
    v4_merged = [ref_mod.merge_frame(a, b) for a, b in zip(v4_base, v4_alt, strict=True)]
    v4_descs = compute_descs_cached(v4_merged, val_points)
    s1_4 = json.loads((ENS4_DIR / 's1_car_cyc.json').read_text(encoding='utf-8'))['u1_fused_car_cyc_val_tuned']
    car4, cyc4 = float(s1_4['Car_3d']), float(s1_4['Cyc_3d'])

    ref1 = eval_stage2('ref1|4Arch12W+Y11m|cw0.0', v4_base, v4_merged, v4_descs, base_cam_pkt, car_ap=car4, cyc_ap=cyc4, cw=0.0)
    ref2 = eval_stage2('ref2|4Arch12W+Rescue(Y11m+Y26m)|cw0.5', v4_base, v4_merged, v4_descs, rescue_cam_pkt, car_ap=car4, cyc_ap=cyc4, cw=0.5)
    assert abs(ref1['map_3d'] - 86.11) < 0.05 and ref1['pedestrian']['tp'] == 928
    assert abs(ref2['map_3d'] - 86.30) < 0.05 and ref2['pedestrian']['tp'] == 957
    report['references']['ref1_4arch12w_y11m_cw0'] = ref1
    report['references']['ref2_4arch12w_champ_rescue_cw05'] = ref2

    # --- Step B: Standalone Part-A2-Free (ep80 orig & 4-TTA) ---
    print('\n=== Step B: Standalone Painted Part-A2-Free ===', flush=True)
    pa_orig_b, pa_orig_a = pa2_joint['ep80_orig'], pa2_alt['ep80_orig']
    pa_orig_m = [ref_mod.merge_frame(a, b) for a, b in zip(pa_orig_b, pa_orig_a, strict=True)]
    pa_orig_pure = eval_kitti_val(val_infos, pa_orig_b)
    pa_orig_cc = eval_kitti_val(val_infos, pa_orig_b, base_cam_pkt['frames'], {'Car': 0.25, 'Cyclist': 0.75})
    pa_orig_s2 = eval_stage2(
        'parta2_ep80_orig|Rescue|cw0.5', pa_orig_b, pa_orig_m, compute_descs_cached(pa_orig_m, val_points),
        rescue_cam_pkt, car_ap=pa_orig_cc['Car_3d'], cyc_ap=pa_orig_cc['Cyc_3d'], cw=0.5,
    )
    report['standalone_parta2']['ep80_orig'] = {'pure_3d': pa_orig_pure, 'stage1_cc': pa_orig_cc, 'full_fused_rescue': pa_orig_s2}

    pa4_w = {'Car': TTA4_RATIOS, 'Pedestrian': TTA4_RATIOS, 'Cyclist': TTA4_RATIOS}
    pa4_j_lists = [pa2_joint['ep80_orig'], pa2_joint['ep80_flip_x'], pa2_joint['ep80_s095'], pa2_joint['ep80_s105']]
    pa4_a_lists = [pa2_alt['ep80_orig'], pa2_alt['ep80_flip_x'], pa2_alt['ep80_s095'], pa2_alt['ep80_s105']]
    pa_tta4_b = fuse_fast(pa4_j_lists, pa4_w, iou_cfg, val_calibs, val_shapes)
    pa_tta4_a = fuse_fast(pa4_a_lists, pa4_w, iou_cfg, val_calibs, val_shapes)
    pa_tta4_m = [ref_mod.merge_frame(a, b) for a, b in zip(pa_tta4_b, pa_tta4_a, strict=True)]
    pa_tta4_pure = eval_kitti_val(val_infos, pa_tta4_b)
    pa_tta4_cc = eval_kitti_val(val_infos, pa_tta4_b, base_cam_pkt['frames'], {'Car': 0.25, 'Cyclist': 0.75})
    pa_tta4_s2 = eval_stage2(
        'parta2_ep80_4TTA|Rescue|cw0.5', pa_tta4_b, pa_tta4_m, compute_descs_cached(pa_tta4_m, val_points),
        rescue_cam_pkt, car_ap=pa_tta4_cc['Car_3d'], cyc_ap=pa_tta4_cc['Cyc_3d'], cw=0.5,
    )
    report['standalone_parta2']['ep80_4tta'] = {'pure_3d': pa_tta4_pure, 'stage1_cc': pa_tta4_cc, 'full_fused_rescue': pa_tta4_s2}
    print(f"  [Part-A2 Pure 3D] orig={pa_orig_pure} | 4-TTA={pa_tta4_pure}", flush=True)

    # --- Step C: Stage 1 Car / Cyclist WBF Check (16-Way: 12-Way + Part-A2 4-TTA) ---
    print('\n=== Step C: Stage 1 Car / Cyclist Check (Locked cam weights Car=0.25, Cyc=0.75) ===', flush=True)
    all16_joint = b12_joint + pa4_j_lists

    def _scale_weights(base_w: list[float], share: float, sub_ratios: list[float]) -> list[float]:
        return [round((1.0 - share) * x, 6) for x in base_w] + [round(share * r, 6) for r in sub_ratios]

    s1_checks = {}
    best_car_share, best_car_ap = 0.0, car4
    for cs in (0.0, 0.06):
        if cs == 0.0:
            s1_checks[f'car_share_{cs:.2f}'] = car4
            continue
        w_try = {
            'Car': _scale_weights(w4['Car'], cs, TTA4_RATIOS),
            'Pedestrian': _scale_weights(w4['Pedestrian'], 0.25, TTA4_RATIOS),
            'Cyclist': _scale_weights(w4['Cyclist'], 0.0, TTA4_RATIOS),
        }
        fb = fuse_fast(all16_joint, w_try, iou_cfg, val_calibs, val_shapes)
        ev_c = eval_kitti_val(val_infos, fb, base_cam_pkt['frames'], {'Car': 0.25, 'Cyclist': 0.75})['Car_3d']
        s1_checks[f'car_share_{cs:.2f}'] = ev_c
        if ev_c > best_car_ap + 0.01:
            best_car_ap, best_car_share = ev_c, cs

    best_cyc_share, best_cyc_ap = 0.0, cyc4
    for cys in (0.0, 0.08, 0.12):
        if cys == 0.0:
            s1_checks[f'cyc_share_{cys:.2f}'] = cyc4
            continue
        w_try = {
            'Car': _scale_weights(w4['Car'], 0.0, TTA4_RATIOS),
            'Pedestrian': _scale_weights(w4['Pedestrian'], 0.25, TTA4_RATIOS),
            'Cyclist': _scale_weights(w4['Cyclist'], cys, TTA4_RATIOS),
        }
        fb = fuse_fast(all16_joint, w_try, iou_cfg, val_calibs, val_shapes)
        ev_cy = eval_kitti_val(val_infos, fb, base_cam_pkt['frames'], {'Car': 0.25, 'Cyclist': 0.75})['Cyc_3d']
        s1_checks[f'cyc_share_{cys:.2f}'] = ev_cy
        if ev_cy > best_cyc_ap + 0.01:
            best_cyc_ap, best_cyc_share = ev_cy, cys

    s1_checks['selected_car_share'] = best_car_share
    s1_checks['selected_car_3d'] = round(best_car_ap, 4)
    s1_checks['selected_cyc_share'] = best_cyc_share
    s1_checks['selected_cyc_3d'] = round(best_cyc_ap, 4)
    report['stage1_car_cyc_check'] = s1_checks
    print(f"  [Stage 1 check] {s1_checks}", flush=True)

    # --- Step D: Clean 5-Arch Pedestrian WBF Ablation ---
    print('\n=== Step D: Clean 5-Arch Pedestrian WBF Ablation (Val 1,218 fr, FP <= 244) ===', flush=True)
    ped_specs = [
        ('5arch_13w_orig_w20', ['ep80_orig'], [1.0], 0.20),
        ('5arch_14w_flip2_w20', ['ep80_orig', 'ep80_flip_x'], [0.5, 0.5], 0.20),
        ('5arch_14w_flip2_w25', ['ep80_orig', 'ep80_flip_x'], [0.5, 0.5], 0.25),
        ('5arch_16w_tta4_w20', ['ep80_orig', 'ep80_flip_x', 'ep80_s095', 'ep80_s105'], TTA4_RATIOS, 0.20),
        ('5arch_16w_tta4_w25', ['ep80_orig', 'ep80_flip_x', 'ep80_s095', 'ep80_s105'], TTA4_RATIOS, 0.25),
        ('5arch_16w_tta4_w30', ['ep80_orig', 'ep80_flip_x', 'ep80_s095', 'ep80_s105'], TTA4_RATIOS, 0.30),
        ('5arch_15w_flip2_ep70_w25', ['ep80_orig', 'ep80_flip_x', 'ep70_orig'], [0.40, 0.40, 0.20], 0.25),
    ]

    best_key = None
    best_tuple = (-1.0, -1.0, -1.0)
    best_cache = None

    for key, pa_keys, sub_r, ped_share in ped_specs:
        j_lists = b12_joint + [pa2_joint[k] for k in pa_keys]
        a_lists = b12_alt + [pa2_alt[k] for k in pa_keys]
        c_share = best_car_share if len(pa_keys) == len(sub_r) else 0.0
        cy_share = best_cyc_share if len(pa_keys) == len(sub_r) else 0.0
        w_cfg = {
            'Car': _scale_weights(w4['Car'], c_share, sub_r),
            'Pedestrian': _scale_weights(w4['Pedestrian'], ped_share, sub_r),
            'Cyclist': _scale_weights(w4['Cyclist'], cy_share, sub_r),
        }
        vb = fuse_fast(j_lists, w_cfg, iou_cfg, val_calibs, val_shapes)
        va = fuse_fast(a_lists, w_cfg, iou_cfg, val_calibs, val_shapes)
        vm = [ref_mod.merge_frame(a, b) for a, b in zip(vb, va, strict=True)]
        vdescs = compute_descs_cached(vm, val_points)
        cc_s1 = eval_kitti_val(val_infos, vb, base_cam_pkt['frames'], {'Car': 0.25, 'Cyclist': 0.75})
        pure_s1 = eval_kitti_val(val_infos, vb)

        res_y11 = eval_stage2(f'{key}|Y11m|cw0.0', vb, vm, vdescs, base_cam_pkt, car_ap=cc_s1['Car_3d'], cyc_ap=cc_s1['Cyc_3d'], cw=0.0)
        res_rescue = eval_stage2(f'{key}|Rescue|cw0.5', vb, vm, vdescs, rescue_cam_pkt, car_ap=cc_s1['Car_3d'], cyc_ap=cc_s1['Cyc_3d'], cw=0.5)

        report['variants_5arch'][key] = {
            'parta2_passes': pa_keys,
            'ped_share': ped_share,
            'class_weights': w_cfg,
            'pure_3d': pure_s1,
            'stage1_tuned_cc': cc_s1,
            'y11m_cw0_frozen_refiner': res_y11,
            'rescue_cw05_frozen_refiner': res_rescue,
        }
        cand_tuple = (res_rescue['map_3d'], res_rescue['ped_3d_ap'], res_rescue['pedestrian']['f1'])
        if cand_tuple > best_tuple:
            best_tuple = cand_tuple
            best_key = key
            best_cache = (pa_keys, w_cfg, vb, va, vm, vdescs, cc_s1)

    # Proposal complementarity diagnostic using 5arch_16w_tta4_w25 (or best_cache)
    pa_keys_b, w_cfg_b, vb_b, va_b, vm_b, vdescs_b, cc_b = best_cache
    comp_diag = diagnose_proposal_complementarity(val_infos, v4_merged, pa_tta4_m, vm_b)
    report['proposal_complementarity'] = comp_diag
    print('\n=== 3D PROPOSAL COMPLEMENTARITY (IoU >= 0.50 on Val 1,218 fr) ===', flush=True)
    print(json.dumps(comp_diag, indent=2), flush=True)

    # --- Step E: Test Retraining 176-d MLP Refiner + IRLS Box-Fit on 880 Train Frames for Best 5-Arch ---
    print(f'\n=== Step E: Retraining 176-d Refiner on 880 Train Frames for {best_key} (seed=666) ===', flush=True)
    ENS5_OUT_DIR.mkdir(parents=True, exist_ok=True)
    tr_12 = [pickle.loads((d / 'train_proposals.pkl').read_bytes()) for d in BASE_12_DIRS]
    tr_pa = [pickle.loads((PA2_DIRS[k] / 'train_proposals.pkl').read_bytes()) for k in pa_keys_b]
    tr_fids = [r['frame_id'] for r in tr_12[0]]
    tr_calibs = {fid: calibration_kitti.Calibration(DATA / 'training/calib' / f'{fid}.txt') for fid in tr_fids}
    tr_shapes = {fid: tr_info_map[fid]['image']['image_shape'] for fid in tr_fids}
    tr_fused = fuse_fast(tr_12 + tr_pa, w_cfg_b, iou_cfg, tr_calibs, tr_shapes, pedestrian_only=True)

    (ENS5_OUT_DIR / 'wbf_config.json').write_text(
        json.dumps({'parta2_passes': pa_keys_b, 'class_weights': w_cfg_b, 'class_iou_thresh': iou_cfg}, indent=2) + '\n',
        encoding='utf-8',
    )
    (ENS5_OUT_DIR / 'val_joint_0.01.pkl').write_bytes(pickle.dumps(vb_b, protocol=pickle.HIGHEST_PROTOCOL))
    (ENS5_OUT_DIR / 'val_per_class_ped_0.20.pkl').write_bytes(pickle.dumps(va_b, protocol=pickle.HIGHEST_PROTOCOL))
    (ENS5_OUT_DIR / 'train_proposals.pkl').write_bytes(pickle.dumps(tr_fused, protocol=pickle.HIGHEST_PROTOCOL))

    tensors = ref_mod.prepare_training(
        ENS5_OUT_DIR / 'train_proposals.pkl',
        BASE_TRAIN_CAM,
        score_adjusted_boxes=True,
        camera_weights=None,
        camera_imgsz='ensemble',
        size_prior_hwl=ref_mod.LENGTH_ONLY_PRIOR,
    )
    (mean5, scale5, coef5), center_cnt = robust_fit_mod.fit(tensors)
    bf5_report = {
        'schema': 'song_pedestrian_robust_box_fit_v1',
        'split': 'train',
        'training_candidates': int(center_cnt),
        'selected_rule': {'box_components': 'center', 'blend': 1.0},
        'regressor': {'mean': mean5.tolist(), 'scale': scale5.tolist(), 'coefficients': coef5.tolist()},
    }
    (ENS5_OUT_DIR / 'robust_box_fit_retrained_ablation.json').write_text(json.dumps(bf5_report, indent=2) + '\n', encoding='utf-8')
    ref5_model = ref_mod.fit(tensors, epochs=40, seed=666, model_path=ENS5_OUT_DIR / 'refiner_retrained_ablation.pt')
    bf5 = ref_mod.restore_box_fit(bf5_report)[0]

    res_retrain_y11 = eval_stage2(
        f'{best_key}|RetrainedRef|Y11m|cw0.0', vb_b, vm_b, vdescs_b, base_cam_pkt,
        car_ap=cc_b['Car_3d'], cyc_ap=cc_b['Cyc_3d'], ref_model=ref5_model, bf_params=bf5, cw=0.0,
    )
    res_retrain_rescue = eval_stage2(
        f'{best_key}|RetrainedRef|Rescue|cw0.5', vb_b, vm_b, vdescs_b, rescue_cam_pkt,
        car_ap=cc_b['Car_3d'], cyc_ap=cc_b['Cyc_3d'], ref_model=ref5_model, bf_params=bf5, cw=0.5,
    )
    report['variants_5arch'][best_key]['y11m_cw0_retrained_refiner'] = res_retrain_y11
    report['variants_5arch'][best_key]['rescue_cw05_retrained_refiner'] = res_retrain_rescue
    report['variants_5arch'][best_key]['s2_train_stats'] = {
        'total_candidates': int(len(tensors[0])),
        'positive_regression_candidates': int(tensors[3].sum()),
        'center_training_candidates': int(center_cnt),
        'iou_ge_05_candidates': int((tensors[2] >= 0.5).sum()),
    }

    # Strict Holdout Gate Decision (must beat 86.30% mAP AND 78.83% Ped AP, and Car >= 91.14%, Cyc >= 88.91%)
    frozen_best = report['variants_5arch'][best_key]['rescue_cw05_frozen_refiner']
    if (res_retrain_rescue['map_3d'], res_retrain_rescue['ped_3d_ap']) > (frozen_best['map_3d'], frozen_best['ped_3d_ap']):
        chosen_refiner = 'retrained_5arch'
        chosen_res = res_retrain_rescue
        (ENS5_OUT_DIR / 'refiner.pt').write_bytes((ENS5_OUT_DIR / 'refiner_retrained_ablation.pt').read_bytes())
        (ENS5_OUT_DIR / 'robust_box_fit.json').write_bytes((ENS5_OUT_DIR / 'robust_box_fit_retrained_ablation.json').read_bytes())
    else:
        chosen_refiner = 'frozen_4arch'
        chosen_res = frozen_best
        (ENS5_OUT_DIR / 'refiner.pt').write_bytes((ENS4_DIR / 'refiner.pt').read_bytes())
        (ENS5_OUT_DIR / 'robust_box_fit.json').write_bytes((ENS4_DIR / 'robust_box_fit.json').read_bytes())

    strict_pass = (
        chosen_res['map_3d'] > 86.30
        and chosen_res['ped_3d_ap'] > 78.83
        and chosen_res['car_3d_ap'] >= 91.14
        and chosen_res['cyc_3d_ap'] >= 88.91
    )
    report['val_selection_decision'] = {
        'best_variant_key': best_key,
        'chosen_refiner': chosen_refiner,
        'chosen_result': chosen_res,
        'beats_8630_strictly': strict_pass,
        'delta_vs_8630_champ': {
            'map_3d_pp': round(chosen_res['map_3d'] - 86.30, 2),
            'ped_3d_ap_pp': round(chosen_res['ped_3d_ap'] - 78.83, 2),
            'ped_f1_pp': round((chosen_res['pedestrian']['f1'] - 0.7962) * 100.0, 2),
            'tp_delta': chosen_res['pedestrian']['tp'] - 957,
            'fp_delta': chosen_res['pedestrian']['fp'] - 225,
        },
    }
    report['elapsed_s'] = round(time.monotonic() - t0, 1)
    OUT_JSON.write_text(json.dumps(report, indent=2) + '\n', encoding='utf-8')
    print('\n=== VAL SELECTION DECISION ===', flush=True)
    print(json.dumps(report['val_selection_decision'], indent=2), flush=True)
    print(f"Saved report -> {OUT_JSON} ({report['elapsed_s']}s)", flush=True)


if __name__ == '__main__':
    main()
