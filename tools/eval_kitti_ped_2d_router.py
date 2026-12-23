#!/usr/bin/env python3
"""Val-ONLY (1,218 fr) 2D Pedestrian Router ablation for 4-Arch 12-Way 3D WBF.
Strictly NO Holdout access. Evaluates baseline YOLO11m vs YOLO26m (zero-retrain) + unions.
"""
from __future__ import annotations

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
for p in (ROOT, ROOT / 'tools', ROOT / 'external/OpenPCDet'):
    if str(p) not in sys.path:
        sys.path.insert(0, str(p))

import evaluate_pedestrian_refinement as ref_mod
import evaluate_three_class_holdout as eth_mod
from analyze_three_class_pedestrians import training_dimensions
from audit_perception_precision import image_box_ious
from evaluate_u1_val_fusion import select_best_threshold_under_fp
from merge_2d_camera_wbf import box_iou_2d, merge_camera_packets
from src.models.coco_road_adapter import COCO_ROAD_IDS, map_coco_to_song_classes

DATA = ROOT / 'data/processed/kitti_three_class_seed666'
ENS_DIR = ROOT / 'outputs/three_class/upgrade_v2/ensemble_4arch_12way_cp70_cp60_perclass_route'
BASE_VAL_CAM = ROOT / 'outputs/three_class/camera_corroboration_perclass_route_y11cp_v8cyc/val.json'
YOLO26M_W = Path('/mnt/c/Users/27676/AI/external/yolo26/yolo26m.pt')
Y26_CACHE_DIR = ROOT / 'outputs/three_class/camera_corroboration_yolo26m_1280'
OUT_JSON = ROOT / 'docs/kitti_ped_2d_router_val_ablation.json'

SONG_TO_CAT = {'Car': 0, 'Pedestrian': 1, 'Cyclist': 2}


def eval_2d_pedestrian(val_infos: list[dict], cam_frames: dict[str, list[dict]], score_thr: float = 0.25) -> dict:
    """Compute KITTI Moderate 2D Pedestrian P/R/F1 (IoU>=0.50, ignoring DontCare/Person_sitting/<25px)."""
    tp = fp = fn = 0
    for info in val_infos:
        fid = info['point_cloud']['lidar_idx']
        ann = info['annos']
        names = ann['name']
        bboxes = ann['bbox']
        occ = ann['occluded']
        trunc = ann['truncated']

        gt_mod = []
        gt_ign = []
        for i, nm in enumerate(names):
            bb = bboxes[i]
            h = float(bb[3] - bb[1])
            if nm == 'Pedestrian':
                if h >= 25.0 and int(occ[i]) <= 1 and float(trunc[i]) <= 0.30:
                    gt_mod.append(bb)
                else:
                    gt_ign.append(bb)
            elif nm in ('Person_sitting', 'DontCare'):
                gt_ign.append(bb)

        dets = [d for d in cam_frames[fid] if int(d['category']) == 1 and float(d['score']) >= score_thr]
        dets.sort(key=lambda d: float(d['score']), reverse=True)
        matched = [False] * len(gt_mod)
        gt_mod_arr = np.asarray(gt_mod, dtype=np.float64) if gt_mod else np.zeros((0, 4))
        gt_ign_arr = np.asarray(gt_ign, dtype=np.float64) if gt_ign else np.zeros((0, 4))

        for d in dets:
            db = np.asarray(d['bbox'], dtype=np.float64)
            hit = False
            if len(gt_mod_arr):
                ious = box_iou_2d(db, gt_mod_arr)
                order = np.argsort(-ious)
                for gi in order:
                    if ious[gi] < 0.50:
                        break
                    if not matched[gi]:
                        matched[gi] = True
                        tp += 1
                        hit = True
                        break
            if hit:
                continue
            # KITTI ignore check: small det (<25px), Person_sitting, ignored Ped, or DontCare overlap
            if (db[3] - db[1]) < 25.0:
                continue
            if len(gt_ign_arr) and float(box_iou_2d(db, gt_ign_arr).max()) >= 0.50:
                continue
            fp += 1
        fn += sum(1 for m in matched if not m)

    prec = tp / (tp + fp) if (tp + fp) else 0.0
    rec = tp / (tp + fn) if (tp + fn) else 0.0
    f1 = 2.0 * prec * rec / (prec + rec) if (prec + rec) else 0.0
    return {
        'score_thr': score_thr,
        'tp': tp, 'fp': fp, 'fn': fn,
        'precision': round(prec, 4), 'recall': round(rec, 4), 'f1': round(f1, 4),
    }


def run_or_load_yolo26m_val(val_ids: list[str]) -> tuple[dict, dict, dict]:
    """Run YOLO26m@1280 FP16 over 1,218 KITTI Val images (or load cached JSON)."""
    Y26_CACHE_DIR.mkdir(parents=True, exist_ok=True)
    filt_p = Y26_CACHE_DIR / 'val_filtered.json'
    raw_p = Y26_CACHE_DIR / 'val_raw_person.json'
    perf_p = Y26_CACHE_DIR / 'perf_rtx3050.json'

    if filt_p.is_file() and raw_p.is_file() and perf_p.is_file():
        print('[YOLO26m] Loading cached Val 1,218 predictions...', flush=True)
        return (
            json.loads(filt_p.read_text(encoding='utf-8')),
            json.loads(raw_p.read_text(encoding='utf-8')),
            json.loads(perf_p.read_text(encoding='utf-8')),
        )

    from ultralytics import YOLO

    if not YOLO26M_W.is_file():
        raise FileNotFoundError(YOLO26M_W)
    model = YOLO(str(YOLO26M_W))
    img_paths = [str(DATA / 'training/image_2' / f'{fid}.png') for fid in val_ids]

    # Warmup 4 images
    if torch.cuda.is_available():
        torch.cuda.synchronize()
        torch.cuda.reset_peak_memory_stats()
    _ = model.predict(img_paths[:4], device='cuda', imgsz=1280, conf=0.05, iou=0.65, half=True,
                      classes=list(COCO_ROAD_IDS), batch=4, verbose=False)
    if torch.cuda.is_available():
        torch.cuda.synchronize()
        torch.cuda.reset_peak_memory_stats()

    t0 = time.perf_counter()
    frames_filt: dict[str, list[dict]] = {}
    frames_raw: dict[str, list[dict]] = {}
    bs = 4
    for start in range(0, len(img_paths), bs):
        batch_ids = val_ids[start:start + bs]
        batch_paths = img_paths[start:start + bs]
        results = model.predict(
            batch_paths, device='cuda', imgsz=1280, conf=0.05, iou=0.65, half=True,
            max_det=200, classes=list(COCO_ROAD_IDS), batch=len(batch_paths), verbose=False,
        )
        for fid, res in zip(batch_ids, results, strict=True):
            raw_list = [
                {'coco_id': int(c), 'confidence': float(s), 'bbox_xyxy': [float(v) for v in b]}
                for b, s, c in zip(
                    res.boxes.xyxy.cpu().tolist(),
                    res.boxes.conf.cpu().tolist(),
                    res.boxes.cls.cpu().tolist(),
                )
            ]
            # Rider-filtered Song mapping (person+bike -> Cyclist, standalone person -> Pedestrian)
            mapped = map_coco_to_song_classes(raw_list, min_conf=0.05)
            frames_filt[fid] = [
                {'category': SONG_TO_CAT[m['class']], 'score': float(m['confidence']), 'bbox': m['bbox_xyxy']}
                for m in mapped
                if m['class'] in SONG_TO_CAT
            ]
            # Raw COCO person -> Pedestrian (cat=1) without rider merging
            raw_dets = []
            for r in raw_list:
                cid = r['coco_id']
                if cid == 0:
                    raw_dets.append({'category': 1, 'score': r['confidence'], 'bbox': r['bbox_xyxy']})
                elif cid in (2, 5, 7):
                    raw_dets.append({'category': 0, 'score': r['confidence'], 'bbox': r['bbox_xyxy']})
            frames_raw[fid] = raw_dets
        done = min(start + bs, len(img_paths))
        if done % 200 == 0 or done == len(img_paths):
            el = time.perf_counter() - t0
            print(f'[YOLO26m@1280] {done}/{len(img_paths)} ({done/max(el,1e-6):.1f} img/s)', flush=True)

    if torch.cuda.is_available():
        torch.cuda.synchronize()
    elapsed = time.perf_counter() - t0
    peak_alloc = torch.cuda.max_memory_allocated() / 1048576.0 if torch.cuda.is_available() else 0.0
    peak_resv = torch.cuda.max_memory_reserved() / 1048576.0 if torch.cuda.is_available() else 0.0
    perf = {
        'model': 'yolo26m.pt (COCO pretrained)',
        'imgsz': 1280,
        'batch': bs,
        'frames': len(val_ids),
        'elapsed_s': round(elapsed, 2),
        'ms_per_fr': round(elapsed * 1000.0 / len(val_ids), 2),
        'fps': round(len(val_ids) / max(elapsed, 1e-6), 2),
        'peak_alloc_mb': round(peak_alloc, 1),
        'peak_reserved_mb': round(peak_resv, 1),
    }
    pkt_filt = {'split': 'val', 'model': 'yolo26m_filtered', 'imgsz': 1280, 'confidence_floor': 0.05, 'frames': frames_filt}
    pkt_raw = {'split': 'val', 'model': 'yolo26m_raw_person', 'imgsz': 1280, 'confidence_floor': 0.05, 'frames': frames_raw}
    filt_p.write_text(json.dumps(pkt_filt, separators=(',', ':')) + '\n', encoding='utf-8')
    raw_p.write_text(json.dumps(pkt_raw, separators=(',', ':')) + '\n', encoding='utf-8')
    perf_p.write_text(json.dumps(perf, indent=2) + '\n', encoding='utf-8')
    del model
    torch.cuda.empty_cache()
    return pkt_filt, pkt_raw, perf


def build_ped_routed_packet(base_pkt: dict, ped_pkt: dict, mode: str, rescue_conf: float = 0.20) -> dict:
    """Keep Car(0) & Cyclist(2) from locked base_pkt; replace or combine Pedestrian(1) with ped_pkt."""
    if mode == 'replace':
        out_frames = {}
        for fid, base_dets in base_pkt['frames'].items():
            kept = [d for d in base_dets if int(d['category']) != 1]
            peds = [d for d in ped_pkt['frames'][fid] if int(d['category']) == 1]
            out_frames[fid] = kept + peds
        return {'split': 'val', 'frames': out_frames}

    if mode == 'wbf_50_50':
        return merge_camera_packets(
            [base_pkt, ped_pkt],
            weights=[0.5, 0.5],
            iou_thr=0.55,
            skip_box_thr=0.10,
            class_weights={0: [1.0, 0.0], 1: [0.5, 0.5], 2: [1.0, 0.0]},
        )

    if mode == 'rescue_union':
        out_frames = {}
        for fid, base_dets in base_pkt['frames'].items():
            out_list = list(base_dets)
            y11_peds = [d for d in base_dets if int(d['category']) == 1]
            y11_arr = np.asarray([d['bbox'] for d in y11_peds], dtype=np.float64) if y11_peds else np.zeros((0, 4))
            for d in ped_pkt['frames'][fid]:
                if int(d['category']) != 1 or float(d['score']) < rescue_conf:
                    continue
                db = np.asarray(d['bbox'], dtype=np.float64)
                if len(y11_arr) and float(box_iou_2d(db, y11_arr).max()) >= 0.50:
                    continue
                out_list.append(d)
            out_frames[fid] = out_list
        return {'split': 'val', 'frames': out_frames}

    raise ValueError(mode)


def diagnose_pedestrian_errors(
    val_infos: list[dict],
    val_merged: list[dict],
    final_rows: list[dict],
    base_cam_list: list[list[dict]],
    y26_cam_list: list[list[dict]],
    th: float,
) -> dict:
    """Decompose Moderate Pedestrian FNs and FPs on Val 1,218 frames."""
    from analyze_vehicle_results import overlaps

    fn_total = fn_no_3d_prop = fn_has_3d_below_th = 0
    fn_has_3d_no_y11 = fn_has_3d_no_y11_but_y26 = fn_has_3d_has_y11 = 0
    fn_small_h50 = fn_far_30m = fn_occluded = fn_truncated = 0

    fp_total = fp_loc_err = fp_bg_no_y11 = fp_bg_has_y11 = 0

    for info, merged, frow, cam11, cam26 in zip(val_infos, val_merged, final_rows, base_cam_list, y26_cam_list, strict=True):
        ann = info['annos']
        gt_cam = ref_mod.camera_boxes(ann)
        names = ann['name']
        bboxes = ann['bbox']
        occ = ann['occluded']
        trunc = ann['truncated']
        locs = ann['location']

        # Moderate Ped GT indices in annos
        mod_gt_idx = [
            i for i, nm in enumerate(names)
            if nm == 'Pedestrian' and (bboxes[i][3] - bboxes[i][1]) >= 25.0 and int(occ[i]) <= 1 and float(trunc[i]) <= 0.30
        ]
        all_ped_idx = [i for i, nm in enumerate(names) if nm == 'Pedestrian']

        # Final kept Ped predictions above th
        fmask = (frow['name'] == 'Pedestrian') & (frow['score'] >= th)
        f_kept = {k: v[fmask] for k, v in frow.items() if isinstance(v, np.ndarray)}
        f_kept['name'] = frow['name'][fmask]

        # All merged 3D Ped proposals before score threshold
        mmask = merged['name'] == 'Pedestrian'
        m_all = {k: v[mmask] for k, v in merged.items() if isinstance(v, np.ndarray)}
        m_all['name'] = merged['name'][mmask]

        cam11_p = [d for d in cam11 if int(d['category']) == 1]
        cam26_p = [d for d in cam26 if int(d['category']) == 1]
        c11_xy = np.asarray([d['bbox'] for d in cam11_p], dtype=np.float64) if cam11_p else np.zeros((0, 4))
        c26_xy = np.asarray([d['bbox'] for d in cam26_p], dtype=np.float64) if cam26_p else np.zeros((0, 4))

        # 3D overlaps: kept vs GT, merged vs GT
        if len(f_kept['name']) and len(gt_cam['name']):
            ov_kept = overlaps(ref_mod.camera_boxes(f_kept), gt_cam)
        else:
            ov_kept = np.zeros((len(f_kept['name']), len(gt_cam['name'])))
        if len(m_all['name']) and len(gt_cam['name']):
            ov_all = overlaps(ref_mod.camera_boxes(m_all), gt_cam)
        else:
            ov_all = np.zeros((len(m_all['name']), len(gt_cam['name'])))

        # FN decomposition on Moderate GT Pedestrians
        for gi in mod_gt_idx:
            hit_kept = (ov_kept[:, gi].max() >= 0.50) if ov_kept.shape[0] else False
            if hit_kept:
                continue
            fn_total += 1
            h2d = float(bboxes[gi][3] - bboxes[gi][1])
            z_m = float(locs[gi][2])
            if h2d < 50.0:
                fn_small_h50 += 1
            if z_m >= 30.0:
                fn_far_30m += 1
            if int(occ[gi]) >= 1:
                fn_occluded += 1
            if float(trunc[gi]) > 0.0:
                fn_truncated += 1

            best_prop_iou = float(ov_all[:, gi].max()) if ov_all.shape[0] else 0.0
            if best_prop_iou < 0.50:
                fn_no_3d_prop += 1
            else:
                fn_has_3d_below_th += 1
                pi = int(ov_all[:, gi].argmax())
                pbox = m_all['bbox'][pi]
                has11 = len(c11_xy) > 0 and float(box_iou_2d(pbox, c11_xy).max()) >= 0.30
                has26 = len(c26_xy) > 0 and float(box_iou_2d(pbox, c26_xy).max()) >= 0.30
                if has11:
                    fn_has_3d_has_y11 += 1
                else:
                    fn_has_3d_no_y11 += 1
                    if has26:
                        fn_has_3d_no_y11_but_y26 += 1

        # FP decomposition on kept predictions
        ign_gt = [i for i, nm in enumerate(names) if nm in ('Person_sitting', 'DontCare')]
        ign_xy = np.asarray([bboxes[i] for i in ign_gt], dtype=np.float64) if ign_gt else np.zeros((0, 4))
        for di in range(len(f_kept['name'])):
            best_ped_iou = float(ov_kept[di, all_ped_idx].max()) if all_ped_idx else 0.0
            if best_ped_iou >= 0.50:
                continue
            dbox = f_kept['bbox'][di]
            if (dbox[3] - dbox[1]) < 25.0:
                continue
            if len(ign_xy) and float(box_iou_2d(dbox, ign_xy).max()) >= 0.50:
                continue
            fp_total += 1
            if best_ped_iou >= 0.10:
                fp_loc_err += 1
            else:
                has11 = len(c11_xy) > 0 and float(box_iou_2d(dbox, c11_xy).max()) >= 0.30
                if has11:
                    fp_bg_has_y11 += 1
                else:
                    fp_bg_no_y11 += 1

    return {
        'fn_moderate_approx': fn_total,
        'fn_no_3d_proposal_iou05': fn_no_3d_prop,
        'fn_has_3d_proposal_below_th': fn_has_3d_below_th,
        'fn_has_3d_with_y11_2d': fn_has_3d_has_y11,
        'fn_has_3d_missing_y11_2d': fn_has_3d_no_y11,
        'fn_has_3d_missing_y11_rescued_by_y26': fn_has_3d_no_y11_but_y26,
        'fn_attr_small_h_lt_50px': fn_small_h50,
        'fn_attr_far_z_ge_30m': fn_far_30m,
        'fn_attr_occluded_ge_1': fn_occluded,
        'fn_attr_truncated_gt_0': fn_truncated,
        'fp_moderate_approx': fp_total,
        'fp_poor_3d_loc_real_ped_01_to_05': fp_loc_err,
        'fp_bg_with_y11_2d_support': fp_bg_has_y11,
        'fp_bg_without_y11_2d_support_lidar_only': fp_bg_no_y11,
    }


def main():
    torch.set_num_threads(4)
    val_infos = pickle.loads((DATA / 'kitti_infos_val.pkl').read_bytes())
    val_ids = [inf['point_cloud']['lidar_idx'] for inf in val_infos]
    assert len(val_ids) == 1218
    val_base = pickle.loads((ENS_DIR / 'val_joint_0.01.pkl').read_bytes())
    val_alt = pickle.loads((ENS_DIR / 'val_per_class_ped_0.20.pkl').read_bytes())
    val_merged = [ref_mod.merge_frame(a, b) for a, b in zip(val_base, val_alt, strict=True)]
    base_cam_pkt = json.loads(BASE_VAL_CAM.read_text(encoding='utf-8'))
    s1_summary = json.loads((ENS_DIR / 's1_car_cyc.json').read_text(encoding='utf-8'))
    car_3d = float(s1_summary['u1_fused_car_cyc_val_tuned']['Car_3d'])
    cyc_3d = float(s1_summary['u1_fused_car_cyc_val_tuned']['Cyc_3d'])

    # Step 1: Run/load YOLO26m@1280 FP16 on Val 1,218 frames
    y26_filt_pkt, y26_raw_pkt, y26_perf = run_or_load_yolo26m_val(val_ids)
    print(f"[YOLO26m RTX3050] {y26_perf}", flush=True)

    # Precompute 170-d LiDAR point features once (shared across all 2D router variants!)
    print('[Val 1,218] Computing 170-d LiDAR point features once...', flush=True)
    val_descs = ref_mod.dataset_features(val_merged)
    dims = training_dimensions(val_ids)
    ref_model = ref_mod.restore(ENS_DIR / 'refiner.pt')
    mean_bf, scale_bf, coef_bf = ref_mod.restore_box_fit(
        json.loads((ENS_DIR / 'robust_box_fit.json').read_text(encoding='utf-8'))
    )[0]

    ev = ref_mod.functions()
    ev['image_box_overlap'] = numba.njit(ev['image_box_overlap'])
    ev['compute_statistics_jit'] = numba.njit(ev['compute_statistics_jit'])
    stats_fn = ev['compute_statistics_jit']

    def eval_cam_variant(tag: str, cam_pkt: dict, *, cw: float = 0.0, qw: float = 0.35, dsh: float = -0.30, fixed_th: float | None = 0.95):
        cam_list = [cam_pkt['frames'][r['frame_id']] for r in val_base]
        _, eval_frames = ref_mod.evaluated_frames(
            val_infos, val_base, val_merged, cam_list, val_descs, ref_model, dims, ev, (0.0,),
            size_prior_hwl=ref_mod.LENGTH_ONLY_PRIOR,
        )
        frames0 = eval_frames[0.0]
        frames_final = []
        final_rows = []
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
                fitted = ref_mod.decode_repairs(raw['boxes_lidar'][idxs], np.column_stack((np.ones(len(f176)), std_f)) @ coef_bf, 1.0)
            adj = eth_mod.resize_pedestrians(raw, info, dims, (0.0, 0.5, 1.0))
            if fitted is not None:
                corr = adj['boxes_lidar'][idxs].copy()
                corr[:, :3] += 1.0 * (fitted[:, :3] - corr[:, :3])
                adj = ref_mod.projected_camera_row(adj, idxs, corr, info)
            det_sc = adj['score'].astype(np.float64).copy()
            det_sc[sel] = sc
            adj_scored = dict(adj)
            adj_scored['score'] = det_sc
            final_rows.append(adj_scored)
            gt = ref_mod.camera_boxes(info['annos'])
            frames_final.append(ref_mod.make_match(adj, gt, np.column_stack((gt['bbox'], gt['alpha'])), det_sc, ev))

        # Evaluate both locked threshold (if given) and Val FP<=244 budget threshold
        filt = [(m[0][m[2][:, -1] >= 0], m[1], m[2][m[2][:, -1] >= 0], m[3], m[4][m[2][:, -1] >= 0], *m[5:]) for m, _ in frames_final]
        th_rows = []
        for th in np.arange(0.35, 2.26, 0.025):
            tot = np.sum([stats_fn(*e, float(th), True)[:3] for e in filt], axis=0)
            th_rows.append((float(th), int(tot[0]), int(tot[1])))
        best_th = select_best_threshold_under_fp(th_rows, max_fp=244)
        m_best = ref_mod.summarize(frames_final, ev, best_th)
        m_lock = ref_mod.summarize(frames_final, ev, fixed_th) if fixed_th is not None else m_best
        ped_ap = float(m_best['3d_ap_r40_percent'])
        map_3d = round((car_3d + ped_ap + cyc_3d) / 3.0, 2)
        m_2d_025 = eval_2d_pedestrian(val_infos, cam_pkt['frames'], score_thr=0.25)
        m_2d_040 = eval_2d_pedestrian(val_infos, cam_pkt['frames'], score_thr=0.40)

        print(
            f"[{tag:36s}] 2D(0.25) P={m_2d_025['precision']*100:5.1f}% R={m_2d_025['recall']*100:5.1f}% F1={m_2d_025['f1']:.4f} | "
            f"3D Ped={ped_ap:5.2f}% mAP={map_3d:5.2f}% (th={best_th:.3f} TP={m_best['tp']} FP={m_best['fp']} FN={m_best['fn']} F1={m_best['f1']:.4f})",
            flush=True,
        )
        return {
            'cw': cw, 'qw': qw, 'dsh': dsh,
            'ped_2d_thr025': m_2d_025,
            'ped_2d_thr040': m_2d_040,
            'car_3d_ap': round(car_3d, 2),
            'cyc_3d_ap': round(cyc_3d, 2),
            'ped_3d_ap': round(ped_ap, 2),
            'map_3d': map_3d,
            'val_th_fp244': best_th,
            'val_at_fp244': m_best,
            'val_at_locked_th095': m_lock,
        }, final_rows

    variants_pkt = {
        'baseline|Y11m_1280': base_cam_pkt,
        'planA1|Y26m_1280_filtered': build_ped_routed_packet(base_cam_pkt, y26_filt_pkt, 'replace'),
        'planA2|Y26m_1280_raw_person': build_ped_routed_packet(base_cam_pkt, y26_raw_pkt, 'replace'),
        'planC1|WBF_50_50(Y11m+Y26m_filt)': build_ped_routed_packet(base_cam_pkt, y26_filt_pkt, 'wbf_50_50'),
        'planC2|RescueUnion(Y11m+Y26m>=0.20)': build_ped_routed_packet(base_cam_pkt, y26_filt_pkt, 'rescue_union', rescue_conf=0.20),
        'planC3|RescueUnion(Y11m+Y26m>=0.35)': build_ped_routed_packet(base_cam_pkt, y26_filt_pkt, 'rescue_union', rescue_conf=0.35),
    }

    report = {
        'schema': 'song_kitti_ped_2d_router_val_ablation_v1',
        'scope': 'Val-ONLY (1,218 frames). Holdout (986 frames) strictly untouched.',
        'rf_detr_status': 'UNAVAILABLE locally (no rfdetr package or weights in offline WSL2/Windows environment)',
        'yolo26m_rtx3050_perf': y26_perf,
        'variants': {},
    }

    base_final_rows = None
    for tag, pkt in variants_pkt.items():
        res, frows = eval_cam_variant(tag, pkt, cw=0.0, qw=0.35, dsh=-0.30, fixed_th=0.95)
        report['variants'][tag] = res
        if tag == 'baseline|Y11m_1280':
            base_final_rows = frows
            # Verify exact baseline reproduction (Val 86.11% / Ped 78.29% / Ped F1 0.7844)
            ok = (
                abs(res['ped_3d_ap'] - 78.29) < 0.05
                and abs(res['map_3d'] - 86.11) < 0.05
                and res['val_at_fp244']['tp'] == 928
                and res['val_at_fp244']['fp'] == 216
            )
            report['baseline_repro_ok'] = ok
            print(f"  -> Baseline 86.11% / Ped 78.29% (928/216/294) reproduction: {'OK' if ok else 'DIFF'}", flush=True)

    # Also test soft camera overlap boost (cw=0.5) on baseline, Plan A1, and Plan C2
    print('\n--- Check soft direct camera overlap boost (cw=0.5) ---', flush=True)
    for key in ('baseline|Y11m_1280', 'planA1|Y26m_1280_filtered', 'planC2|RescueUnion(Y11m+Y26m>=0.20)'):
        res_cw, _ = eval_cam_variant(f'{key}|cw0.5', variants_pkt[key], cw=0.5, qw=0.35, dsh=-0.30, fixed_th=None)
        report['variants'][f'{key}|cw0.5'] = res_cw

    # Error decomposition on baseline Val 1,218 frames
    base_cam_list = [base_cam_pkt['frames'][r['frame_id']] for r in val_base]
    y26_cam_list = [y26_filt_pkt['frames'][r['frame_id']] for r in val_base]
    diag = diagnose_pedestrian_errors(val_infos, val_merged, base_final_rows, base_cam_list, y26_cam_list, th=0.95)
    report['pedestrian_error_decomposition'] = diag
    print('\n=== BASELINE VAL PEDESTRIAN ERROR DECOMPOSITION ===', flush=True)
    print(json.dumps(diag, indent=2), flush=True)

    OUT_JSON.write_text(json.dumps(report, indent=2) + '\n', encoding='utf-8')
    print(f'Saved report -> {OUT_JSON}', flush=True)


if __name__ == '__main__':
    main()
