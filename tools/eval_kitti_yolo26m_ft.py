#!/usr/bin/env python3
"""Val-ONLY (1,218 fr) ablation for fine-tuned YOLO26m@1280 KITTI 3-class detector.

Evaluates Stage 1 Car/Cyclist 3D AP and Stage 2 4-Arch 12-Way Pedestrian 3D AP/F1
against:
  - Baseline: locked YOLO11m (Car/Ped) + YOLOv8s (Cyc) (Val 86.11% / Ped 78.29%)
  - Zero-retrain champion: RescueUnion(Y11m + COCO_Y26m>=0.20) + cw=0.5 (Val 86.30% / Ped 78.83%)
  - Fine-tuned YOLO26m@1280 standalone, WBF 50/50, RescueUnion, and TripleRescue.
Does NOT touch Holdout (986 fr).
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
from audit_perception_precision import camera_overlap
from eval_kitti_ped_2d_router import (
    BASE_VAL_CAM,
    DATA,
    ENS_DIR,
    Y26_CACHE_DIR,
    build_ped_routed_packet,
    eval_2d_pedestrian,
)
from evaluate_u1_val_fusion import select_best_threshold_under_fp
from merge_2d_camera_wbf import merge_camera_packets
from pcdet.datasets.kitti.kitti_object_eval_python import eval as kitti_eval
from train_pointpainting_u1 import CLASSES

FT_WEIGHTS = ROOT / 'outputs/three_class/yolo/yolo26m_3class_1280_amp_seed666/weights/best.pt'
FT_CACHE_DIR = ROOT / 'outputs/three_class/camera_corroboration_yolo26m_ft_1280'
COCO_Y26_VAL = Y26_CACHE_DIR / 'val_filtered.json'
OUT_JSON = ROOT / 'docs/kitti_yolo26m_ft_val_ablation.json'


def run_or_load_ft_split(split: str, frame_ids: list[str]) -> tuple[dict, dict]:
    """Run native 3-class FT YOLO26m@1280 FP16 over a KITTI split and cache JSON."""
    FT_CACHE_DIR.mkdir(parents=True, exist_ok=True)
    cache_p = FT_CACHE_DIR / f'{split}.json'
    perf_p = FT_CACHE_DIR / f'perf_{split}_rtx3050.json'

    if cache_p.is_file() and perf_p.is_file():
        print(f'[FT YOLO26m {split}] Loading cached {len(frame_ids)} predictions...', flush=True)
        return json.loads(cache_p.read_text(encoding='utf-8')), json.loads(perf_p.read_text(encoding='utf-8'))

    from ultralytics import YOLO

    if not FT_WEIGHTS.is_file():
        raise FileNotFoundError(FT_WEIGHTS)
    model = YOLO(str(FT_WEIGHTS))
    img_paths = [str(DATA / 'training/image_2' / f'{fid}.png') for fid in frame_ids]

    if torch.cuda.is_available():
        torch.cuda.synchronize()
        torch.cuda.reset_peak_memory_stats()
    _ = model.predict(img_paths[:4], device='cuda', imgsz=1280, conf=0.05, iou=0.65, half=True,
                      batch=4, verbose=False)
    if torch.cuda.is_available():
        torch.cuda.synchronize()
        torch.cuda.reset_peak_memory_stats()

    t0 = time.perf_counter()
    frames: dict[str, list[dict]] = {}
    bs = 4
    for start in range(0, len(img_paths), bs):
        batch_ids = frame_ids[start:start + bs]
        batch_paths = img_paths[start:start + bs]
        results = model.predict(
            batch_paths, device='cuda', imgsz=1280, conf=0.05, iou=0.65, half=True,
            max_det=200, batch=len(batch_paths), verbose=False,
        )
        for fid, res in zip(batch_ids, results, strict=True):
            dets = [
                {'category': int(c), 'score': float(s), 'bbox': [float(v) for v in b]}
                for b, s, c in zip(
                    res.boxes.xyxy.cpu().tolist(),
                    res.boxes.conf.cpu().tolist(),
                    res.boxes.cls.cpu().tolist(),
                )
                if int(c) in (0, 1, 2)
            ]
            dets.sort(key=lambda d: d['score'], reverse=True)
            frames[fid] = dets
        done = min(start + bs, len(img_paths))
        if done % 200 == 0 or done == len(img_paths):
            el = time.perf_counter() - t0
            print(f'[FT YOLO26m@1280 {split}] {done}/{len(img_paths)} ({done/max(el,1e-6):.1f} img/s)', flush=True)

    if torch.cuda.is_available():
        torch.cuda.synchronize()
    elapsed = time.perf_counter() - t0
    peak_alloc = torch.cuda.max_memory_allocated() / 1048576.0 if torch.cuda.is_available() else 0.0
    peak_resv = torch.cuda.max_memory_reserved() / 1048576.0 if torch.cuda.is_available() else 0.0
    perf = {
        'model': 'yolo26m_3class_1280_amp_seed666/weights/best.pt',
        'split': split,
        'imgsz': 1280,
        'batch': bs,
        'frames': len(frame_ids),
        'elapsed_s': round(elapsed, 2),
        'ms_per_fr': round(elapsed * 1000.0 / len(frame_ids), 2),
        'fps': round(len(frame_ids) / max(elapsed, 1e-6), 2),
        'peak_alloc_mb': round(peak_alloc, 1),
        'peak_reserved_mb': round(peak_resv, 1),
    }
    pkt = {'split': split, 'model': 'yolo26m_kitti_ft', 'imgsz': 1280, 'confidence_floor': 0.05, 'frames': frames}
    cache_p.write_text(json.dumps(pkt, separators=(',', ':')) + '\n', encoding='utf-8')
    perf_p.write_text(json.dumps(perf, indent=2) + '\n', encoding='utf-8')
    del model
    torch.cuda.empty_cache()
    return pkt, perf


def eval_stage1_car_cyc(val_infos: list[dict], val_base: list[dict], cam_frames: dict, weights: dict) -> dict:
    gt = [copy.deepcopy(inf['annos']) for inf in val_infos]
    det = []
    for r in val_base:
        ev = camera_overlap(r['bbox'], r['name'], cam_frames[r['frame_id']], score_weighted=True)
        sc = r['score'].astype(np.float64).copy()
        for i, cn in enumerate(r['name']):
            if cn in weights:
                sc[i] += float(weights[cn]) * float(ev[i])
        r2 = dict(r)
        r2['score'] = sc
        det.append(r2)
    _, rd = kitti_eval.get_official_eval_result(gt, det, CLASSES)
    return {
        'Car_3d': round(float(rd.get('Car_3d/moderate_R40', 0.0)), 2),
        'Car_bev': round(float(rd.get('Car_bev/moderate_R40', 0.0)), 2),
        'Cyc_3d': round(float(rd.get('Cyclist_3d/moderate_R40', 0.0)), 2),
        'Cyc_bev': round(float(rd.get('Cyclist_bev/moderate_R40', 0.0)), 2),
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
    coco_y26_pkt = json.loads(COCO_Y26_VAL.read_text(encoding='utf-8'))

    s1_summary = json.loads((ENS_DIR / 's1_car_cyc.json').read_text(encoding='utf-8'))
    locked_car = float(s1_summary['u1_fused_car_cyc_val_tuned']['Car_3d'])
    locked_cyc = float(s1_summary['u1_fused_car_cyc_val_tuned']['Cyc_3d'])

    # 1. Run/load native 3-class FT YOLO26m@1280 on Val 1,218 frames
    ft_pkt, ft_perf = run_or_load_ft_split('val', val_ids)
    print(f'[FT YOLO26m RTX3050] {ft_perf}', flush=True)

    # 2. Check Stage 1 Car / Cyclist 3D AP with locked weights (Car: 0.25, Cyclist: 0.75)
    print('\n=== STAGE 1 CAR / CYCLIST CHECK (locked weights Car=0.25, Cyc=0.75) ===', flush=True)
    wbf_all_pkt = merge_camera_packets(
        [base_cam_pkt, ft_pkt],
        weights=[0.5, 0.5],
        iou_thr=0.55,
        skip_box_thr=0.10,
    )
    cc_locked = eval_stage1_car_cyc(val_infos, val_base, base_cam_pkt['frames'], {'Car': 0.25, 'Cyclist': 0.75})
    cc_ft = eval_stage1_car_cyc(val_infos, val_base, ft_pkt['frames'], {'Car': 0.25, 'Cyclist': 0.75})
    cc_wbf = eval_stage1_car_cyc(val_infos, val_base, wbf_all_pkt['frames'], {'Car': 0.25, 'Cyclist': 0.75})
    print(f"  base (Y11m+v8s)     : Car={cc_locked['Car_3d']:.2f} (BEV {cc_locked['Car_bev']:.2f}) | Cyc={cc_locked['Cyc_3d']:.2f} (BEV {cc_locked['Cyc_bev']:.2f})", flush=True)
    print(f"  FT_Y26m standalone  : Car={cc_ft['Car_3d']:.2f} (BEV {cc_ft['Car_bev']:.2f}) | Cyc={cc_ft['Cyc_3d']:.2f} (BEV {cc_ft['Cyc_bev']:.2f})", flush=True)
    print(f"  WBF 50/50 (base+FT) : Car={cc_wbf['Car_3d']:.2f} (BEV {cc_wbf['Car_bev']:.2f}) | Cyc={cc_wbf['Cyc_3d']:.2f} (BEV {cc_wbf['Cyc_bev']:.2f})", flush=True)

    # 3. Precompute 170-d LiDAR point features once for all Pedestrian variants
    print('\n[Val 1,218] Computing 170-d LiDAR point features once...', flush=True)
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

    def eval_ped_variant(tag: str, cam_pkt: dict, *, cw: float, qw: float = 0.35, dsh: float = -0.30, car_ap: float = locked_car, cyc_ap: float = locked_cyc):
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
                fitted = ref_mod.decode_repairs(raw['boxes_lidar'][idxs], np.column_stack((np.ones(len(f176)), std_f)) @ coef_bf, 1.0)
            adj = eth_mod.resize_pedestrians(raw, info, dims, (0.0, 0.5, 1.0))
            if fitted is not None:
                corr = adj['boxes_lidar'][idxs].copy()
                corr[:, :3] += 1.0 * (fitted[:, :3] - corr[:, :3])
                adj = ref_mod.projected_camera_row(adj, idxs, corr, info)
            det_sc = adj['score'].astype(np.float64).copy()
            det_sc[sel] = sc
            gt = ref_mod.camera_boxes(info['annos'])
            frames_final.append(ref_mod.make_match(adj, gt, np.column_stack((gt['bbox'], gt['alpha'])), det_sc, ev))

        filt = [(m[0][m[2][:, -1] >= 0], m[1], m[2][m[2][:, -1] >= 0], m[3], m[4][m[2][:, -1] >= 0], *m[5:]) for m, _ in frames_final]
        th_rows = []
        for th in np.arange(0.35, 2.26, 0.025):
            tot = np.sum([stats_fn(*e, float(th), True)[:3] for e in filt], axis=0)
            th_rows.append((float(th), int(tot[0]), int(tot[1])))
        best_th = select_best_threshold_under_fp(th_rows, max_fp=244)
        m_best = ref_mod.summarize(frames_final, ev, best_th)
        ped_ap = float(m_best['3d_ap_r40_percent'])
        map_3d = round((car_ap + ped_ap + cyc_ap) / 3.0, 2)
        m2d = eval_2d_pedestrian(val_infos, cam_pkt['frames'], score_thr=0.25)
        print(
            f"[{tag:46s}] 2D(0.25) P={m2d['precision']*100:5.1f}% R={m2d['recall']*100:5.1f}% F1={m2d['f1']:.4f} | "
            f"3D Ped={ped_ap:5.2f}% mAP={map_3d:5.2f}% (th={best_th:.3f} TP={m_best['tp']} FP={m_best['fp']} FN={m_best['fn']} F1={m_best['f1']:.4f})",
            flush=True,
        )
        return {
            'cw': cw, 'qw': qw, 'dsh': dsh,
            'ped_2d_thr025': m2d,
            'car_3d_ap': round(car_ap, 2),
            'cyc_3d_ap': round(cyc_ap, 2),
            'ped_3d_ap': round(ped_ap, 2),
            'map_3d': map_3d,
            'val_th_fp244': best_th,
            'val_at_fp244': m_best,
        }

    pkt_ft_rep = build_ped_routed_packet(base_cam_pkt, ft_pkt, 'replace')
    pkt_wbf50 = build_ped_routed_packet(base_cam_pkt, ft_pkt, 'wbf_50_50')
    pkt_rescue_ft = build_ped_routed_packet(base_cam_pkt, ft_pkt, 'rescue_union', rescue_conf=0.20)
    pkt_rescue_coco = build_ped_routed_packet(base_cam_pkt, coco_y26_pkt, 'rescue_union', rescue_conf=0.20)
    pkt_triple = build_ped_routed_packet(pkt_rescue_ft, coco_y26_pkt, 'rescue_union', rescue_conf=0.20)

    print('\n=== STAGE 2 PEDESTRIAN 2D+3D VAL (1,218 FR) ABLATION ===', flush=True)
    jobs = [
        ('ref1|baseline_Y11m|cw0.0', base_cam_pkt, 0.0),
        ('ref2|champ_Rescue(Y11m+COCO_Y26m)|cw0.5', pkt_rescue_coco, 0.5),
        ('v1a|FT_Y26m_standalone|cw0.0', pkt_ft_rep, 0.0),
        ('v1b|FT_Y26m_standalone|cw0.5', pkt_ft_rep, 0.5),
        ('v2a|WBF_50_50(Y11m+FT_Y26m)|cw0.0', pkt_wbf50, 0.0),
        ('v2b|WBF_50_50(Y11m+FT_Y26m)|cw0.5', pkt_wbf50, 0.5),
        ('v3a|RescueUnion(Y11m+FT_Y26m>=0.20)|cw0.0', pkt_rescue_ft, 0.0),
        ('v3b|RescueUnion(Y11m+FT_Y26m>=0.20)|cw0.5', pkt_rescue_ft, 0.5),
        ('v4|TripleRescue(Y11m+FT+COCO>=0.20)|cw0.5', pkt_triple, 0.5),
    ]

    variants = {}
    for tag, pkt, cw in jobs:
        variants[tag] = eval_ped_variant(tag, pkt, cw=cw)

    # Identify strict winners over current champion (86.30% mAP / 78.83% Ped AP)
    best_cand_tag = None
    best_key = (86.30, 78.83, 0.7962)
    for tag, res in variants.items():
        if tag.startswith('ref'):
            continue
        k = (res['map_3d'], res['ped_3d_ap'], res['val_at_fp244']['f1'])
        if k > best_key:
            best_key = k
            best_cand_tag = tag

    report = {
        'schema': 'song_kitti_yolo26m_ft_val_ablation_v1',
        'scope': 'Val-ONLY (1,218 fr). Holdout NOT accessed in this script.',
        'ft_perf_rtx3050': ft_perf,
        'stage1_car_cyc_locked_w': {
            'base_y11m_v8s': cc_locked,
            'ft_y26m_standalone': cc_ft,
            'wbf_50_50_base_ft': cc_wbf,
        },
        'variants': variants,
        'strict_winner_over_8630': best_cand_tag,
    }
    OUT_JSON.write_text(json.dumps(report, indent=2) + '\n', encoding='utf-8')
    print(f'\nSTRICT WINNER OVER 86.30%: {best_cand_tag or "NONE (keep Y11m+COCO_Y26m RescueUnion 86.30%)"} -> {OUT_JSON}', flush=True)


if __name__ == '__main__':
    main()
