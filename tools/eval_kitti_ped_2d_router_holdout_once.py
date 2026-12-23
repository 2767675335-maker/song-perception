#!/usr/bin/env python3
"""Single parameter-frozen Holdout (986 fr) verification of Val-selected RescueUnion(Y11m+Y26m>=0.20)|cw=0.5.
Zero tuning on Holdout: all rules, weights, refiner, box-fit, and score threshold (1.125) are frozen from Val 1,218 fr.
"""
from __future__ import annotations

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
from eval_kitti_ped_2d_router import (
    DATA,
    ENS_DIR,
    SONG_TO_CAT,
    YOLO26M_W,
    build_ped_routed_packet,
    eval_2d_pedestrian,
)
from src.models.coco_road_adapter import COCO_ROAD_IDS, map_coco_to_song_classes

HO_DIR = ROOT / 'outputs/three_class/upgrade_v2/ensemble_4arch_12way_holdout_once'
Y26_HO_CACHE = ROOT / 'outputs/three_class/camera_corroboration_yolo26m_1280/holdout_filtered.json'
OUT_JSON = ROOT / 'docs/kitti_ped_2d_router_holdout_once.json'


def run_or_load_yolo26m_holdout(ho_ids: list[str]) -> dict:
    if Y26_HO_CACHE.is_file():
        print('[YOLO26m Holdout] Loading cached 986fr predictions...', flush=True)
        return json.loads(Y26_HO_CACHE.read_text(encoding='utf-8'))
    from ultralytics import YOLO

    Y26_HO_CACHE.parent.mkdir(parents=True, exist_ok=True)
    model = YOLO(str(YOLO26M_W))
    img_paths = [str(DATA / 'training/image_2' / f'{fid}.png') for fid in ho_ids]
    t0 = time.perf_counter()
    frames_filt: dict[str, list[dict]] = {}
    bs = 4
    for start in range(0, len(img_paths), bs):
        batch_ids = ho_ids[start:start + bs]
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
            mapped = map_coco_to_song_classes(raw_list, min_conf=0.05)
            frames_filt[fid] = [
                {'category': SONG_TO_CAT[m['class']], 'score': float(m['confidence']), 'bbox': m['bbox_xyxy']}
                for m in mapped
                if m['class'] in SONG_TO_CAT
            ]
        done = min(start + bs, len(img_paths))
        if done % 200 == 0 or done == len(img_paths):
            el = time.perf_counter() - t0
            print(f'[YOLO26m@1280 Holdout] {done}/{len(img_paths)} ({done/max(el,1e-6):.1f} img/s)', flush=True)
    pkt = {'split': 'holdout', 'model': 'yolo26m_filtered', 'imgsz': 1280, 'confidence_floor': 0.05, 'frames': frames_filt}
    Y26_HO_CACHE.write_text(json.dumps(pkt, separators=(',', ':')) + '\n', encoding='utf-8')
    del model
    torch.cuda.empty_cache()
    return pkt


def main():
    torch.set_num_threads(4)
    ho_infos = pickle.loads((DATA / 'kitti_infos_holdout.pkl').read_bytes())
    ho_ids = [inf['point_cloud']['lidar_idx'] for inf in ho_infos]
    assert len(ho_ids) == 986
    ho_base = pickle.loads((HO_DIR / 'holdout_fused_base.pkl').read_bytes())
    ho_alt = pickle.loads((HO_DIR / 'holdout_fused_alt.pkl').read_bytes())
    ho_merged = [ref_mod.merge_frame(a, b) for a, b in zip(ho_base, ho_alt, strict=True)]
    ho_cam_base = json.loads((HO_DIR / 'holdout_camera_perclass_route.json').read_text(encoding='utf-8'))
    ho_ref = json.loads((HO_DIR / 'holdout_result.json').read_text(encoding='utf-8'))
    car_3d = float(ho_ref['tuned_cc']['Car_3d'])
    cyc_3d = float(ho_ref['tuned_cc']['Cyc_3d'])

    y26_ho_pkt = run_or_load_yolo26m_holdout(ho_ids)
    rescue_ho_pkt = build_ped_routed_packet(ho_cam_base, y26_ho_pkt, 'rescue_union', rescue_conf=0.20)

    print('[Holdout 986] Computing 170-d LiDAR point features...', flush=True)
    ho_descs = ref_mod.dataset_features(ho_merged)
    dims = training_dimensions(ho_ids)
    ref_model = ref_mod.restore(ENS_DIR / 'refiner.pt')
    mean_bf, scale_bf, coef_bf = ref_mod.restore_box_fit(
        json.loads((ENS_DIR / 'robust_box_fit.json').read_text(encoding='utf-8'))
    )[0]
    ev = ref_mod.functions()
    ev['image_box_overlap'] = numba.njit(ev['image_box_overlap'])
    ev['compute_statistics_jit'] = numba.njit(ev['compute_statistics_jit'])

    def eval_frozen(tag: str, cam_pkt: dict, *, cw: float, qw: float, dsh: float, th: float) -> dict:
        cam_list = [cam_pkt['frames'][r['frame_id']] for r in ho_base]
        _, eval_frames = ref_mod.evaluated_frames(
            ho_infos, ho_base, ho_merged, cam_list, ho_descs, ref_model, dims, ev, (0.0,),
            size_prior_hwl=ref_mod.LENGTH_ONLY_PRIOR,
        )
        frames0 = eval_frames[0.0]
        frames_final = []
        for info, fr, descs, cam in zip(ho_infos, frames0, ho_descs, cam_list, strict=True):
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

        m = ref_mod.summarize(frames_final, ev, th)
        ped_ap = float(m['3d_ap_r40_percent'])
        map_3d = round((car_3d + ped_ap + cyc_3d) / 3.0, 2)
        m2d = eval_2d_pedestrian(ho_infos, cam_pkt['frames'], score_thr=0.25)
        print(
            f"[HOLDOUT {tag:34s}] 2D(0.25) P={m2d['precision']*100:5.1f}% R={m2d['recall']*100:5.1f}% F1={m2d['f1']:.4f} | "
            f"3D Car={car_3d:.2f}% Ped={ped_ap:.2f}% Cyc={cyc_3d:.2f}% mAP={map_3d:.2f}% | "
            f"TP={m['tp']} FP={m['fp']} FN={m['fn']} P={m['precision']*100:.2f}% R={m['recall']*100:.2f}% F1={m['f1']:.4f} (frozen th={th})",
            flush=True,
        )
        return {
            'frozen_rule': {'cw': cw, 'qw': qw, 'dsh': dsh, 'th': th},
            'ped_2d_thr025': m2d,
            'car_3d_ap': round(car_3d, 2),
            'ped_3d_ap': round(ped_ap, 2),
            'cyc_3d_ap': round(cyc_3d, 2),
            'map_3d': map_3d,
            'pedestrian': m,
        }

    base_res = eval_frozen('baseline|Y11m_1280', ho_cam_base, cw=0.0, qw=0.35, dsh=-0.30, th=0.95)
    cand_res = eval_frozen('planC2|RescueUnion(Y11m+Y26m)|cw0.5', rescue_ho_pkt, cw=0.5, qw=0.35, dsh=-0.30, th=1.125)

    repro_ok = (
        abs(base_res['ped_3d_ap'] - 67.19) < 0.05
        and base_res['pedestrian']['tp'] == 629
        and base_res['pedestrian']['fp'] == 236
    )
    out = {
        'schema': 'song_kitti_ped_2d_router_holdout_once_v1',
        'scope': 'Single parameter-frozen Holdout (986 fr) verification. Zero Holdout tuning.',
        'baseline_repro_ok': repro_ok,
        'baseline': base_res,
        'candidate_planC2_cw05': cand_res,
        'delta_vs_baseline': {
            'ped_3d_ap_pp': round(cand_res['ped_3d_ap'] - base_res['ped_3d_ap'], 2),
            'map_3d_pp': round(cand_res['map_3d'] - base_res['map_3d'], 2),
            'ped_f1_pp': round((cand_res['pedestrian']['f1'] - base_res['pedestrian']['f1']) * 100.0, 2),
            'tp': cand_res['pedestrian']['tp'] - base_res['pedestrian']['tp'],
            'fp': cand_res['pedestrian']['fp'] - base_res['pedestrian']['fp'],
            'fn': cand_res['pedestrian']['fn'] - base_res['pedestrian']['fn'],
        },
    }
    OUT_JSON.write_text(json.dumps(out, indent=2) + '\n', encoding='utf-8')
    print(f"Baseline repro={'OK' if repro_ok else 'DIFF'} | Delta={out['delta_vs_baseline']} -> {OUT_JSON}", flush=True)


if __name__ == '__main__':
    main()
