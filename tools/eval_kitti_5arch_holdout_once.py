#!/usr/bin/env python3
"""Single parameter-frozen Holdout (986 fr) verification of Val-selected 5-Arch 16-Way + RescueUnion.

Zero tuning on Holdout:
- 16-Way WBF weights: frozen from Val winner `5arch_16w_tta4_w25` (`Car share=0.06, Ped share=0.25, Cyc share=0.12`)
- Stage 1 Car/Cyc camera weights: frozen (`Car=0.25, Cyclist=0.75`)
- Stage 2 Refiner & IRLS Box-Fit: frozen (`ENS4_DIR/refiner.pt` & `robust_box_fit.json`, selected on Val)
- Stage 2 Ranking & Threshold: frozen (`RescueUnion(Y11m+COCO_Y26m>=0.20)`, `cw=0.5, qw=0.35, dsh=-0.30, th=1.125`)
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
from easydict import EasyDict

ROOT = Path(__file__).resolve().parents[1]
for _p in (ROOT, ROOT / 'tools', ROOT / 'external/OpenPCDet'):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

import evaluate_pedestrian_refinement as ref_mod
import evaluate_three_class_holdout as eth_mod
from analyze_three_class_pedestrians import training_dimensions
from ensemble_3d_wbf import eval_kitti_val, fuse_split_predictions
from eval_kitti_ped_2d_router import build_ped_routed_packet, eval_2d_pedestrian
from eval_kitti_ped_2d_router_holdout_once import run_or_load_yolo26m_holdout
from export_parta2_val_tta import (
    CKPT_EP80,
    CONFIG_YAML,
    DATA_ROOT,
    U8_ROOT,
    build_tta_batch,
    forward_dual_nms,
    load_fov_frame,
)
from pcdet.models import build_network
from pcdet.utils.common_utils import create_logger
from train_painted_voxel_rcnn import CLASSES, load_voxel_rcnn_configs
from train_pointpainting_u1 import create_u1_dataset

HO4_DIR = ROOT / 'outputs/three_class/upgrade_v2/ensemble_4arch_12way_holdout_once'
ENS4_VAL_DIR = ROOT / 'outputs/three_class/upgrade_v2/ensemble_4arch_12way_cp70_cp60_perclass_route'
ENS5_VAL_DIR = ROOT / 'outputs/three_class/upgrade_v2/ensemble_5arch_parta2_val_selected'
HO5_OUT_DIR = ROOT / 'outputs/three_class/upgrade_v2/ensemble_5arch_16way_holdout_once'
OUT_JSON = ROOT / 'docs/kitti_5arch_parta2_holdout_once.json'

BASE_12_HO_NAMES = [
    'vrcnn_orig',
    'vrcnn_flip_x',
    'vrcnn_s095',
    'vrcnn_s105',
    'pvrcnn_orig',
    'pvrcnn_flip_x',
    'pvrcnn_s095',
    'pvrcnn_s105',
    'pp_orig',
    'pp_flip_x',
    'cp70_orig',
    'cp60_orig',
]

PA2_HO_SPECS = [
    ('ep80_orig', False, 1.0),
    ('ep80_flip_x', True, 1.0),
    ('ep80_s095', False, 0.95),
    ('ep80_s105', False, 1.05),
]


def export_parta2_holdout_4tta() -> None:
    passes_dir = HO5_OUT_DIR / 'passes'
    if all(
        (passes_dir / name / 'holdout_joint_0.01.pkl').is_file()
        and (passes_dir / name / 'holdout_per_class_ped_0.20.pkl').is_file()
        for name, _, _ in PA2_HO_SPECS
    ):
        print('[PartA2 Holdout] All 4 TTA passes already cached.', flush=True)
        return

    ds_cfg, model_cfg, _ = load_voxel_rcnn_configs(CONFIG_YAML, DATA_ROOT)
    cfg = copy.deepcopy(ds_cfg)
    cfg['DATA_SPLIT']['test'] = 'holdout'
    cfg['INFO_PATH']['test'] = ['kitti_infos_holdout.pkl']
    ho_ds = create_u1_dataset(cfg, DATA_ROOT, U8_ROOT, False, create_logger(), 0.0)
    ho_ids = [x.strip() for x in (DATA_ROOT / 'ImageSets/holdout.txt').read_text(encoding='utf-8').splitlines() if x.strip()]
    info_ids = [inf['point_cloud']['lidar_idx'] for inf in ho_ds.kitti_infos]
    assert info_ids == ho_ids and len(ho_ids) == 986

    model = build_network(model_cfg=EasyDict(model_cfg), num_class=len(CLASSES), dataset=ho_ds).cuda()
    ck = torch.load(str(CKPT_EP80), map_location='cuda', weights_only=False)
    model.load_state_dict(ck['model_state'], strict=True)
    model.eval()
    print(f"[PartA2 Holdout] Loaded ep80 (epoch={ck['epoch']}) -> running 4-TTA over 986 frames...", flush=True)

    base_out = {name: [] for name, _, _ in PA2_HO_SPECS}
    alt_out = {name: [] for name, _, _ in PA2_HO_SPECS}
    t0 = time.monotonic()
    with torch.inference_mode(), ThreadPoolExecutor(max_workers=8) as ex:
        for step, (fid, calib, img_shape, fov_pts) in enumerate(
            ex.map(lambda idx: load_fov_frame(ho_ds, idx), range(len(ho_ds))), 1
        ):
            for name, flip_x, scale in PA2_HO_SPECS:
                b_in = build_tta_batch(ho_ds, fid, calib, img_shape, fov_pts, flip_x=flip_x, scale=scale)
                rb, ra = forward_dual_nms(model, ho_ds, b_in, flip_x=flip_x, scale=scale, ped_only_alt=False)
                base_out[name].append(rb)
                alt_out[name].append(ra)
            if step % 200 == 0 or step == len(ho_ds):
                el = time.monotonic() - t0
                print(f'  [PartA2 Holdout 4-TTA] {step}/{len(ho_ds)} ({el:.1f}s, {step/max(el,1e-6):.2f} fr/s)', flush=True)

    for name, _, _ in PA2_HO_SPECS:
        pdir = passes_dir / name
        pdir.mkdir(parents=True, exist_ok=True)
        (pdir / 'holdout_joint_0.01.pkl').write_bytes(pickle.dumps(base_out[name], protocol=pickle.HIGHEST_PROTOCOL))
        (pdir / 'holdout_per_class_ped_0.20.pkl').write_bytes(pickle.dumps(alt_out[name], protocol=pickle.HIGHEST_PROTOCOL))
    del model
    torch.cuda.empty_cache()


def main():
    t0 = time.monotonic()
    torch.set_num_threads(4)
    HO5_OUT_DIR.mkdir(parents=True, exist_ok=True)

    # 1. Export Part-A2 4-TTA passes on Holdout 986 fr
    export_parta2_holdout_4tta()

    ho_infos = pickle.loads((DATA_ROOT / 'kitti_infos_holdout.pkl').read_bytes())
    ho_ids = [inf['point_cloud']['lidar_idx'] for inf in ho_infos]
    assert len(ho_ids) == 986
    ho_info_map = {inf['point_cloud']['lidar_idx']: inf for inf in ho_infos}

    # 2. Load frozen Val-selected WBF config (`5arch_16w_tta4_w25`)
    wbf5_cfg = json.loads((ENS5_VAL_DIR / 'wbf_config.json').read_text(encoding='utf-8'))
    assert wbf5_cfg['parta2_passes'] == ['ep80_orig', 'ep80_flip_x', 'ep80_s095', 'ep80_s105']
    w5 = wbf5_cfg['class_weights']
    iou_cfg = wbf5_cfg['class_iou_thresh']

    # 3. Fuse 16-Way WBF on Holdout (12 cached 4-Arch passes + 4 Part-A2 passes)
    base_lists = [pickle.loads((HO4_DIR / 'passes' / nm / 'holdout_joint_0.01.pkl').read_bytes()) for nm in BASE_12_HO_NAMES]
    alt_lists = [pickle.loads((HO4_DIR / 'passes' / nm / 'holdout_per_class_ped_0.20.pkl').read_bytes()) for nm in BASE_12_HO_NAMES]
    for nm, _, _ in PA2_HO_SPECS:
        base_lists.append(pickle.loads((HO5_OUT_DIR / 'passes' / nm / 'holdout_joint_0.01.pkl').read_bytes()))
        alt_lists.append(pickle.loads((HO5_OUT_DIR / 'passes' / nm / 'holdout_per_class_ped_0.20.pkl').read_bytes()))

    ho5_base = fuse_split_predictions(base_lists, w5, iou_cfg, data_root=DATA_ROOT, infos_by_id=ho_info_map)
    ho5_alt = fuse_split_predictions(alt_lists, w5, iou_cfg, data_root=DATA_ROOT, infos_by_id=ho_info_map)
    (HO5_OUT_DIR / 'holdout_fused_base.pkl').write_bytes(pickle.dumps(ho5_base, protocol=pickle.HIGHEST_PROTOCOL))
    (HO5_OUT_DIR / 'holdout_fused_alt.pkl').write_bytes(pickle.dumps(ho5_alt, protocol=pickle.HIGHEST_PROTOCOL))

    # Also evaluate standalone Part-A2 Pure 3D & 4-TTA Pure 3D on Holdout for completeness
    pa_orig_ho = pickle.loads((HO5_OUT_DIR / 'passes/ep80_orig/holdout_joint_0.01.pkl').read_bytes())
    pa_orig_pure = eval_kitti_val(ho_infos, pa_orig_ho)
    tta4_r = [0.2963, 0.2963, 0.2037, 0.2037]
    pa_4tta_ho = fuse_split_predictions(
        base_lists[12:], {'Car': tta4_r, 'Pedestrian': tta4_r, 'Cyclist': tta4_r}, iou_cfg,
        data_root=DATA_ROOT, infos_by_id=ho_info_map,
    )
    pa_4tta_pure = eval_kitti_val(ho_infos, pa_4tta_ho)

    # 4. Prepare frozen 2D camera packets (`Y11m+v8s` and `RescueUnion(Y11m+COCO_Y26m>=0.20)`)
    ho_cam_base = json.loads((HO4_DIR / 'holdout_camera_perclass_route.json').read_text(encoding='utf-8'))
    y26_ho_pkt = run_or_load_yolo26m_holdout(ho_ids)
    rescue_ho_pkt = build_ped_routed_packet(ho_cam_base, y26_ho_pkt, 'rescue_union', rescue_conf=0.20)

    # Stage 1 Car & Cyclist evaluation with frozen weights {'Car': 0.25, 'Cyclist': 0.75}
    ho5_pure_3d = eval_kitti_val(ho_infos, ho5_base)
    ho5_tuned_cc = eval_kitti_val(ho_infos, ho5_base, ho_cam_base['frames'], {'Car': 0.25, 'Cyclist': 0.75})
    ho5_fixed_cc = eval_kitti_val(ho_infos, ho5_base, ho_cam_base['frames'], {'Car': 0.50, 'Cyclist': 1.00})

    # Preload 986 Holdout raw point clouds for frozen Stage 2 evaluation
    with ThreadPoolExecutor(max_workers=8) as ex:
        pts_loaded = list(
            ex.map(
                lambda fid: (fid, np.fromfile(str(DATA_ROOT / 'training/velodyne' / f'{fid}.bin'), dtype=np.float32).reshape(-1, 4)),
                ho_ids,
            )
        )
    ho_points = dict(pts_loaded)

    def _descs_fast(entries: list[dict]) -> list:
        out = []
        for row in entries:
            mask = row['name'] == 'Pedestrian'
            boxes = row['boxes_lidar'][mask]
            out.append(ref_mod.point_features(ho_points[row['frame_id']], boxes, row['score'][mask]) if len(boxes) else None)
        return out

    dims = training_dimensions(ho_ids)
    ref_model = ref_mod.restore(ENS4_VAL_DIR / 'refiner.pt')
    mean_bf, scale_bf, coef_bf = ref_mod.restore_box_fit(
        json.loads((ENS4_VAL_DIR / 'robust_box_fit.json').read_text(encoding='utf-8'))
    )[0]
    ev = ref_mod.functions()
    ev['image_box_overlap'] = numba.njit(ev['image_box_overlap'])
    ev['compute_statistics_jit'] = numba.njit(ev['compute_statistics_jit'])

    def eval_frozen_holdout(
        tag: str,
        base_rows: list[dict],
        merged_rows: list[dict],
        descs_list: list,
        cam_pkt: dict,
        *,
        car_ap: float,
        cyc_ap: float,
        cw: float,
        qw: float,
        dsh: float,
        th: float,
    ) -> dict:
        cam_list = [cam_pkt['frames'][r['frame_id']] for r in base_rows]
        _, eval_frames = ref_mod.evaluated_frames(
            ho_infos, base_rows, merged_rows, cam_list, descs_list, ref_model, dims, ev, (0.0,),
            size_prior_hwl=ref_mod.LENGTH_ONLY_PRIOR,
        )
        frames0 = eval_frames[0.0]
        frames_final = []
        for info, fr, descs, cam in zip(ho_infos, frames0, descs_list, cam_list, strict=True):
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

        m = ref_mod.summarize(frames_final, ev, th)
        ped_ap = float(m['3d_ap_r40_percent'])
        map_3d = round((car_ap + ped_ap + cyc_ap) / 3.0, 2)
        m2d = eval_2d_pedestrian(ho_infos, cam_pkt['frames'], score_thr=0.25)
        print(
            f"[HOLDOUT {tag:38s}] Car={car_ap:.2f}% Ped={ped_ap:.2f}% Cyc={cyc_ap:.2f}% mAP={map_3d:.2f}% | "
            f"TP={m['tp']} FP={m['fp']} FN={m['fn']} P={m['precision']*100:.2f}% R={m['recall']*100:.2f}% F1={m['f1']:.4f} (frozen th={th})",
            flush=True,
        )
        return {
            'frozen_rule': {'cw': cw, 'qw': qw, 'dsh': dsh, 'th': th},
            'ped_2d_thr025': m2d,
            'car_3d_ap': round(car_ap, 2),
            'ped_3d_ap': round(ped_ap, 2),
            'cyc_3d_ap': round(cyc_ap, 2),
            'map_3d': map_3d,
            'pedestrian': {
                'tp': int(m['tp']),
                'fp': int(m['fp']),
                'fn': int(m['fn']),
                'precision': round(float(m['precision']), 4),
                'recall': round(float(m['recall']), 4),
                'f1': round(float(m['f1']), 4),
                '3d_ap_r40_percent': round(ped_ap, 4),
            },
        }

    # Verify exact reproduction of 4-Arch 12-Way baseline & 4-Arch RescueUnion champion on Holdout
    ho4_base = pickle.loads((HO4_DIR / 'holdout_fused_base.pkl').read_bytes())
    ho4_alt = pickle.loads((HO4_DIR / 'holdout_fused_alt.pkl').read_bytes())
    ho4_merged = [ref_mod.merge_frame(a, b) for a, b in zip(ho4_base, ho4_alt, strict=True)]
    ho4_descs = _descs_fast(ho4_merged)
    ho4_ref = json.loads((HO4_DIR / 'holdout_result.json').read_text(encoding='utf-8'))
    car4_ho = float(ho4_ref['tuned_cc']['Car_3d'])
    cyc4_ho = float(ho4_ref['tuned_cc']['Cyc_3d'])

    ref_4arch_y11 = eval_frozen_holdout(
        'ref1|4Arch12W+Y11m|cw0.0', ho4_base, ho4_merged, ho4_descs, ho_cam_base,
        car_ap=car4_ho, cyc_ap=cyc4_ho, cw=0.0, qw=0.35, dsh=-0.30, th=0.95,
    )
    ref_4arch_rescue = eval_frozen_holdout(
        'ref2|4Arch12W+Rescue(Y11m+Y26m)|cw0.5', ho4_base, ho4_merged, ho4_descs, rescue_ho_pkt,
        car_ap=car4_ho, cyc_ap=cyc4_ho, cw=0.5, qw=0.35, dsh=-0.30, th=1.125,
    )
    assert abs(ref_4arch_y11['map_3d'] - 79.93) < 0.05 and ref_4arch_y11['pedestrian']['tp'] == 629
    assert abs(ref_4arch_rescue['map_3d'] - 80.36) < 0.05 and ref_4arch_rescue['pedestrian']['tp'] == 649

    # Evaluate single parameter-frozen 5-Arch 16-Way candidate (`5arch_16w_tta4_w25`)
    ho5_merged = [ref_mod.merge_frame(a, b) for a, b in zip(ho5_base, ho5_alt, strict=True)]
    ho5_descs = _descs_fast(ho5_merged)
    car5_ho = float(ho5_tuned_cc['Car_3d'])
    cyc5_ho = float(ho5_tuned_cc['Cyc_3d'])

    cand_5arch_y11 = eval_frozen_holdout(
        '5Arch16W(w25)+Y11m|cw0.0', ho5_base, ho5_merged, ho5_descs, ho_cam_base,
        car_ap=car5_ho, cyc_ap=cyc5_ho, cw=0.0, qw=0.35, dsh=-0.30, th=0.95,
    )
    cand_5arch_rescue = eval_frozen_holdout(
        '5Arch16W(w25)+Rescue(Y11m+Y26m)|cw0.5', ho5_base, ho5_merged, ho5_descs, rescue_ho_pkt,
        car_ap=car5_ho, cyc_ap=cyc5_ho, cw=0.5, qw=0.35, dsh=-0.30, th=1.125,
    )

    out = {
        'schema': 'song_kitti_5arch_parta2_holdout_once_v1',
        'scope': 'Single parameter-frozen Holdout (986 fr) verification of Val-selected 5arch_16w_tta4_w25. Zero Holdout tuning.',
        'frozen_wbf_config': wbf5_cfg,
        'standalone_parta2_holdout_pure_3d': {
            'ep80_orig': pa_orig_pure,
            'ep80_4tta': pa_4tta_pure,
        },
        'holdout_5arch_16way_pure_3d': ho5_pure_3d,
        'holdout_5arch_16way_stage1_fixed_cc': ho5_fixed_cc,
        'holdout_5arch_16way_stage1_tuned_cc': ho5_tuned_cc,
        'ablation_2x2_holdout': {
            '4arch_12way_y11m_cw0': ref_4arch_y11,
            '4arch_12way_rescue_cw05_prev_champ': ref_4arch_rescue,
            '5arch_16way_y11m_cw0': cand_5arch_y11,
            '5arch_16way_rescue_cw05_new_cand': cand_5arch_rescue,
        },
        'delta_vs_prev_champ_8036': {
            'car_3d_ap_pp': round(cand_5arch_rescue['car_3d_ap'] - ref_4arch_rescue['car_3d_ap'], 2),
            'ped_3d_ap_pp': round(cand_5arch_rescue['ped_3d_ap'] - ref_4arch_rescue['ped_3d_ap'], 2),
            'cyc_3d_ap_pp': round(cand_5arch_rescue['cyc_3d_ap'] - ref_4arch_rescue['cyc_3d_ap'], 2),
            'map_3d_pp': round(cand_5arch_rescue['map_3d'] - ref_4arch_rescue['map_3d'], 2),
            'ped_f1_pp': round((cand_5arch_rescue['pedestrian']['f1'] - ref_4arch_rescue['pedestrian']['f1']) * 100.0, 2),
            'tp_delta': cand_5arch_rescue['pedestrian']['tp'] - ref_4arch_rescue['pedestrian']['tp'],
            'fp_delta': cand_5arch_rescue['pedestrian']['fp'] - ref_4arch_rescue['pedestrian']['fp'],
            'fn_delta': cand_5arch_rescue['pedestrian']['fn'] - ref_4arch_rescue['pedestrian']['fn'],
        },
        'delta_vs_old_4arch_7993': {
            'car_3d_ap_pp': round(cand_5arch_rescue['car_3d_ap'] - ref_4arch_y11['car_3d_ap'], 2),
            'ped_3d_ap_pp': round(cand_5arch_rescue['ped_3d_ap'] - ref_4arch_y11['ped_3d_ap'], 2),
            'cyc_3d_ap_pp': round(cand_5arch_rescue['cyc_3d_ap'] - ref_4arch_y11['cyc_3d_ap'], 2),
            'map_3d_pp': round(cand_5arch_rescue['map_3d'] - ref_4arch_y11['map_3d'], 2),
            'ped_f1_pp': round((cand_5arch_rescue['pedestrian']['f1'] - ref_4arch_y11['pedestrian']['f1']) * 100.0, 2),
        },
        'elapsed_s': round(time.monotonic() - t0, 1),
    }
    (HO5_OUT_DIR / 'holdout_result.json').write_text(json.dumps(out, indent=2) + '\n', encoding='utf-8')
    OUT_JSON.write_text(json.dumps(out, indent=2) + '\n', encoding='utf-8')
    print('\n=== HOLDOUT SINGLE FROZEN VERIFICATION SUMMARY ===', flush=True)
    print(json.dumps(out['delta_vs_prev_champ_8036'], indent=2), flush=True)
    print(f"Saved -> {OUT_JSON} ({out['elapsed_s']}s)", flush=True)


if __name__ == '__main__':
    main()
