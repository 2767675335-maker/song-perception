#!/usr/bin/env python3
"""Val-ONLY full late-fusion pipeline for U1 (ep80): export dual-NMS proposals, retrain 176-d MLP
refiner + IRLS robust_box_fit on 880 train frames, and evaluate ranking + 27-combo (box_fit x L x W)
grid on Val (1,218 frames, Val FP <= 244). Zero Holdout access.
"""
from __future__ import annotations

import argparse
import copy
from itertools import product
import json
import pickle
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
DEFAULT_DATA = ROOT / 'data/processed/kitti_three_class_seed666'
DEFAULT_U8_ROOT = ROOT / 'outputs/three_class/upgrade_v2/u1_uint8_labels'
DEFAULT_BASE_YAML = ROOT / 'configs/planb_pointpillar_012.yaml'
DEFAULT_CKPT = ROOT / 'outputs/three_class/upgrade_v2/u1_pointpainting_pp012_bs2_amp_seed666/ckpt/checkpoint_epoch_80.pth'
DEFAULT_OUT = ROOT / 'outputs/three_class/upgrade_v2/u1_val_fusion_yolov8s_1024'
DEFAULT_VAL_CAM = ROOT / 'outputs/three_class/final_selection/yolo11m/val.json'
DEFAULT_TR_CAM = ROOT / 'outputs/three_class/final_selection/planb_fusion/camera_train/train.json'
DEFAULT_YOLO_W = ROOT / 'outputs/three_class/yolo/yolo11m_3class_1024_seed666/weights/best.pt'
DEFAULT_PLANB_VAL = ROOT / 'outputs/three_class/final_selection/planb_fusion/val_joint_0.01.pkl'


def select_best_threshold_under_fp(
    threshold_stats: list[tuple[float, int, int]],
    max_fp: int = 244,
    fallback: float = 1.025,
) -> float:
    """Given [(th, tp, fp), ...], return th maximizing (tp, -fp, th) subject to fp <= max_fp."""
    best = None
    for th, tp, fp in threshold_stats:
        if fp <= max_fp:
            cand = (int(tp), -int(fp), float(th))
            if best is None or cand > best:
                best = cand
    return round(best[2] if best is not None else fallback, 4)


def build_val_fusion_summary(
    s1: dict,
    s2: dict,
    best_rule: dict,
    best_rank_m: dict,
    planb_rule_m: dict,
    grid: dict,
    win_k: str,
    elapsed_s: float = 0.0,
) -> dict:
    """Assemble pure-Python Val-only 3-class fusion summary payload."""
    win = grid[win_k]
    pb_car = s1['planb_fused_car_cyc_val_w05_10']['Car_3d']
    pb_ped = 68.7694
    pb_cyc = s1['planb_fused_car_cyc_val_w05_10']['Cyc_3d']
    u1_car_fix = s1['u1_fused_car_cyc_val_w05_10']['Car_3d']
    u1_cyc_fix = s1['u1_fused_car_cyc_val_w05_10']['Cyc_3d']
    u1_car_tun = s1['u1_fused_car_cyc_val_tuned']['Car_3d']
    u1_cyc_tun = s1['u1_fused_car_cyc_val_tuned']['Cyc_3d']
    u1_ped = win['val']['3d_ap_r40_percent']
    return {
        'scope': 'Val-ONLY (1218 frames, KITTI Moderate AP_R40). Holdout NOT accessed.',
        's1_car_cyc': s1,
        's2_train_stats': s2,
        'ranking_val_best': {'rule': best_rule, 'val_pre_boxfit': best_rank_m},
        'ranking_planb_fixed_rule': planb_rule_m,
        'val_winner_key': win_k,
        'val_winner': win,
        'val_planb_same_geom_L1.0_W0.5': grid.get('center_1.0_L1.0_W0.5', win),
        'val_3class_comparison': {
            'planb_fused_val': {
                'Car_3d': round(pb_car, 2), 'Ped_3d': round(pb_ped, 2),
                'Cyc_3d': round(pb_cyc, 2), 'mAP_3d': round((pb_car + pb_ped + pb_cyc) / 3.0, 2),
            },
            'u1_fused_val_fixed_cc': {
                'Car_3d': round(u1_car_fix, 2), 'Ped_3d': round(u1_ped, 2),
                'Cyc_3d': round(u1_cyc_fix, 2), 'mAP_3d': round((u1_car_fix + u1_ped + u1_cyc_fix) / 3.0, 2),
            },
            'u1_fused_val_tuned_cc': {
                'Car_3d': round(u1_car_tun, 2), 'Ped_3d': round(u1_ped, 2),
                'Cyc_3d': round(u1_cyc_tun, 2), 'mAP_3d': round((u1_car_tun + u1_ped + u1_cyc_tun) / 3.0, 2),
            },
        },
        'grid_27': grid,
        'elapsed_s': round(elapsed_s, 1),
    }


def render_val_fusion_markdown(summary: dict) -> str:
    """Render Markdown Val-only fusion report with strict scientific qualifiers (no Holdout claim)."""
    s1 = summary['s1_car_cyc']
    pb_p, u1_p = s1['planb_pure_val'], s1['u1_pure_val']
    u1_fix = s1['u1_fused_car_cyc_val_w05_10']
    u1_tun = s1['u1_fused_car_cyc_val_tuned']
    comp = summary['val_3class_comparison']
    w = summary['val_winner']['val']
    u1_ped = w['3d_ap_r40_percent']
    s2 = summary['s2_train_stats']
    r = summary['ranking_val_best']['rule']
    return f"""# U1（ep80）验证集全链路后融合对照报告（1,218 帧 Val，零留出集访问）

> **评测口径**：KITTI 验证集 `1,218` 帧（按行驶序列隔离），Moderate `AP_R40`（%），`seed=666`，使用传入的二维预测，在 `train` 880 帧上从零重训 {s2['feature_dim']} 维 MLP `refiner.pt` 与 IRLS `robust_box_fit.json`，严格按 **`Val FP ≤ 244`** 锁定阈值。**留出集全程零访问**。

## 1. 验证集对照

| 方案（验证集 1,218 帧） | Car 3D (BEV) | Ped 3D | Cyc 3D (BEV) | 三类 3D mAP | Ped TP / FP / FN | Ped P / R / F1 |
|---|---:|---:|---:|---:|---|---|
| **方案 B 纯 3D** (`PP 0.12 m`) | {pb_p['Car_3d']:.2f} ({pb_p['Car_bev']:.2f}) | {pb_p['Ped_3d']:.2f} | {pb_p['Cyc_3d']:.2f} ({pb_p['Cyc_bev']:.2f}) | {pb_p['mAP_3d']:.2f} | — | — |
| **U1 纯 3D** (`PP 0.12 m + uint8 涂色`) | {u1_p['Car_3d']:.2f} ({u1_p['Car_bev']:.2f}) | {u1_p['Ped_3d']:.2f} | {u1_p['Cyc_3d']:.2f} ({u1_p['Cyc_bev']:.2f}) | {u1_p['mAP_3d']:.2f} | — | — |
| **U1 全融合（同 Car/Cyc 权重 0.5 / 1.0）** | {u1_fix['Car_3d']:.2f} ({u1_fix['Car_bev']:.2f}) | **{u1_ped:.2f}** | **{u1_fix['Cyc_3d']:.2f}** ({u1_fix['Cyc_bev']:.2f}) | **{comp['u1_fused_val_fixed_cc']['mAP_3d']:.2f}%** | **{w['tp']} / {w['fp']} / {w['fn']}** | **{100*w['precision']:.2f}% / {100*w['recall']:.2f}% / {w['f1']:.4f}** |
| **U1 全融合（Val 调优 Car/Cyc 权重）** | {u1_tun['Car_3d']:.2f} (**{u1_tun['Car_bev']:.2f}**) | **{u1_ped:.2f}** | **{u1_tun['Cyc_3d']:.2f}** (**{u1_tun['Cyc_bev']:.2f}**) | **{comp['u1_fused_val_tuned_cc']['mAP_3d']:.2f}%** | **{w['tp']} / {w['fp']} / {w['fn']}** | **{100*w['precision']:.2f}% / {100*w['recall']:.2f}% / {w['f1']:.4f}** |

## 2. 关键机制与表述口径（论文审慎边界）

- 训练候选共 {s2['total_candidates']} 条，其中正回归样本 {s2['positive_regression_candidates']} 条。
- 固定权重与验证集调权分别报告，尚未经留出集验证。
- Val 胜出配置为 `{summary['val_winner_key']}` (`th={summary['val_winner']['val_th']:.3f}`)，排序规则 `cw={r['camera_weight']}, qw={r['quality_weight']}, dsh={r['depth_quality_shift']}`。
"""


def run_stage_export(args: argparse.Namespace, *, pure_val_only: bool = False):
    import torch
    from easydict import EasyDict
    for p in (ROOT, ROOT / 'tools', ROOT / 'external/OpenPCDet'):
        if str(p) not in sys.path:
            sys.path.insert(0, str(p))
    from audit_perception_precision import camera_overlap
    from evaluate_three_class_nms import BASELINE, PED as PED_ID, select_boxes
    from pcdet.datasets.kitti.kitti_object_eval_python import eval as kitti_eval
    from pcdet.models import build_network, load_data_to_gpu
    from pcdet.utils.common_utils import create_logger
    from train_pointpainting_u1 import CLASSES, build_u1_configs, create_u1_dataset

    def make_ds(ds_cfg, split: str):
        cfg = copy.deepcopy(ds_cfg)
        cfg['DATA_SPLIT']['test'] = split
        cfg['INFO_PATH']['test'] = [f'kitti_infos_{split}.pkl']
        return create_u1_dataset(cfg, args.data_root, args.u8_root, False, create_logger(), 0.0)

    def infer_dual(model, ds, subset_ids=None, ped_only_alt=False):
        post_cfg = model.model_cfg.POST_PROCESSING
        id2i = {inf['point_cloud']['lidar_idx']: i for i, inf in enumerate(ds.kitti_infos)}
        idxs = [id2i[fid] for fid in subset_ids] if subset_ids is not None else list(range(len(ds)))
        base_rows, alt_rows = [], []
        with torch.inference_mode():
            for step, i in enumerate(idxs, 1):
                batch = ds.collate_batch([ds[i]])
                load_data_to_gpu(batch)
                with torch.amp.autocast('cuda', enabled=True):
                    for m in model.module_list:
                        batch = m(batch)
                if 'batch_box_preds' in batch:
                    boxes = batch['batch_box_preds'][0].detach().float().cpu().contiguous()
                    scores, labels = batch['batch_cls_preds'][0].detach().float().cpu().sigmoid().max(dim=1)
                    sel = select_boxes(boxes, scores, labels, post_cfg, {BASELINE: None, 'per_class_ped_0.20': 0.20})
                    if not ped_only_alt:
                        k0 = sel[BASELINE]
                        base_rows.append(ds.generate_prediction_dicts(batch, [{'pred_boxes': boxes[k0], 'pred_scores': scores[k0], 'pred_labels': labels[k0] + 1}], CLASSES)[0])
                    k1 = sel['per_class_ped_0.20']
                    if ped_only_alt:
                        k1 = k1[labels[k1] == PED_ID]
                    alt_rows.append(ds.generate_prediction_dicts(batch, [{'pred_boxes': boxes[k1], 'pred_scores': scores[k1], 'pred_labels': labels[k1] + 1}], CLASSES)[0])
                else:
                    pred_dicts, _ = model.post_processing(batch)
                    boxes = pred_dicts[0]['pred_boxes'].detach().float().cpu().contiguous()
                    scores = pred_dicts[0]['pred_scores'].detach().float().cpu().contiguous()
                    labels = (pred_dicts[0]['pred_labels'].detach().long().cpu() - 1).contiguous()
                    if not ped_only_alt:
                        row = ds.generate_prediction_dicts(batch, [{'pred_boxes': boxes, 'pred_scores': scores, 'pred_labels': labels + 1}], CLASSES)[0]
                        base_rows.append(row)
                        alt_rows.append(row)
                    else:
                        keep = labels == PED_ID
                        alt_rows.append(ds.generate_prediction_dicts(batch, [{'pred_boxes': boxes[keep], 'pred_scores': scores[keep], 'pred_labels': labels[keep] + 1}], CLASSES)[0])
                if step % 100 == 0 or step == len(idxs):
                    split = 'train' if subset_ids is not None else 'val'
                    print(f'[u1-{split}] {step}/{len(idxs)}', flush=True)
        return base_rows, alt_rows

    def eval_kitti(infos, rows, cam=None, weights=None):
        gt = [copy.deepcopy(inf['annos']) for inf in infos]
        det = rows
        if cam is not None and weights:
            det = []
            for r in rows:
                ev = camera_overlap(r['bbox'], r['name'], cam[r['frame_id']], score_weighted=True)
                sc = r['score'].astype(np.float64).copy()
                for i, cn in enumerate(r['name']):
                    if cn in weights:
                        sc[i] += float(weights[cn]) * float(ev[i])
                r2 = dict(r)
                r2['score'] = sc
                det.append(r2)
        _, rd = kitti_eval.get_official_eval_result(gt, det, CLASSES)
        out = {k: round(float(rd.get(src, 0.0)), 4) for k, src in (
            ('Car_3d', 'Car_3d/moderate_R40'), ('Car_bev', 'Car_bev/moderate_R40'),
            ('Ped_3d', 'Pedestrian_3d/moderate_R40'), ('Ped_bev', 'Pedestrian_bev/moderate_R40'),
            ('Cyc_3d', 'Cyclist_3d/moderate_R40'), ('Cyc_bev', 'Cyclist_bev/moderate_R40'),
        )}
        out['mAP_3d'] = round((out['Car_3d'] + out['Ped_3d'] + out['Cyc_3d']) / 3.0, 4)
        return out

    args.out_dir.mkdir(parents=True, exist_ok=True)
    ds_cfg, model_cfg = build_u1_configs(args.base_yaml, args.data_root)
    val_ds = make_ds(ds_cfg, 'val')
    vb_p, va_p, tp_p = args.out_dir / 'val_joint_0.01.pkl', args.out_dir / 'val_per_class_ped_0.20.pkl', args.out_dir / 'train_proposals.pkl'
    if pure_val_only:
        val_ids = (args.data_root / 'ImageSets/val.txt').read_text().split()
        info_ids = [info['point_cloud']['lidar_idx'] for info in val_ds.kitti_infos]
        if info_ids != val_ids:
            raise ValueError('Validation metadata and ImageSets/val.txt disagree')
    if pure_val_only or not (vb_p.is_file() and va_p.is_file() and tp_p.is_file()):
        model = build_network(model_cfg=EasyDict(model_cfg), num_class=len(CLASSES), dataset=val_ds).cuda()
        model.load_state_dict(torch.load(str(args.ckpt), map_location='cuda', weights_only=False)['model_state'], strict=True)
        model.eval()
        if pure_val_only:
            val_base, _ = infer_dual(model, val_ds)
            res = {'split': 'val', 'frames': len(val_ds), 'u8_root': str(args.u8_root),
                   'u1_pure_val': eval_kitti(val_ds.kitti_infos, val_base)}
            (args.out_dir / 'u1_pure_val.json').write_text(json.dumps(res, indent=2) + '\n', encoding='utf-8')
            print(json.dumps(res, indent=2), flush=True)
            return
        if not (vb_p.is_file() and va_p.is_file()):
            vb, va = infer_dual(model, val_ds)
            vb_p.write_bytes(pickle.dumps(vb, protocol=pickle.HIGHEST_PROTOCOL))
            va_p.write_bytes(pickle.dumps(va, protocol=pickle.HIGHEST_PROTOCOL))
        if not tp_p.is_file():
            tr_ids = list(json.loads(args.train_cam.read_text(encoding='utf-8'))['frames'].keys())
            tr_ds = make_ds(ds_cfg, 'train')
            _, tr_props = infer_dual(model, tr_ds, subset_ids=tr_ids, ped_only_alt=True)
            tp_p.write_bytes(pickle.dumps(tr_props, protocol=pickle.HIGHEST_PROTOCOL))

    val_base = pickle.loads(vb_p.read_bytes())
    planb_base = pickle.loads(args.planb_val.read_bytes())
    val_cam = json.loads(args.val_cam.read_text(encoding='utf-8'))['frames']
    best_w = {c: max((eval_kitti(val_ds.kitti_infos, val_base, val_cam, {c: w})[k], w) for w in (0.0, 0.25, 0.5, 0.75, 1.0))[1]
              for c, k in (('Car', 'Car_3d'), ('Cyclist', 'Cyc_3d'))}
    res = {
        'scope': 'Val-ONLY (1218 frames). Holdout NOT accessed.',
        'planb_pure_val': eval_kitti(val_ds.kitti_infos, planb_base),
        'u1_pure_val': eval_kitti(val_ds.kitti_infos, val_base),
        'planb_fused_car_cyc_val_w05_10': eval_kitti(val_ds.kitti_infos, planb_base, val_cam, {'Car': 0.5, 'Cyclist': 1.0}),
        'u1_fused_car_cyc_val_w05_10': eval_kitti(val_ds.kitti_infos, val_base, val_cam, {'Car': 0.5, 'Cyclist': 1.0}),
        'u1_fused_car_cyc_val_tuned_weights': best_w,
        'u1_fused_car_cyc_val_tuned': eval_kitti(val_ds.kitti_infos, val_base, val_cam, best_w),
    }
    (args.out_dir / 's1_car_cyc.json').write_text(json.dumps(res, indent=2) + '\n', encoding='utf-8')


def run_stage_train_refiner(args: argparse.Namespace):
    import cv2
    import torch
    for p in (ROOT, ROOT / 'tools', ROOT / 'external/OpenPCDet'):
        if str(p) not in sys.path:
            sys.path.insert(0, str(p))
    import evaluate_pedestrian_refinement as ref_mod
    import evaluate_pedestrian_robust_box_fit as robust_fit_mod

    torch.set_num_threads(4)
    cv2.setNumThreads(1)
    t0 = time.monotonic()
    is_cam_ens = bool(getattr(args, 'camera_ensemble', False))
    tensors = ref_mod.prepare_training(
        args.out_dir / 'train_proposals.pkl', args.train_cam, score_adjusted_boxes=True,
        camera_weights=None if is_cam_ens else args.yolo_weights,
        camera_imgsz='ensemble' if is_cam_ens else getattr(args, 'camera_imgsz', 1024),
        size_prior_hwl=ref_mod.LENGTH_ONLY_PRIOR,
    )
    features, _, ious, positives = tensors
    (mean, scale, coeffs), center_count = robust_fit_mod.fit(tensors)
    bf_report = {
        'schema': 'song_pedestrian_robust_box_fit_v1', 'split': 'train', 'training_candidates': int(center_count),
        'selected_rule': {'box_components': 'center', 'blend': 1.0},
        'regressor': {'mean': mean.tolist(), 'scale': scale.tolist(), 'coefficients': coeffs.tolist()},
    }
    (args.out_dir / 'robust_box_fit.json').write_text(json.dumps(bf_report, indent=2) + '\n', encoding='utf-8')
    ref_mod.fit(tensors, epochs=40, seed=666, model_path=args.out_dir / 'refiner.pt')
    stats = {
        'total_candidates': int(len(features)), 'positive_regression_candidates': int(positives.sum()),
        'center_training_candidates': int(center_count), 'iou_ge_05_candidates': int((ious >= 0.5).sum()),
        'feature_dim': int(features.shape[1]), 'planb_ref_total_candidates': 6847,
        'planb_ref_positive_regression_candidates': 1240, 'elapsed_s': round(time.monotonic() - t0, 1),
    }
    (args.out_dir / 's2_train_stats.json').write_text(json.dumps(stats, indent=2) + '\n', encoding='utf-8')


def run_stage_eval_val(args: argparse.Namespace):
    import cv2
    import numba
    import torch
    for p in (ROOT, ROOT / 'tools', ROOT / 'external/OpenPCDet'):
        if str(p) not in sys.path:
            sys.path.insert(0, str(p))
    import evaluate_pedestrian_refinement as ref_mod
    import evaluate_three_class_holdout as eth_mod
    from analyze_three_class_pedestrians import training_dimensions

    torch.set_num_threads(4)
    cv2.setNumThreads(1)
    t0 = time.monotonic()
    ev = ref_mod.functions()
    ev['image_box_overlap'] = numba.njit(ev['image_box_overlap'])
    ev['compute_statistics_jit'] = numba.njit(ev['compute_statistics_jit'])
    stats_fn = ev['compute_statistics_jit']
    sweep_fn = ref_mod._get_sweep_fn(stats_fn)
    thresholds_arr = np.arange(0.35, 2.26, 0.025, dtype=np.float64)

    def eval_th(frames):
        filt = [(m[0][m[2][:, -1] >= 0], m[1], m[2][m[2][:, -1] >= 0], m[3], m[4][m[2][:, -1] >= 0], m[5]) for m, _ in frames]
        packed = ref_mod.pack_eval_frames(filt)
        tps, fps, _ = sweep_fn(*packed, thresholds_arr)
        th_rows = [(float(th), int(tp), int(fp)) for th, tp, fp in zip(thresholds_arr, tps, fps)]
        ch = select_best_threshold_under_fp(th_rows, max_fp=244)
        return ch, ref_mod.summarize(frames, ev, ch, packed=packed)

    val_infos = pickle.loads((args.data_root / 'kitti_infos_val.pkl').read_bytes())
    val_base = pickle.loads((args.out_dir / 'val_joint_0.01.pkl').read_bytes())
    val_alt = pickle.loads((args.out_dir / 'val_per_class_ped_0.20.pkl').read_bytes())
    val_cam_dict = json.loads(args.val_cam.read_text(encoding='utf-8'))['frames']
    val_cam_list = [val_cam_dict[r['frame_id']] for r in val_base]
    val_merged = [ref_mod.merge_frame(a, b) for a, b in zip(val_base, val_alt, strict=True)]
    dims = training_dimensions([inf['point_cloud']['lidar_idx'] for inf in val_infos])
    ref_model = ref_mod.restore(args.out_dir / 'refiner.pt')
    mean_bf, scale_bf, coef_bf = ref_mod.restore_box_fit(json.loads((args.out_dir / 'robust_box_fit.json').read_text(encoding='utf-8')))[0]
    val_descs = ref_mod.dataset_features(val_merged)
    _, eval_frames = ref_mod.evaluated_frames(val_infos, val_base, val_merged, val_cam_list, val_descs, ref_model, dims, ev, (0.0,), size_prior_hwl=ref_mod.LENGTH_ONLY_PRIOR)
    frames0 = eval_frames[0.0]

    best_rule, best_rank_m, planb_rule_m = None, None, None
    for cw, qw, dsh in product((0.0, 0.5, 1.0, 1.5), (0.0, 0.35, 0.70, 1.05), (0.0, -0.30, -0.60)):
        cands = [ref_mod.rerank(fr, cw, qw, 0.0, 0.0, dsh) for fr in frames0]
        th, m = eval_th(cands)
        rule = {'geometry_strength': 0.0, 'camera_weight': cw, 'quality_weight': qw,
                'other_camera_weight': 0.0, 'new_box_penalty': 0.0, 'depth_quality_shift': dsh, 'score_threshold': th}
        if (cw, qw, dsh) == (1.0, 0.35, -0.60):
            planb_rule_m = {'rule': rule, 'val': m}
        if m['fp'] > 244:
            continue
        if best_rank_m is None or (m['3d_ap_r40_percent'], m['recall']) > (best_rank_m['3d_ap_r40_percent'], best_rank_m['recall']):
            best_rank_m, best_rule = m, rule
    if best_rule is None:
        raise ValueError('No ranking rule meets the Val false-positive budget')

    pre = []
    for info, fr, descs, cam in zip(val_infos, frames0, val_descs, val_cam_list, strict=True):
        reranked = ref_mod.rerank(fr, best_rule['camera_weight'], best_rule['quality_weight'], 0.0, 0.0, best_rule['depth_quality_shift'])
        raw, sel = fr[4], fr[5]
        sc = reranked[0][2][sel, -1].copy()
        active = sc >= 0.0
        idxs = sel[active]
        fitted = None
        if len(idxs):
            f176 = ref_mod.with_camera_features(descs, raw, cam)[active]
            std_f = ((f176[:, ref_mod.BOX_FIT_FEATURE_START:] - mean_bf) / scale_bf).clip(-6.0, 6.0)
            fitted = ref_mod.decode_repairs(raw['boxes_lidar'][idxs], np.column_stack((np.ones(len(f176)), std_f)) @ coef_bf, 1.0)
        gt = ref_mod.camera_boxes(info['annos'])
        pre.append((info, raw, sel, sc, idxs, fitted, gt, np.column_stack((gt['bbox'], gt['alpha']))))

    grid = {}
    for lb, wb in product((1.0, 0.5, 0.0), (1.0, 0.5, 0.0)):
        resized_pre = [
            (info, eth_mod.resize_pedestrians(raw, info, dims, (0.0, wb, lb)), sel, sc, idxs, fitted, gt, gt_data)
            for info, raw, sel, sc, idxs, fitted, gt, gt_data in pre
        ]
        for bf_name, bf_blend in (('none', 0.0), ('center', 0.6), ('center', 1.0)):
            key = f'{bf_name}_{bf_blend:.1f}_L{lb}_W{wb}'
            frames_k = []
            for info, adj, sel, sc, idxs, fitted, gt, gt_data in resized_pre:
                if bf_blend > 0.0 and fitted is not None:
                    corr = adj['boxes_lidar'][idxs].copy()
                    corr[:, :3] += bf_blend * (fitted[:, :3] - corr[:, :3])
                    adj = ref_mod.projected_camera_row(adj, idxs, corr, info)
                det_sc = adj['score'].astype(np.float64).copy()
                det_sc[sel] = sc
                frames_k.append(ref_mod.make_match(adj, gt, gt_data, det_sc, ev))
            th, m = eval_th(frames_k)
            grid[key] = {'box_fit': bf_name, 'blend': bf_blend, 'L': lb, 'W': wb, 'val_th': th, 'val': m}

    eligible = (key for key, result in grid.items() if result['val']['fp'] <= 244)
    win_k = max(eligible, key=lambda k: (grid[k]['val']['3d_ap_r40_percent'], grid[k]['val']['recall']), default=None)
    if win_k is None:
        raise ValueError('No geometry configuration meets the Val false-positive budget')
    s1 = json.loads((args.out_dir / 's1_car_cyc.json').read_text(encoding='utf-8'))
    s2 = json.loads((args.out_dir / 's2_train_stats.json').read_text(encoding='utf-8'))
    summary = build_val_fusion_summary(s1, s2, best_rule, best_rank_m, planb_rule_m, grid, win_k, time.monotonic() - t0)
    (args.out_dir / 'u1_val_fusion_summary.json').write_text(json.dumps(summary, ensure_ascii=False, indent=2) + '\n', encoding='utf-8')
    (args.out_dir / 'u1_val_fusion_report.md').write_text(render_val_fusion_markdown(summary), encoding='utf-8')
    print(f'[VAL FUSION DONE] winner={win_k} Val Ped={summary["val_winner"]["val"]["3d_ap_r40_percent"]:.2f}%', flush=True)


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--stage', choices=('pure-val', 'export', 'train-refiner', 'eval-val', 'all'), default='all')
    ap.add_argument('--data-root', type=Path, default=DEFAULT_DATA)
    ap.add_argument('--u8-root', type=Path, default=DEFAULT_U8_ROOT)
    ap.add_argument('--base-yaml', type=Path, default=DEFAULT_BASE_YAML)
    ap.add_argument('--ckpt', type=Path, default=DEFAULT_CKPT)
    ap.add_argument('--out-dir', type=Path, default=DEFAULT_OUT)
    ap.add_argument('--val-cam', type=Path, default=DEFAULT_VAL_CAM)
    ap.add_argument('--train-cam', type=Path, default=DEFAULT_TR_CAM)
    ap.add_argument('--yolo-weights', type=Path, default=DEFAULT_YOLO_W)
    ap.add_argument('--planb-val', type=Path, default=DEFAULT_PLANB_VAL)
    return ap.parse_args(argv)


def main(argv: list[str] | None = None):
    args = parse_args(argv)
    if args.stage == 'pure-val':
        run_stage_export(args, pure_val_only=True)
        return
    if args.stage in ('export', 'all'):
        run_stage_export(args)
    if args.stage in ('train-refiner', 'all'):
        run_stage_train_refiner(args)
    if args.stage in ('eval-val', 'all'):
        run_stage_eval_val(args)


if __name__ == '__main__':
    main()
