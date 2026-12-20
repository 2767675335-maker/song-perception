#!/usr/bin/env python3
"""Frozen single-shot Holdout evaluation for configs/ensemble_4arch_12way_lock.yaml.

Stages:
  self-test     : Reproduce the frozen 86.04% / 86.11% / Ped 78.29% (928/216/294) on Val.
  export-2d     : Run YOLO11m@1280 (Car/Ped) + YOLOv8s@1024 (Cyc) on holdout (986 frames).
  export-3d     : Run all 12 frozen 3D passes on holdout (resumable, skips existing).
  eval-holdout  : Fuse 12-way WBF + frozen Stage 1/2 + frozen threshold 0.95 on holdout.
"""
from __future__ import annotations

import argparse
import copy
import hashlib
import json
import pickle
import sys
import time
from pathlib import Path

import numpy as np
import yaml

ROOT = Path(__file__).resolve().parents[1]
LOCK_PATH = ROOT / 'configs/ensemble_4arch_12way_lock.yaml'
DEFAULT_DATA = ROOT / 'data/processed/kitti_three_class_seed666'
DEFAULT_U8_ROOT = Path('/home/song/song_u1_uint8_labels')
DEFAULT_OUT = ROOT / 'outputs/three_class/upgrade_v2/ensemble_4arch_12way_holdout_once'
ENS_VAL_DIR = ROOT / 'outputs/three_class/upgrade_v2/ensemble_4arch_12way_cp70_cp60_perclass_route'
VAL_CAM = ROOT / 'outputs/three_class/camera_corroboration_perclass_route_y11cp_v8cyc/val.json'
CLASSES = ('Car', 'Pedestrian', 'Cyclist')

MODEL_PASSES = [
    ('vrcnn_orig', 'vrcnn', 'configs/painted_voxel_rcnn_3class_u1.yaml',
     'outputs/three_class/upgrade_v2/painted_voxel_rcnn_u1_seed666/ckpt/checkpoint_epoch_80.pth', False, 1.0, False),
    ('vrcnn_flip_x', 'vrcnn', 'configs/painted_voxel_rcnn_3class_u1.yaml',
     'outputs/three_class/upgrade_v2/painted_voxel_rcnn_u1_seed666/ckpt/checkpoint_epoch_80.pth', True, 1.0, False),
    ('vrcnn_s095', 'vrcnn', 'configs/painted_voxel_rcnn_3class_u1.yaml',
     'outputs/three_class/upgrade_v2/painted_voxel_rcnn_u1_seed666/ckpt/checkpoint_epoch_80.pth', False, 0.95, False),
    ('vrcnn_s105', 'vrcnn', 'configs/painted_voxel_rcnn_3class_u1.yaml',
     'outputs/three_class/upgrade_v2/painted_voxel_rcnn_u1_seed666/ckpt/checkpoint_epoch_80.pth', False, 1.05, False),
    ('pvrcnn_orig', 'vrcnn', 'configs/painted_pv_rcnn_3class_u1.yaml',
     'outputs/three_class/upgrade_v2/painted_pv_rcnn_u1_seed666/ckpt/checkpoint_epoch_80.pth', False, 1.0, False),
    ('pvrcnn_flip_x', 'vrcnn', 'configs/painted_pv_rcnn_3class_u1.yaml',
     'outputs/three_class/upgrade_v2/painted_pv_rcnn_u1_seed666/ckpt/checkpoint_epoch_80.pth', True, 1.0, False),
    ('pvrcnn_s095', 'vrcnn', 'configs/painted_pv_rcnn_3class_u1.yaml',
     'outputs/three_class/upgrade_v2/painted_pv_rcnn_u1_seed666/ckpt/checkpoint_epoch_80.pth', False, 0.95, False),
    ('pvrcnn_s105', 'vrcnn', 'configs/painted_pv_rcnn_3class_u1.yaml',
     'outputs/three_class/upgrade_v2/painted_pv_rcnn_u1_seed666/ckpt/checkpoint_epoch_80.pth', False, 1.05, False),
    ('pp_orig', 'pp', 'configs/planb_pointpillar_012.yaml',
     'outputs/three_class/upgrade_v2/u1_pointpainting_pp012_bs2_amp_seed666/ckpt/checkpoint_epoch_80.pth', False, 1.0, True),
    ('pp_flip_x', 'pp', 'configs/planb_pointpillar_012.yaml',
     'outputs/three_class/upgrade_v2/u1_pointpainting_pp012_bs2_amp_seed666/ckpt/checkpoint_epoch_80.pth', True, 1.0, True),
    ('cp70_orig', 'cp', 'configs/painted_centerpoint_3class_u1.yaml',
     'outputs/three_class/upgrade_v2/painted_centerpoint_u1_seed666/ckpt/best_val.pth', False, 1.0, True),
    ('cp60_orig', 'cp', 'configs/painted_centerpoint_3class_u1.yaml',
     'outputs/three_class/upgrade_v2/painted_centerpoint_u1_seed666/ckpt/checkpoint_epoch_60.pth', False, 1.0, True),
]


def _sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open('rb') as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b''):
            h.update(chunk)
    return h.hexdigest()


def load_and_verify_lock() -> dict:
    lock = yaml.safe_load(LOCK_PATH.read_text(encoding='utf-8'))
    bad = []
    for rel, want in lock['sha256'].items():
        p = ROOT / rel
        if not p.is_file():
            bad.append(f'MISSING {rel}')
        elif _sha256(p) != want:
            bad.append(f'CHANGED {rel}')
    if bad:
        raise SystemExit('Lock SHA-256 verification failed:\n  ' + '\n  '.join(bad))
    print(f'[lock] verified {len(lock["sha256"])} SHA-256 hashes from {LOCK_PATH.name}', flush=True)
    return lock


def _score_frozen(infos: list, base: list, alt: list, cam_frames: dict, lock: dict, refiner_dir: Path) -> dict:
    import numba
    for p in (ROOT, ROOT / 'tools', ROOT / 'external/OpenPCDet'):
        if str(p) not in sys.path:
            sys.path.insert(0, str(p))
    import evaluate_pedestrian_refinement as ref_mod
    import evaluate_three_class_holdout as eth_mod
    from analyze_three_class_pedestrians import training_dimensions
    from audit_perception_precision import camera_overlap
    from pcdet.datasets.kitti.kitti_object_eval_python import eval as kitti_eval

    t0 = time.monotonic()
    cam_list = [cam_frames[r['frame_id']] for r in base]

    def eval_cc(rows, weights):
        gt = [copy.deepcopy(inf['annos']) for inf in infos]
        det = rows
        if weights:
            det = []
            for r in rows:
                ev_sc = camera_overlap(r['bbox'], r['name'], cam_frames[r['frame_id']], score_weighted=True)
                sc = r['score'].astype(np.float64).copy()
                for i, cn in enumerate(r['name']):
                    if cn in weights:
                        sc[i] += float(weights[cn]) * float(ev_sc[i])
                r2 = dict(r)
                r2['score'] = sc
                det.append(r2)
        _, rd = kitti_eval.get_official_eval_result(gt, det, list(CLASSES))
        return {
            'Car_3d': round(float(rd.get('Car_3d/moderate_R40', 0.0)), 4),
            'Ped_3d': round(float(rd.get('Pedestrian_3d/moderate_R40', 0.0)), 4),
            'Cyc_3d': round(float(rd.get('Cyclist_3d/moderate_R40', 0.0)), 4),
        }

    pure_cc = eval_cc(base, None)
    pure_cc['mAP_3d'] = round((pure_cc['Car_3d'] + pure_cc['Ped_3d'] + pure_cc['Cyc_3d']) / 3.0, 4)

    fix_w = lock['fusion']['stage1_fixed_weights']
    tun_w = lock['fusion']['stage1_tuned_weights']
    fix_cc = eval_cc(base, fix_w)
    tun_cc = eval_cc(base, tun_w)

    ev = ref_mod.functions()
    ev['image_box_overlap'] = numba.njit(ev['image_box_overlap'])
    ev['compute_statistics_jit'] = numba.njit(ev['compute_statistics_jit'])

    rule = lock['fusion']['pedestrian_ranking']
    geom = lock['fusion']['pedestrian_geometry']
    th = float(lock['fusion']['pedestrian_score_threshold'])

    ref_model = ref_mod.restore(refiner_dir / 'refiner.pt')
    mean_bf, scale_bf, coef_bf = ref_mod.restore_box_fit(
        json.loads((refiner_dir / 'robust_box_fit.json').read_text(encoding='utf-8'))
    )[0]

    merged = [ref_mod.merge_frame(a, b) for a, b in zip(base, alt, strict=True)]
    dims = training_dimensions([inf['point_cloud']['lidar_idx'] for inf in infos])
    descs = ref_mod.dataset_features(merged)
    _, eval_frames = ref_mod.evaluated_frames(
        infos, base, merged, cam_list, descs, ref_model, dims, ev, (0.0,),
        size_prior_hwl=ref_mod.LENGTH_ONLY_PRIOR,
    )
    frames0 = eval_frames[0.0]

    frames_k = []
    for info, fr, desc, cam in zip(infos, frames0, descs, cam_list, strict=True):
        reranked = ref_mod.rerank(
            fr, rule['camera_weight'], rule['quality_weight'],
            rule['other_camera_weight'], rule['new_box_penalty'],
            rule['depth_quality_shift'],
        )
        raw, sel = fr[4], fr[5]
        sc = reranked[0][2][sel, -1].copy()
        active = sc >= 0.0
        idxs = sel[active]
        fitted = None
        if len(idxs):
            f176 = ref_mod.with_camera_features(desc, raw, cam)[active]
            std_f = ((f176[:, ref_mod.BOX_FIT_FEATURE_START:] - mean_bf) / scale_bf).clip(-6.0, 6.0)
            fitted = ref_mod.decode_repairs(
                raw['boxes_lidar'][idxs],
                np.column_stack((np.ones(len(f176)), std_f)) @ coef_bf,
                1.0,
            )
        gt = ref_mod.camera_boxes(info['annos'])
        gt_data = np.column_stack((gt['bbox'], gt['alpha']))
        adj = eth_mod.resize_pedestrians(raw, info, dims, (0.0, float(geom['W']), float(geom['L'])))
        if geom['box_fit'] != 'none' and float(geom['blend']) > 0.0 and fitted is not None:
            corr = adj['boxes_lidar'][idxs].copy()
            corr[:, :3] += float(geom['blend']) * (fitted[:, :3] - corr[:, :3])
            adj = ref_mod.projected_camera_row(adj, idxs, corr, info)
        det_sc = adj['score'].astype(np.float64).copy()
        det_sc[sel] = sc
        frames_k.append(ref_mod.make_match(adj, gt, gt_data, det_sc, ev))

    ped = ref_mod.summarize(frames_k, ev, th)
    ped_ap = round(float(ped['3d_ap_r40_percent']), 4)

    fixed_3 = {
        'Car_3d': round(fix_cc['Car_3d'], 2),
        'Ped_3d': round(ped_ap, 2),
        'Cyc_3d': round(fix_cc['Cyc_3d'], 2),
        'mAP_3d': round((fix_cc['Car_3d'] + ped_ap + fix_cc['Cyc_3d']) / 3.0, 2),
    }
    tuned_3 = {
        'Car_3d': round(tun_cc['Car_3d'], 2),
        'Ped_3d': round(ped_ap, 2),
        'Cyc_3d': round(tun_cc['Cyc_3d'], 2),
        'mAP_3d': round((tun_cc['Car_3d'] + ped_ap + tun_cc['Cyc_3d']) / 3.0, 2),
    }
    return {
        'frames': len(infos),
        'pure_3d': pure_cc,
        'fixed_cc': fixed_3,
        'tuned_cc': tuned_3,
        'pedestrian': {
            'tp': int(ped['tp']), 'fp': int(ped['fp']), 'fn': int(ped['fn']),
            'precision': round(float(ped['precision']), 4),
            'recall': round(float(ped['recall']), 4),
            'f1': round(float(ped['f1']), 4),
            '3d_ap_r40_percent': ped_ap,
            'score_threshold': th,
        },
        'elapsed_s': round(time.monotonic() - t0, 1),
    }


def run_self_test(args, lock: dict):
    val_infos = pickle.loads((args.data_root / 'kitti_infos_val.pkl').read_bytes())
    base = pickle.loads((ENS_VAL_DIR / 'val_joint_0.01.pkl').read_bytes())
    alt = pickle.loads((ENS_VAL_DIR / 'val_per_class_ped_0.20.pkl').read_bytes())
    cam_frames = json.loads(VAL_CAM.read_text(encoding='utf-8'))['frames']
    res = _score_frozen(val_infos, base, alt, cam_frames, lock, ENS_VAL_DIR)
    print('[self-test]', json.dumps(res, indent=2), flush=True)
    want_fix = lock['validation']['fixed_cc_ap_r40_percent']['mAP_3d']
    want_tun = lock['validation']['tuned_cc_ap_r40_percent']['mAP_3d']
    want_ped = lock['validation']['tuned_cc_ap_r40_percent']['Ped_3d']
    assert abs(res['fixed_cc']['mAP_3d'] - want_fix) <= 0.02, (res['fixed_cc'], want_fix)
    assert abs(res['tuned_cc']['mAP_3d'] - want_tun) <= 0.02, (res['tuned_cc'], want_tun)
    assert abs(res['tuned_cc']['Ped_3d'] - want_ped) <= 0.02, (res['tuned_cc'], want_ped)
    assert (res['pedestrian']['tp'], res['pedestrian']['fp'], res['pedestrian']['fn']) == (928, 216, 294)
    print('[self-test] PASS — exact Val reproduction verified!', flush=True)


def run_export_2d(args, lock: dict):
    from ultralytics import YOLO
    out_cam = args.out_dir / 'holdout_camera_perclass_route.json'
    if out_cam.is_file():
        print(f'[export-2d] already exists: {out_cam}', flush=True)
        return
    args.out_dir.mkdir(parents=True, exist_ok=True)
    ids = [x.strip() for x in (args.data_root / 'ImageSets/holdout.txt').read_text().splitlines() if x.strip()]
    img_root = args.data_root / 'training/image_2'

    def infer_yolo(weights_rel: str, imgsz: int, keep_classes: set[str]):
        m = YOLO(str(ROOT / weights_rel))
        names = m.names
        out = {}
        for i, fid in enumerate(ids, 1):
            res = m.predict(str(img_root / f'{fid}.png'), imgsz=imgsz, conf=0.01, iou=0.65, verbose=False)[0]
            rows = []
            if res.boxes is not None and len(res.boxes):
                xyxy = res.boxes.xyxy.cpu().numpy()
                confs = res.boxes.conf.cpu().numpy()
                clss = res.boxes.cls.cpu().numpy().astype(int)
                for box, cf, cl in zip(xyxy, confs, clss):
                    cname = names[int(cl)]
                    if cname in keep_classes:
                        rows.append({
                            'category': int(CLASSES.index(cname)),
                            'score': float(cf),
                            'bbox': [float(box[0]), float(box[1]), float(box[2]), float(box[3])],
                        })
            out[fid] = rows
            if i % 200 == 0 or i == len(ids):
                print(f'  [{Path(weights_rel).parent.parent.name}@{imgsz}] {i}/{len(ids)}', flush=True)
        return out

    y11 = infer_yolo('outputs/three_class/yolo/yolo11m_3class_1280_amp_seed666/weights/best.pt', 1280, {'Car', 'Pedestrian'})
    v8 = infer_yolo('outputs/three_class/yolo/yolov8s_3class_1024_amp_seed666/weights/best.pt', 1024, {'Cyclist'})
    merged = {fid: y11[fid] + v8[fid] for fid in ids}
    packet = {
        'split': 'holdout',
        'imgsz': 'ensemble',
        'routing': {'Car': 'yolo11m@1280', 'Pedestrian': 'yolo11m@1280', 'Cyclist': 'yolov8s@1024'},
        'frames': merged,
    }
    out_cam.write_text(json.dumps(packet) + '\n', encoding='utf-8')
    print(f'[export-2d] saved {out_cam} ({len(ids)} frames)', flush=True)


def run_export_3d(args, lock: dict):
    import torch
    from easydict import EasyDict
    for p in (ROOT, ROOT / 'tools', ROOT / 'external/OpenPCDet'):
        if str(p) not in sys.path:
            sys.path.insert(0, str(p))
    from evaluate_three_class_nms import BASELINE, select_boxes
    from evaluate_voxel_rcnn_val_fusion import apply_tta_to_dataset, extract_voxel_rcnn_preds
    from pcdet.models import build_network, load_data_to_gpu
    from pcdet.utils.common_utils import create_logger
    from train_painted_voxel_rcnn import load_voxel_rcnn_configs
    from train_pointpainting_u1 import build_u1_configs, create_u1_dataset

    preds_root = args.out_dir / 'passes'
    preds_root.mkdir(parents=True, exist_ok=True)
    logger = create_logger()

    for name, kind, cfg_rel, ckpt_rel, flip_x, scale, use_amp in MODEL_PASSES:
        pdir = preds_root / name
        bp = pdir / 'holdout_joint_0.01.pkl'
        ap = pdir / 'holdout_per_class_ped_0.20.pkl'
        if bp.is_file() and ap.is_file():
            print(f'[export-3d] skip existing {name}', flush=True)
            continue
        pdir.mkdir(parents=True, exist_ok=True)
        print(f'[export-3d] running {name} (flip_x={flip_x}, scale={scale}, amp={use_amp})...', flush=True)

        if kind == 'pp':
            ds_cfg, model_cfg = build_u1_configs(ROOT / cfg_rel, args.data_root)
        else:
            ds_cfg, model_cfg, _ = load_voxel_rcnn_configs(ROOT / cfg_rel, args.data_root)

        cfg = copy.deepcopy(ds_cfg)
        cfg['DATA_SPLIT']['test'] = 'holdout'
        cfg['INFO_PATH']['test'] = ['kitti_infos_holdout.pkl']
        ds = create_u1_dataset(cfg, args.data_root, args.u8_root, False, logger, 0.0)
        if flip_x or scale != 1.0:
            apply_tta_to_dataset(ds, flip_x=flip_x, scale=scale)

        model = build_network(model_cfg=EasyDict(model_cfg), num_class=len(CLASSES), dataset=ds)
        model.load_params_from_file(filename=str(ROOT / ckpt_rel), logger=logger, to_cpu=False)
        model.cuda().eval()

        post_cfg = model.model_cfg.POST_PROCESSING
        base_rows, alt_rows = [], []
        with torch.inference_mode():
            for i in range(len(ds)):
                batch = ds.collate_batch([ds[i]])
                load_data_to_gpu(batch)
                if use_amp:
                    with torch.amp.autocast('cuda', enabled=True):
                        for m in model.module_list:
                            batch = m(batch)
                else:
                    for m in model.module_list:
                        batch = m(batch)
                if 'batch_box_preds' in batch:
                    boxes, scores, labels = extract_voxel_rcnn_preds(batch, flip_x=flip_x, scale=scale)
                    sel = select_boxes(boxes, scores, labels, post_cfg, {BASELINE: None, 'per_class_ped_0.20': 0.20})
                    k0 = sel[BASELINE]
                    base_rows.append(ds.generate_prediction_dicts(batch, [{'pred_boxes': boxes[k0], 'pred_scores': scores[k0], 'pred_labels': labels[k0] + 1}], list(CLASSES))[0])
                    k1 = sel['per_class_ped_0.20']
                    alt_rows.append(ds.generate_prediction_dicts(batch, [{'pred_boxes': boxes[k1], 'pred_scores': scores[k1], 'pred_labels': labels[k1] + 1}], list(CLASSES))[0])
                else:
                    pred_dicts, _ = model.post_processing(batch)
                    boxes = pred_dicts[0]['pred_boxes'].detach().float().cpu().contiguous()
                    scores = pred_dicts[0]['pred_scores'].detach().float().cpu().contiguous()
                    labels = (pred_dicts[0]['pred_labels'].detach().long().cpu() - 1).contiguous()
                    row = ds.generate_prediction_dicts(batch, [{'pred_boxes': boxes, 'pred_scores': scores, 'pred_labels': labels + 1}], list(CLASSES))[0]
                    base_rows.append(row)
                    alt_rows.append(row)
                if (i + 1) % 250 == 0 or (i + 1) == len(ds):
                    print(f'  [{name}] {i + 1}/{len(ds)}', flush=True)

        bp.write_bytes(pickle.dumps(base_rows))
        ap.write_bytes(pickle.dumps(alt_rows))
        del model
        torch.cuda.empty_cache()


def run_eval_holdout(args, lock: dict):
    for p in (ROOT, ROOT / 'tools', ROOT / 'external/OpenPCDet'):
        if str(p) not in sys.path:
            sys.path.insert(0, str(p))
    from ensemble_3d_wbf import fuse_split_predictions

    infos = pickle.loads((args.data_root / 'kitti_infos_holdout.pkl').read_bytes())
    info_map = {inf['point_cloud']['lidar_idx']: inf for inf in infos}
    class_weights = lock['wbf_config']['class_weights']
    class_iou = lock['wbf_config']['class_iou_thresh']

    base_lists, alt_lists = [], []
    for name, *_ in MODEL_PASSES:
        pdir = args.out_dir / 'passes' / name
        base_lists.append(pickle.loads((pdir / 'holdout_joint_0.01.pkl').read_bytes()))
        alt_lists.append(pickle.loads((pdir / 'holdout_per_class_ped_0.20.pkl').read_bytes()))

    fused_base = fuse_split_predictions(base_lists, class_weights, class_iou, data_root=args.data_root, infos_by_id=info_map)
    fused_alt = fuse_split_predictions(alt_lists, class_weights, class_iou, data_root=args.data_root, infos_by_id=info_map)
    (args.out_dir / 'holdout_fused_base.pkl').write_bytes(pickle.dumps(fused_base))
    (args.out_dir / 'holdout_fused_alt.pkl').write_bytes(pickle.dumps(fused_alt))

    cam_frames = json.loads((args.out_dir / 'holdout_camera_perclass_route.json').read_text(encoding='utf-8'))['frames']
    res = _score_frozen(infos, fused_base, fused_alt, cam_frames, lock, ENS_VAL_DIR)
    res['schema'] = 'song_4arch_12way_holdout_once_v1'
    res['note'] = 'Previously opened 986-frame holdout (used 2026-12-08 for Plan B vs U1); untouched during 4-arch training/selection.'
    res['planb_holdout_reference'] = {'Car_3d': 83.11, 'Ped_3d': 60.90, 'Cyc_3d': 73.57, 'mAP_3d': 72.52}
    (args.out_dir / 'holdout_result.json').write_text(json.dumps(res, indent=2, ensure_ascii=False) + '\n', encoding='utf-8')
    print('[HOLDOUT DONE]', json.dumps(res, indent=2, ensure_ascii=False), flush=True)


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--stage', choices=('self-test', 'export-2d', 'export-3d', 'eval-holdout', 'all'), required=True)
    ap.add_argument('--data-root', type=Path, default=DEFAULT_DATA)
    ap.add_argument('--u8-root', type=Path, default=DEFAULT_U8_ROOT)
    ap.add_argument('--out-dir', type=Path, default=DEFAULT_OUT)
    args = ap.parse_args()

    lock = load_and_verify_lock()
    if args.stage in ('self-test', 'all'):
        run_self_test(args, lock)
    if args.stage in ('export-2d', 'all'):
        run_export_2d(args, lock)
    if args.stage in ('export-3d', 'all'):
        run_export_3d(args, lock)
    if args.stage in ('eval-holdout', 'all'):
        run_eval_holdout(args, lock)


if __name__ == '__main__':
    main()
