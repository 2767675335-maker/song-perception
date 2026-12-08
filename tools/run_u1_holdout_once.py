#!/usr/bin/env python3
"""Single-shot Holdout evaluation of the frozen U1 + YOLOv8s configuration.

The frozen parameters live in ``configs/u1_final_lock.yaml``. Nothing is searched
here: the pedestrian ranking rule, geometry prior and score threshold are applied
exactly as locked on Val, and only the locked Car/Cyclist camera weights are used.

``--self-test`` runs the identical code path on the 1,218-frame Val split and must
reproduce the frozen Val numbers before the Holdout may be evaluated.

Usage:
    python -B tools/run_u1_holdout_once.py --split val --out-dir /tmp/u1_selftest --self-test
    python -B tools/run_u1_holdout_once.py --split holdout --out-dir outputs/three_class/upgrade_v2/u1_holdout_once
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

ROOT = Path(__file__).resolve().parents[1]
LOCK_PATH = ROOT / 'configs/u1_final_lock.yaml'
DEFAULT_DATA = ROOT / 'data/processed/kitti_three_class_seed666'
DEFAULT_U8_ROOT = ROOT / 'outputs/three_class/upgrade_v2/u1_uint8_labels_84216'


def sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def load_lock(verify: bool = True) -> dict:
    import yaml
    lock = yaml.safe_load(LOCK_PATH.read_text(encoding='utf-8'))
    if not verify:
        return lock
    bad = []
    for rel, want in lock['hashes'].items():
        path = ROOT / rel
        if not path.is_file():
            bad.append(f'MISSING {rel}')
        elif sha256(path) != want:
            bad.append(f'CHANGED {rel}')
    if bad:
        raise SystemExit('Frozen inputs no longer match configs/u1_final_lock.yaml:\n  '
                         + '\n  '.join(bad))
    return lock


def camera_split_map(split: str, base_rows: list, cam_packet: dict) -> list:
    frames = cam_packet['frames']
    missing = [r['frame_id'] for r in base_rows if r['frame_id'] not in frames]
    if missing:
        raise ValueError(f'{len(missing)} {split} frames have no camera predictions, e.g. {missing[:3]}')
    return [frames[r['frame_id']] for r in base_rows]


def run_export(args, lock: dict) -> None:
    import torch
    from easydict import EasyDict
    for p in (ROOT, ROOT / 'tools', ROOT / 'external/OpenPCDet'):
        if str(p) not in sys.path:
            sys.path.insert(0, str(p))
    from evaluate_three_class_nms import BASELINE, select_boxes
    from pcdet.models import build_network, load_data_to_gpu
    from pcdet.utils.common_utils import create_logger
    from train_pointpainting_u1 import CLASSES, build_u1_configs, create_u1_dataset

    split = args.split
    ds_cfg, model_cfg = build_u1_configs(ROOT / 'configs/planb_pointpillar_012.yaml', args.data_root)
    cfg = copy.deepcopy(ds_cfg)
    cfg['DATA_SPLIT']['test'] = split
    cfg['INFO_PATH']['test'] = [f'kitti_infos_{split}.pkl']
    ds = create_u1_dataset(cfg, args.data_root, args.u8_root, False, create_logger(), 0.0)

    ckpt = ROOT / lock['model']['checkpoint']
    model = build_network(model_cfg=EasyDict(model_cfg), num_class=len(CLASSES), dataset=ds).cuda()
    model.load_state_dict(torch.load(str(ckpt), map_location='cuda', weights_only=False)['model_state'], strict=True)
    model.eval()

    post_cfg = model.model_cfg.POST_PROCESSING
    base_rows, alt_rows = [], []
    t0 = time.monotonic()
    with torch.inference_mode():
        for step, i in enumerate(range(len(ds)), 1):
            batch = ds.collate_batch([ds[i]])
            load_data_to_gpu(batch)
            with torch.amp.autocast('cuda', enabled=True):
                for m in model.module_list:
                    batch = m(batch)
            boxes = batch['batch_box_preds'][0].detach().float().cpu().contiguous()
            scores, labels = batch['batch_cls_preds'][0].detach().float().cpu().sigmoid().max(dim=1)
            sel = select_boxes(boxes, scores, labels, post_cfg, {BASELINE: None, 'per_class_ped_0.20': 0.20})
            k0 = sel[BASELINE]
            base_rows.append(ds.generate_prediction_dicts(batch, [{
                'pred_boxes': boxes[k0], 'pred_scores': scores[k0], 'pred_labels': labels[k0] + 1}], CLASSES)[0])
            k1 = sel['per_class_ped_0.20']
            alt_rows.append(ds.generate_prediction_dicts(batch, [{
                'pred_boxes': boxes[k1], 'pred_scores': scores[k1], 'pred_labels': labels[k1] + 1}], CLASSES)[0])
            if step % 200 == 0 or step == len(ds):
                print(f'[{split}] {step}/{len(ds)}', flush=True)

    args.out_dir.mkdir(parents=True, exist_ok=True)
    (args.out_dir / f'{split}_joint_0.01.pkl').write_bytes(pickle.dumps(base_rows, protocol=pickle.HIGHEST_PROTOCOL))
    (args.out_dir / f'{split}_per_class_ped_0.20.pkl').write_bytes(pickle.dumps(alt_rows, protocol=pickle.HIGHEST_PROTOCOL))
    print(f'[export] {len(base_rows)} frames in {time.monotonic() - t0:.1f}s', flush=True)


def run_eval(args, lock: dict) -> dict:
    import cv2
    import numba
    import torch
    for p in (ROOT, ROOT / 'tools', ROOT / 'external/OpenPCDet'):
        if str(p) not in sys.path:
            sys.path.insert(0, str(p))
    import evaluate_pedestrian_refinement as ref_mod
    import evaluate_three_class_holdout as eth_mod
    from analyze_three_class_pedestrians import training_dimensions
    from audit_perception_precision import camera_overlap
    from pcdet.datasets.kitti.kitti_object_eval_python import eval as kitti_eval
    from train_pointpainting_u1 import CLASSES

    torch.set_num_threads(4)
    cv2.setNumThreads(1)
    split = args.split
    t0 = time.monotonic()

    infos = pickle.loads((args.data_root / f'kitti_infos_{split}.pkl').read_bytes())
    base = pickle.loads((args.out_dir / f'{split}_joint_0.01.pkl').read_bytes())
    alt = pickle.loads((args.out_dir / f'{split}_per_class_ped_0.20.pkl').read_bytes())
    cam_packet = json.loads(args.cam.read_text(encoding='utf-8'))
    cam_list = camera_split_map(split, base, cam_packet)
    cam_dict = cam_packet['frames']

    def eval_kitti(rows, weights):
        det = []
        for r in rows:
            ev = camera_overlap(r['bbox'], r['name'], cam_dict[r['frame_id']], score_weighted=True)
            sc = r['score'].astype(np.float64).copy()
            for i, cn in enumerate(r['name']):
                if cn in weights:
                    sc[i] += float(weights[cn]) * float(ev[i])
            r2 = dict(r)
            r2['score'] = sc
            det.append(r2)
        gt = [copy.deepcopy(inf['annos']) for inf in infos]
        _, rd = kitti_eval.get_official_eval_result(gt, det, CLASSES)
        out = {k: round(float(rd.get(src, 0.0)), 4) for k, src in (
            ('Car_3d', 'Car_3d/moderate_R40'), ('Car_bev', 'Car_bev/moderate_R40'),
            ('Cyc_3d', 'Cyclist_3d/moderate_R40'), ('Cyc_bev', 'Cyclist_bev/moderate_R40'),
        )}
        return out

    weights = {'Car': float(lock['fusion']['car_camera_weight']),
               'Cyclist': float(lock['fusion']['cyclist_camera_weight'])}
    car_cyc = eval_kitti(base, weights)

    ev = ref_mod.functions()
    ev['image_box_overlap'] = numba.njit(ev['image_box_overlap'])
    ev['compute_statistics_jit'] = numba.njit(ev['compute_statistics_jit'])
    stats_fn = ev['compute_statistics_jit']

    rule = lock['fusion']['pedestrian_ranking']
    geom = lock['fusion']['pedestrian_geometry']
    th = float(lock['fusion']['pedestrian_score_threshold'])

    refiner_dir = args.refiner_dir
    ref_model = ref_mod.restore(refiner_dir / 'refiner.pt')
    mean_bf, scale_bf, coef_bf = ref_mod.restore_box_fit(
        json.loads((refiner_dir / 'robust_box_fit.json').read_text(encoding='utf-8')))[0]

    merged = [ref_mod.merge_frame(a, b) for a, b in zip(base, alt, strict=True)]
    dims = training_dimensions([inf['point_cloud']['lidar_idx'] for inf in infos])
    descs = ref_mod.dataset_features(merged)
    _, eval_frames = ref_mod.evaluated_frames(
        infos, base, merged, cam_list, descs, ref_model, dims, ev, (0.0,),
        size_prior_hwl=ref_mod.LENGTH_ONLY_PRIOR)
    frames0 = eval_frames[0.0]

    pre = []
    for info, fr, desc, cam in zip(infos, frames0, descs, cam_list, strict=True):
        reranked = ref_mod.rerank(fr, rule['camera_weight'], rule['quality_weight'],
                                  rule['other_camera_weight'], rule['new_box_penalty'],
                                  rule['depth_quality_shift'])
        raw, sel = fr[4], fr[5]
        sc = reranked[0][2][sel, -1].copy()
        active = sc >= 0.0
        idxs = sel[active]
        fitted = None
        if len(idxs):
            f176 = ref_mod.with_camera_features(desc, raw, cam)[active]
            std_f = ((f176[:, ref_mod.BOX_FIT_FEATURE_START:] - mean_bf) / scale_bf).clip(-6.0, 6.0)
            fitted = ref_mod.decode_repairs(raw['boxes_lidar'][idxs],
                                            np.column_stack((np.ones(len(f176)), std_f)) @ coef_bf,
                                            1.0)
        gt = ref_mod.camera_boxes(info['annos'])
        pre.append((info, raw, sel, sc, idxs, fitted, gt, np.column_stack((gt['bbox'], gt['alpha']))))

    frames_k = []
    for info, raw, sel, sc, idxs, fitted, gt, gt_data in pre:
        adj = eth_mod.resize_pedestrians(raw, info, dims, (0.0, float(geom['W']), float(geom['L'])))
        if geom['box_fit'] != 'none' and float(geom['blend']) > 0.0 and fitted is not None:
            corr = adj['boxes_lidar'][idxs].copy()
            corr[:, :3] += float(geom['blend']) * (fitted[:, :3] - corr[:, :3])
            adj = ref_mod.projected_camera_row(adj, idxs, corr, info)
        det_sc = adj['score'].astype(np.float64).copy()
        det_sc[sel] = sc
        frames_k.append(ref_mod.make_match(adj, gt, gt_data, det_sc, ev))

    filt = [(m[0][m[2][:, -1] >= th], m[1], m[2][m[2][:, -1] >= th], m[3],
             m[4][m[2][:, -1] >= th], *m[5:]) for m, _ in frames_k]
    tot = np.sum([stats_fn(*e, float(th), True)[:3] for e in filt], axis=0)
    ped = ref_mod.summarize(frames_k, ev, float(th))
    tp, fp, fn = int(tot[0]), int(tot[1]), int(tot[2])
    if (tp, fp, fn) != (ped['tp'], ped['fp'], ped['fn']):
        raise ValueError(f'Threshold bookkeeping disagrees: {tp}/{fp}/{fn} vs summary '
                         f"{ped['tp']}/{ped['fp']}/{ped['fn']}")

    result = {
        'schema': 'song_u1_holdout_once_v1',
        'split': split,
        'frames': len(infos),
        'scope': 'Frozen configuration from configs/u1_final_lock.yaml. No search performed.',
        'car_cyclist': car_cyc,
        'pedestrian': {
            'tp': ped['tp'], 'fp': ped['fp'], 'fn': ped['fn'],
            'precision': round(float(ped['precision']), 6),
            'recall': round(float(ped['recall']), 6),
            'f0_5': round(float(ped['f0_5']), 6),
            'f1': round(float(ped['f1']), 6),
            '3d_ap_r40_percent': round(float(ped['3d_ap_r40_percent']), 4),
            'score_threshold': th,
        },
        'metrics': {
            'Car_3d': car_cyc['Car_3d'],
            'Ped_3d': round(float(ped['3d_ap_r40_percent']), 4),
            'Cyc_3d': car_cyc['Cyc_3d'],
        },
        'elapsed_s': round(time.monotonic() - t0, 1),
    }
    result['metrics']['mAP_3d'] = round(sum(result['metrics'][k] for k in ('Car_3d', 'Ped_3d', 'Cyc_3d')) / 3.0, 4)
    result['car_cyclist_weights'] = weights
    result['pedestrian_ranking'] = rule
    result['pedestrian_geometry'] = geom
    return result


def verdict(lock: dict, result: dict) -> dict:
    base = lock['holdout_baseline']
    m = result['metrics']
    margin_map = 0.5
    per_class_drop = 1.0
    floors = {k: round(base[k] - per_class_drop, 4) for k in ('Car_3d', 'Ped_3d', 'Cyc_3d')}
    upgraded = (m['mAP_3d'] >= round(base['mAP_3d'] + margin_map, 4)
                and all(m[k] >= floors[k] for k in floors))
    if upgraded:
        decision = 'upgrade'
    elif m['mAP_3d'] >= round(base['mAP_3d'] - margin_map, 4):
        decision = 'no_material_difference'
    else:
        decision = 'keep_baseline'
    return {
        'baseline': {k: base[k] for k in ('Car_3d', 'Ped_3d', 'Cyc_3d', 'mAP_3d')},
        'candidate': {k: m[k] for k in ('Car_3d', 'Ped_3d', 'Cyc_3d', 'mAP_3d')},
        'delta': {k: round(m[k] - base[k], 4) for k in ('Car_3d', 'Ped_3d', 'Cyc_3d', 'mAP_3d')},
        'margin_pp': margin_map,
        'per_class_floor': floors,
        'decision': decision,
    }


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--stage', choices=('export', 'eval', 'all'), default='all')
    ap.add_argument('--split', choices=('val', 'holdout'), required=True)
    ap.add_argument('--out-dir', type=Path, required=True)
    ap.add_argument('--data-root', type=Path, default=DEFAULT_DATA)
    ap.add_argument('--u8-root', type=Path, default=DEFAULT_U8_ROOT)
    ap.add_argument('--cam', type=Path, help='YOLOv8s camera cache for this split')
    ap.add_argument('--refiner-dir', type=Path,
                    default=ROOT / 'outputs/three_class/upgrade_v2/u1_val_fusion_yolov8s_linux_1024_newcache')
    ap.add_argument('--self-test', action='store_true',
                    help='Val split only: assert the frozen Val numbers are reproduced')
    args = ap.parse_args()
    args.out_dir = args.out_dir if args.out_dir.is_absolute() else ROOT / args.out_dir

    if args.self_test and args.split != 'val':
        raise SystemExit('--self-test is only meaningful on the Val split')
    if args.cam is None:
        args.cam = (ROOT / 'outputs/three_class/final_selection/yolov8s/val.json' if args.split == 'val'
                    else ROOT / 'outputs/three_class/final_selection/yolov8s/holdout.json')
    args.cam = args.cam if args.cam.is_absolute() else ROOT / args.cam

    lock = load_lock()
    print(f'[lock] {LOCK_PATH.relative_to(ROOT)} verified, {len(lock["hashes"])} inputs unchanged', flush=True)
    print(f'[config] split={args.split} threshold={lock["fusion"]["pedestrian_score_threshold"]} '
          f'geometry={lock["fusion"]["pedestrian_geometry"]} '
          f'weights={{Car: {lock["fusion"]["car_camera_weight"]}, Cyclist: {lock["fusion"]["cyclist_camera_weight"]}}}',
          flush=True)

    if args.stage in ('export', 'all'):
        run_export(args, lock)
    if args.stage in ('eval', 'all'):
        result = run_eval(args, lock)
        result['lock_sha256'] = sha256(LOCK_PATH)
        result['cam_cache'] = str(args.cam.relative_to(ROOT))
        result['cam_cache_sha256'] = sha256(args.cam)
        result['verdict'] = (verdict(lock, result) if args.split == 'holdout'
                             else {'decision': 'not_applicable',
                                   'note': 'Verdict is defined only for the Holdout split; this run is the Val self-test.'})
        args.out_dir.mkdir(parents=True, exist_ok=True)
        (args.out_dir / f'{args.split}_result.json').write_text(
            json.dumps(result, ensure_ascii=False, indent=2) + '\n', encoding='utf-8')
        print(json.dumps(result['metrics'], ensure_ascii=False), flush=True)
        print(json.dumps(result['verdict'], ensure_ascii=False, indent=2), flush=True)

        if args.self_test:
            ref = lock['val_reference']
            bad = {k: result['metrics'][k] for k in ref if abs(result['metrics'][k] - ref[k]) > 0.02}
            if bad:
                raise SystemExit(f'SELF-TEST FAILED: {bad} vs locked {ref}')
            print('[self-test] PASS — frozen Val numbers reproduced', flush=True)


if __name__ == '__main__':
    main()
