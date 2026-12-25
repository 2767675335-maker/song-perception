#!/usr/bin/env python3
"""Fast single-read Val (1,218 fr) + Train (880 fr) dual-NMS & TTA exporter for Painted Part-A2-Free.

Exports val_joint_0.01.pkl, val_per_class_ped_0.20.pkl, and train_proposals.pkl for:
  - val_fusion_ep80_orig      (orig)
  - val_fusion_ep80_flip_x    (flip_x=True)
  - val_fusion_ep80_scale095  (scale=0.95)
  - val_fusion_ep80_scale105  (scale=1.05)
  - val_fusion_ep70_orig      (orig, checkpoint_epoch_70.pth)

Strictly Val + Train ONLY (zero Holdout access). Verifies exact equivalence against
ModelScope val_preds_ep80.pkl / val_preds_ep70.pkl and apply_tta_to_dataset.
"""
from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
import copy
import json
import pickle
import sys
import time
from pathlib import Path

import numpy as np
import torch
from easydict import EasyDict

ROOT = Path(__file__).resolve().parents[1]
for _p in (ROOT, ROOT / 'tools', ROOT / 'external/OpenPCDet'):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

from evaluate_three_class_nms import BASELINE, PED as PED_ID, same_predictions, select_boxes
from evaluate_voxel_rcnn_val_fusion import apply_tta_to_dataset, extract_voxel_rcnn_preds
from pcdet.datasets.kitti.kitti_object_eval_python import eval as kitti_eval
from pcdet.models import build_network, load_data_to_gpu
from pcdet.utils.common_utils import create_logger
from train_painted_voxel_rcnn import CLASSES, load_voxel_rcnn_configs
from train_pointpainting_u1 import create_u1_dataset

DATA_ROOT = ROOT / 'data/processed/kitti_three_class_seed666'
U8_ROOT = Path('/home/song/song_u1_uint8_labels')
CONFIG_YAML = ROOT / 'configs/painted_parta2_free_3class_u1.yaml'
PARTA2_DIR = ROOT / 'outputs/three_class/upgrade_v2/painted_parta2_free_u1_seed666'
CKPT_EP80 = PARTA2_DIR / 'ckpt/best_val.pth'
CKPT_EP70 = PARTA2_DIR / 'ckpt/checkpoint_epoch_70.pth'
TRAIN_CAM = ROOT / 'outputs/three_class/camera_corroboration_perclass_route_y11cp_v8cyc/train.json'

TTA_SPECS = (
    ('val_fusion_ep80_orig', 'ep80', False, 1.0),
    ('val_fusion_ep80_flip_x', 'ep80', True, 1.0),
    ('val_fusion_ep80_scale095', 'ep80', False, 0.95),
    ('val_fusion_ep80_scale105', 'ep80', False, 1.05),
    ('val_fusion_ep70_orig', 'ep70', False, 1.0),
)


def make_eval_ds(ds_cfg: dict, split: str):
    assert split in ('val', 'train'), f'Forbidden split: {split}'
    cfg = copy.deepcopy(ds_cfg)
    cfg['DATA_SPLIT']['test'] = split
    cfg['INFO_PATH']['test'] = [f'kitti_infos_{split}.pkl']
    return create_u1_dataset(cfg, DATA_ROOT, U8_ROOT, False, create_logger(), 0.0)


def load_fov_frame(ds, idx: int) -> tuple[str, object, np.ndarray, np.ndarray]:
    info = ds.kitti_infos[idx]
    fid = info['point_cloud']['lidar_idx']
    img_shape = info['image']['image_shape']
    calib = ds.get_calib(fid)
    pts = ds.get_lidar(fid)
    if ds.dataset_cfg.FOV_POINTS_ONLY:
        pts_rect = calib.lidar_to_rect(pts[:, 0:3])
        fov_flag = ds.get_fov_flag(pts_rect, img_shape, calib)
        pts = pts[fov_flag]
    return fid, calib, img_shape, pts


def build_tta_batch(ds, fid: str, calib, img_shape: np.ndarray, fov_pts: np.ndarray, *, flip_x: bool, scale: float) -> dict:
    pts = fov_pts.copy()
    if scale != 1.0:
        pts[:, :3] *= float(scale)
    if flip_x:
        pts[:, 1] = -pts[:, 1]
    data_dict = ds.prepare_data(data_dict={'frame_id': fid, 'calib': calib, 'points': pts})
    data_dict['image_shape'] = img_shape
    return ds.collate_batch([data_dict])


def forward_dual_nms(model, ds, batch: dict, *, flip_x: bool, scale: float, ped_only_alt: bool = False):
    post_cfg = model.model_cfg.POST_PROCESSING
    load_data_to_gpu(batch)
    for m in model.module_list:
        batch = m(batch)
    boxes, scores, labels = extract_voxel_rcnn_preds(batch, flip_x=flip_x, scale=scale)
    sel = select_boxes(boxes, scores, labels, post_cfg, {BASELINE: None, 'per_class_ped_0.20': 0.20})
    base_row = None
    if not ped_only_alt:
        k0 = sel[BASELINE]
        base_row = ds.generate_prediction_dicts(
            batch,
            [{'pred_boxes': boxes[k0], 'pred_scores': scores[k0], 'pred_labels': labels[k0] + 1}],
            CLASSES,
        )[0]
    k1 = sel['per_class_ped_0.20']
    if ped_only_alt:
        k1 = k1[labels[k1] == PED_ID]
    alt_row = ds.generate_prediction_dicts(
        batch,
        [{'pred_boxes': boxes[k1], 'pred_scores': scores[k1], 'pred_labels': labels[k1] + 1}],
        CLASSES,
    )[0]
    return base_row, alt_row


def eval_pure_3d(infos: list[dict], rows: list[dict]) -> dict:
    gt = [copy.deepcopy(inf['annos']) for inf in infos]
    _, rd = kitti_eval.get_official_eval_result(gt, rows, CLASSES)
    out = {
        k: round(float(rd.get(src, 0.0)), 4)
        for k, src in (
            ('Car_3d', 'Car_3d/moderate_R40'),
            ('Car_bev', 'Car_bev/moderate_R40'),
            ('Ped_3d', 'Pedestrian_3d/moderate_R40'),
            ('Ped_bev', 'Pedestrian_bev/moderate_R40'),
            ('Cyc_3d', 'Cyclist_3d/moderate_R40'),
            ('Cyc_bev', 'Cyclist_bev/moderate_R40'),
        )
    }
    out['mAP_3d'] = round((out['Car_3d'] + out['Ped_3d'] + out['Cyc_3d']) / 3.0, 4)
    return out


def verify_tta_equivalence(model_ep80, ds_cfg: dict, val_ds) -> None:
    """Assert first 5 Val frames match apply_tta_to_dataset for flip_x and scale095."""
    for flip_x, scale in ((True, 1.0), (False, 0.95)):
        ref_ds = make_eval_ds(ds_cfg, 'val')
        apply_tta_to_dataset(ref_ds, flip_x=flip_x, scale=scale)
        with torch.inference_mode():
            for i in range(5):
                b_ref = ref_ds.collate_batch([ref_ds[i]])
                r_ref, _ = forward_dual_nms(model_ep80, ref_ds, b_ref, flip_x=flip_x, scale=scale)
                fid, calib, img_shape, fov_pts = load_fov_frame(val_ds, i)
                b_fast = build_tta_batch(val_ds, fid, calib, img_shape, fov_pts, flip_x=flip_x, scale=scale)
                r_fast, _ = forward_dual_nms(model_ep80, val_ds, b_fast, flip_x=flip_x, scale=scale)
                if not same_predictions(r_fast, r_ref):
                    raise RuntimeError(f'TTA equivalence check failed at frame {i} (flip_x={flip_x}, scale={scale})')
    print('[TTA self-check] PASS 5/5 frames exact match for flip_x and scale=0.95', flush=True)


def main():
    t0 = time.monotonic()
    ds_cfg, model_cfg, _ = load_voxel_rcnn_configs(CONFIG_YAML, DATA_ROOT)
    val_ds = make_eval_ds(ds_cfg, 'val')
    val_ids = (DATA_ROOT / 'ImageSets/val.txt').read_text(encoding='utf-8').split()
    info_ids = [inf['point_cloud']['lidar_idx'] for inf in val_ds.kitti_infos]
    assert info_ids == val_ids and len(val_ids) == 1218

    # Check if all 5 export dirs already exist
    all_done = all(
        (PARTA2_DIR / dname / 'val_joint_0.01.pkl').is_file()
        and (PARTA2_DIR / dname / 'val_per_class_ped_0.20.pkl').is_file()
        and (PARTA2_DIR / dname / 'train_proposals.pkl').is_file()
        for dname, *_ in TTA_SPECS
    )
    if all_done:
        print('[export_parta2_val_tta] All 5 pass directories already exported!', flush=True)
        return

    model_ep80 = build_network(model_cfg=EasyDict(model_cfg), num_class=len(CLASSES), dataset=val_ds).cuda()
    ck80 = torch.load(str(CKPT_EP80), map_location='cuda', weights_only=False)
    model_ep80.load_state_dict(ck80['model_state'], strict=True)
    model_ep80.eval()

    model_ep70 = build_network(model_cfg=EasyDict(model_cfg), num_class=len(CLASSES), dataset=val_ds).cuda()
    ck70 = torch.load(str(CKPT_EP70), map_location='cuda', weights_only=False)
    model_ep70.load_state_dict(ck70['model_state'], strict=True)
    model_ep70.eval()
    models = {'ep80': model_ep80, 'ep70': model_ep70}
    print(f"[models] loaded ep80 (epoch={ck80['epoch']}) & ep70 (epoch={ck70['epoch']})", flush=True)

    verify_tta_equivalence(model_ep80, ds_cfg, val_ds)

    # 1. Export Val (1,218 frames) across all 5 specs in one prefetched pass
    val_base_out = {dname: [] for dname, *_ in TTA_SPECS}
    val_alt_out = {dname: [] for dname, *_ in TTA_SPECS}
    t_val = time.monotonic()
    with torch.inference_mode(), ThreadPoolExecutor(max_workers=8) as ex:
        for step, (fid, calib, img_shape, fov_pts) in enumerate(
            ex.map(lambda idx: load_fov_frame(val_ds, idx), range(len(val_ds))), 1
        ):
            # Cache prepared batches by (flip_x, scale) so ep80_orig & ep70_orig share voxelization
            batch_cache: dict[tuple[bool, float], dict] = {}
            for dname, mkey, flip_x, scale in TTA_SPECS:
                bkey = (flip_x, scale)
                if bkey not in batch_cache:
                    batch_cache[bkey] = build_tta_batch(val_ds, fid, calib, img_shape, fov_pts, flip_x=flip_x, scale=scale)
                # Clone dict shallowly because modules mutate batch dict keys
                b_in = {k: (v.clone() if isinstance(v, torch.Tensor) else copy.copy(v)) for k, v in batch_cache[bkey].items()}
                r_base, r_alt = forward_dual_nms(models[mkey], val_ds, b_in, flip_x=flip_x, scale=scale, ped_only_alt=False)
                val_base_out[dname].append(r_base)
                val_alt_out[dname].append(r_alt)
            if step % 200 == 0 or step == len(val_ds):
                el = time.monotonic() - t_val
                print(f'[PartA2 Val 5-pass] {step}/{len(val_ds)} ({el:.1f}s, {step/max(el,1e-6):.2f} fr/s)', flush=True)

    # Verify against ModelScope val_preds_ep80.pkl & val_preds_ep70.pkl
    ms80 = pickle.loads((PARTA2_DIR / 'val_preds_ep80.pkl').read_bytes())
    ms70 = pickle.loads((PARTA2_DIR / 'val_preds_ep70.pkl').read_bytes())
    match80 = sum(same_predictions(a, b) for a, b in zip(val_base_out['val_fusion_ep80_orig'], ms80, strict=True))
    match70 = sum(same_predictions(a, b) for a, b in zip(val_base_out['val_fusion_ep70_orig'], ms70, strict=True))
    print(f'[ModelScope parity] ep80={match80}/1218 exact frames, ep70={match70}/1218 exact frames', flush=True)

    # 2. Export Train (880 frames, ped_only_alt=True) across all 5 specs in one prefetched pass
    tr_ids = list(json.loads(TRAIN_CAM.read_text(encoding='utf-8'))['frames'].keys())
    assert len(tr_ids) == 880
    tr_ds = make_eval_ds(ds_cfg, 'train')
    tr_id2i = {inf['point_cloud']['lidar_idx']: i for i, inf in enumerate(tr_ds.kitti_infos)}
    tr_idxs = [tr_id2i[fid] for fid in tr_ids]
    tr_out = {dname: [] for dname, *_ in TTA_SPECS}
    t_tr = time.monotonic()
    with torch.inference_mode(), ThreadPoolExecutor(max_workers=8) as ex:
        for step, (fid, calib, img_shape, fov_pts) in enumerate(
            ex.map(lambda idx: load_fov_frame(tr_ds, idx), tr_idxs), 1
        ):
            batch_cache = {}
            for dname, mkey, flip_x, scale in TTA_SPECS:
                bkey = (flip_x, scale)
                if bkey not in batch_cache:
                    batch_cache[bkey] = build_tta_batch(tr_ds, fid, calib, img_shape, fov_pts, flip_x=flip_x, scale=scale)
                b_in = {k: (v.clone() if isinstance(v, torch.Tensor) else copy.copy(v)) for k, v in batch_cache[bkey].items()}
                _, r_tr = forward_dual_nms(models[mkey], tr_ds, b_in, flip_x=flip_x, scale=scale, ped_only_alt=True)
                tr_out[dname].append(r_tr)
            if step % 200 == 0 or step == len(tr_idxs):
                el = time.monotonic() - t_tr
                print(f'[PartA2 Train 5-pass] {step}/{len(tr_idxs)} ({el:.1f}s, {step/max(el,1e-6):.2f} fr/s)', flush=True)

    # Save pickles + pure-3D Val AP summary
    pure_summary = {
        'scope': 'Val-ONLY (1,218 frames) + Train (880 frames). Zero Holdout access.',
        'modelscope_frame_parity': {'ep80_exact_of_1218': match80, 'ep70_exact_of_1218': match70},
        'passes': {},
    }
    for dname, mkey, flip_x, scale in TTA_SPECS:
        odir = PARTA2_DIR / dname
        odir.mkdir(parents=True, exist_ok=True)
        (odir / 'val_joint_0.01.pkl').write_bytes(pickle.dumps(val_base_out[dname], protocol=pickle.HIGHEST_PROTOCOL))
        (odir / 'val_per_class_ped_0.20.pkl').write_bytes(pickle.dumps(val_alt_out[dname], protocol=pickle.HIGHEST_PROTOCOL))
        (odir / 'train_proposals.pkl').write_bytes(pickle.dumps(tr_out[dname], protocol=pickle.HIGHEST_PROTOCOL))
        ap_base = eval_pure_3d(val_ds.kitti_infos, val_base_out[dname])
        ap_alt = eval_pure_3d(val_ds.kitti_infos, val_alt_out[dname])
        n_ped_base = sum(int((r['name'] == 'Pedestrian').sum()) for r in val_base_out[dname])
        n_ped_alt = sum(int((r['name'] == 'Pedestrian').sum()) for r in val_alt_out[dname])
        pure_summary['passes'][dname] = {
            'ckpt': mkey,
            'flip_x': flip_x,
            'scale': scale,
            'pure_3d_joint': ap_base,
            'pure_3d_per_class_ped020': ap_alt,
            'ped_box_count_joint': n_ped_base,
            'ped_box_count_per_class_ped020': n_ped_alt,
        }
        print(
            f"[{dname:26s}] joint: Car={ap_base['Car_3d']:.2f} Ped={ap_base['Ped_3d']:.2f} Cyc={ap_base['Cyc_3d']:.2f} mAP={ap_base['mAP_3d']:.2f} | "
            f"ped020: Ped={ap_alt['Ped_3d']:.2f} (boxes {n_ped_base}->{n_ped_alt})",
            flush=True,
        )

    pure_summary['elapsed_s'] = round(time.monotonic() - t0, 1)
    (PARTA2_DIR / 'val_tta_export_summary.json').write_text(json.dumps(pure_summary, indent=2) + '\n', encoding='utf-8')
    print(f"[DONE] Saved 5 TTA pass dirs & summary -> {PARTA2_DIR / 'val_tta_export_summary.json'} ({pure_summary['elapsed_s']}s)", flush=True)


if __name__ == '__main__':
    main()
