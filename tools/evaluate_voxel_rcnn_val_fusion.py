#!/usr/bin/env python3
"""Val-ONLY full late-fusion pipeline for Painted Voxel R-CNN (U1, ep80).

Exports dual-NMS 2-stage FP32 proposals on standard local U1 uint8 cache,
reuses the 176-d MLP refiner + IRLS robust_box_fit on 880 train frames, and
evaluates ranking + 27-combo (box_fit x L x W) grid on Val (1,218 frames,
strictly Val FP <= 244). Zero Holdout access.
"""
from __future__ import annotations

import argparse
import copy
import json
import pickle
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
TOOLS_DIR = ROOT / 'tools'
if str(TOOLS_DIR) not in sys.path:
    sys.path.insert(0, str(TOOLS_DIR))

DEFAULT_DATA = ROOT / 'data/processed/kitti_three_class_seed666'
DEFAULT_U8_ROOT = Path('/home/song/song_u1_uint8_labels')
DEFAULT_CONFIG = ROOT / 'configs/painted_voxel_rcnn_3class_u1.yaml'
DEFAULT_CKPT = (
    ROOT / 'outputs/three_class/upgrade_v2/painted_voxel_rcnn_u1_seed666/ckpt/checkpoint_epoch_80.pth'
)
DEFAULT_OUT = (
    ROOT / 'outputs/three_class/upgrade_v2/painted_voxel_rcnn_u1_seed666/val_fusion_yolov8s_1024'
)
DEFAULT_VAL_CAM = ROOT / 'outputs/three_class/camera_corroboration_yolov8s_1024/val.json'
DEFAULT_TR_CAM = ROOT / 'outputs/three_class/planb_fusion_yolov8s_1024/train_camera.json'
DEFAULT_YOLO_W = ROOT / 'outputs/three_class/yolo/yolov8s_3class_1024_amp_seed666/weights/best.pt'
DEFAULT_PLANB_VAL = ROOT / 'outputs/three_class/planb_pillar012_3d/val_joint_0.01.pkl'


def extract_voxel_rcnn_preds(batch: dict, *, flip_x: bool = False, scale: float = 1.0):
    """Extract FP32 boxes, sigmoid scores, and 0-based class labels from VoxelRCNN batch."""
    boxes = batch['batch_box_preds'][0].detach().float().cpu().contiguous()
    if (flip_x or scale != 1.0) and len(boxes):
        boxes = boxes.clone()
        if scale != 1.0:
            boxes[:, :6] = boxes[:, :6] / float(scale)
        if flip_x:
            boxes[:, 1] = -boxes[:, 1]
            boxes[:, 6] = -boxes[:, 6]
    raw_cls = batch['batch_cls_preds'][0].detach().float().cpu()
    if not batch.get('cls_preds_normalized', False):
        raw_cls = raw_cls.sigmoid()
    if raw_cls.ndim == 1:
        raw_cls = raw_cls.unsqueeze(-1)
    scores, label_preds = raw_cls.max(dim=-1)
    if batch.get('has_class_labels', False):
        label_key = 'roi_labels' if 'roi_labels' in batch else 'batch_pred_labels'
        labels = batch[label_key][0].detach().cpu().long() - 1
    else:
        labels = label_preds.long()
    return boxes, scores, labels


def apply_tta_to_dataset(ds, *, flip_x: bool = False, scale: float = 1.0) -> None:
    """Apply scale and Y-flip TTA after FOV filtering and before voxelization."""
    orig_prepare = ds.prepare_data

    def _tta_prepare(data_dict):
        if data_dict.get('points') is not None and (flip_x or scale != 1.0):
            pts = data_dict['points'].copy()
            if scale != 1.0:
                pts[:, :3] *= float(scale)
            if flip_x:
                pts[:, 1] = -pts[:, 1]
            data_dict['points'] = pts
        return orig_prepare(data_dict)

    ds.prepare_data = _tta_prepare


def apply_flip_x_to_dataset(ds) -> None:
    """Flip points along Y (X-axis symmetry) after FOV filtering and before voxelization."""
    apply_tta_to_dataset(ds, flip_x=True, scale=1.0)


def run_stage_export(args: argparse.Namespace, *, pure_val_only: bool = False):
    import torch
    from easydict import EasyDict

    for p in (ROOT, TOOLS_DIR, ROOT / 'external/OpenPCDet'):
        if str(p) not in sys.path:
            sys.path.insert(0, str(p))

    from audit_perception_precision import camera_overlap
    from evaluate_three_class_nms import BASELINE, PED as PED_ID, select_boxes
    from pcdet.datasets.kitti.kitti_object_eval_python import eval as kitti_eval
    from pcdet.models import build_network, load_data_to_gpu
    from pcdet.utils.common_utils import create_logger
    from train_painted_voxel_rcnn import CLASSES, load_voxel_rcnn_configs
    from train_pointpainting_u1 import create_u1_dataset

    def make_ds(ds_cfg: dict, split: str):
        cfg = copy.deepcopy(ds_cfg)
        cfg['DATA_SPLIT']['test'] = split
        cfg['INFO_PATH']['test'] = [f'kitti_infos_{split}.pkl']
        ds = create_u1_dataset(cfg, args.data_root, args.u8_root, False, create_logger(), 0.0)
        if args.flip_x or args.scale != 1.0:
            apply_tta_to_dataset(ds, flip_x=args.flip_x, scale=args.scale)
        return ds

    def infer_dual(model, ds, subset_ids=None, ped_only_alt: bool = False):
        post_cfg = model.model_cfg.POST_PROCESSING
        id2i = {inf['point_cloud']['lidar_idx']: i for i, inf in enumerate(ds.kitti_infos)}
        idxs = [id2i[fid] for fid in subset_ids] if subset_ids is not None else list(range(len(ds)))
        base_rows, alt_rows = [], []
        with torch.inference_mode():
            for step, i in enumerate(idxs, 1):
                batch = ds.collate_batch([ds[i]])
                load_data_to_gpu(batch)
                # VoxelRCNN was trained in FP32 (pointnet2_stack_cuda safety); keep inference in FP32.
                for m in model.module_list:
                    batch = m(batch)
                if 'batch_box_preds' in batch:
                    boxes, scores, labels = extract_voxel_rcnn_preds(batch, flip_x=args.flip_x, scale=args.scale)
                    sel = select_boxes(boxes, scores, labels, post_cfg, {BASELINE: None, 'per_class_ped_0.20': 0.20})
                    if not ped_only_alt:
                        k0 = sel[BASELINE]
                        base_rows.append(
                            ds.generate_prediction_dicts(
                                batch,
                                [{'pred_boxes': boxes[k0], 'pred_scores': scores[k0], 'pred_labels': labels[k0] + 1}],
                                CLASSES,
                            )[0]
                        )
                    k1 = sel['per_class_ped_0.20']
                    if ped_only_alt:
                        k1 = k1[labels[k1] == PED_ID]
                    alt_rows.append(
                        ds.generate_prediction_dicts(
                            batch,
                            [{'pred_boxes': boxes[k1], 'pred_scores': scores[k1], 'pred_labels': labels[k1] + 1}],
                            CLASSES,
                        )[0]
                    )
                else:
                    pred_dicts, _ = model.post_processing(batch)
                    boxes = pred_dicts[0]['pred_boxes'].detach().float().cpu().contiguous()
                    scores = pred_dicts[0]['pred_scores'].detach().float().cpu().contiguous()
                    labels = (pred_dicts[0]['pred_labels'].detach().long().cpu() - 1).contiguous()
                    if (args.flip_x or args.scale != 1.0) and len(boxes):
                        boxes = boxes.clone()
                        if args.scale != 1.0:
                            boxes[:, :6] = boxes[:, :6] / float(args.scale)
                        if args.flip_x:
                            boxes[:, 1] = -boxes[:, 1]
                            boxes[:, 6] = -boxes[:, 6]
                    if not ped_only_alt:
                        row = ds.generate_prediction_dicts(
                            batch,
                            [{'pred_boxes': boxes, 'pred_scores': scores, 'pred_labels': labels + 1}],
                            CLASSES,
                        )[0]
                        base_rows.append(row)
                        alt_rows.append(row)
                    else:
                        keep = labels == PED_ID
                        alt_rows.append(
                            ds.generate_prediction_dicts(
                                batch,
                                [{'pred_boxes': boxes[keep], 'pred_scores': scores[keep], 'pred_labels': labels[keep] + 1}],
                                CLASSES,
                            )[0]
                        )
                if step % 100 == 0 or step == len(idxs):
                    split = 'train' if subset_ids is not None else 'val'
                    print(f'[vrcnn-{split}] {step}/{len(idxs)}', flush=True)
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

    args.out_dir.mkdir(parents=True, exist_ok=True)
    ds_cfg, model_cfg, _ = load_voxel_rcnn_configs(args.config, args.data_root)
    val_ds = make_ds(ds_cfg, 'val')
    val_ids = (args.data_root / 'ImageSets/val.txt').read_text(encoding='utf-8').split()
    info_ids = [info['point_cloud']['lidar_idx'] for info in val_ds.kitti_infos]
    if info_ids != val_ids:
        raise ValueError('Validation metadata and ImageSets/val.txt disagree')

    vb_p = args.out_dir / 'val_joint_0.01.pkl'
    va_p = args.out_dir / 'val_per_class_ped_0.20.pkl'
    tp_p = args.out_dir / 'train_proposals.pkl'

    if pure_val_only or not (vb_p.is_file() and va_p.is_file() and tp_p.is_file()):
        model = build_network(model_cfg=EasyDict(model_cfg), num_class=len(CLASSES), dataset=val_ds).cuda()
        ck = torch.load(str(args.ckpt), map_location='cuda', weights_only=False)
        model.load_state_dict(ck['model_state'], strict=True)
        model.eval()
        if pure_val_only:
            val_base, _ = infer_dual(model, val_ds)
            res = {
                'split': 'val',
                'frames': len(val_ds),
                'ckpt': str(args.ckpt),
                'epoch': int(ck.get('epoch', -1)),
                'u8_root': str(args.u8_root),
                'vrcnn_pure_val': eval_kitti(val_ds.kitti_infos, val_base),
            }
            (args.out_dir / 'vrcnn_pure_val.json').write_text(json.dumps(res, indent=2) + '\n', encoding='utf-8')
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
    best_w = {
        c: max((eval_kitti(val_ds.kitti_infos, val_base, val_cam, {c: w})[k], w) for w in (0.0, 0.25, 0.5, 0.75, 1.0))[1]
        for c, k in (('Car', 'Car_3d'), ('Cyclist', 'Cyc_3d'))
    }
    res = {
        'scope': 'Val-ONLY (1218 frames). Holdout NOT accessed.',
        'planb_pure_val': eval_kitti(val_ds.kitti_infos, planb_base),
        'u1_pure_val': eval_kitti(val_ds.kitti_infos, val_base),
        'planb_fused_car_cyc_val_w05_10': eval_kitti(
            val_ds.kitti_infos, planb_base, val_cam, {'Car': 0.5, 'Cyclist': 1.0}
        ),
        'u1_fused_car_cyc_val_w05_10': eval_kitti(
            val_ds.kitti_infos, val_base, val_cam, {'Car': 0.5, 'Cyclist': 1.0}
        ),
        'u1_fused_car_cyc_val_tuned_weights': best_w,
        'u1_fused_car_cyc_val_tuned': eval_kitti(val_ds.kitti_infos, val_base, val_cam, best_w),
    }
    (args.out_dir / 's1_car_cyc.json').write_text(json.dumps(res, indent=2) + '\n', encoding='utf-8')
    print('[EXPORT S1 DONE]', json.dumps(res['u1_pure_val']), flush=True)


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--stage', choices=('pure-val', 'export', 'train-refiner', 'eval-val', 'all'), default='all')
    ap.add_argument('--data-root', type=Path, default=DEFAULT_DATA)
    ap.add_argument('--u8-root', type=Path, default=DEFAULT_U8_ROOT)
    ap.add_argument('--config', type=Path, default=DEFAULT_CONFIG)
    ap.add_argument('--ckpt', type=Path, default=DEFAULT_CKPT)
    ap.add_argument('--out-dir', type=Path, default=DEFAULT_OUT)
    ap.add_argument('--val-cam', type=Path, default=DEFAULT_VAL_CAM)
    ap.add_argument('--train-cam', type=Path, default=DEFAULT_TR_CAM)
    ap.add_argument('--yolo-weights', type=Path, default=DEFAULT_YOLO_W)
    ap.add_argument('--planb-val', type=Path, default=DEFAULT_PLANB_VAL)
    ap.add_argument('--flip-x', action='store_true', help='Apply Y-axis flip (random_flip_along_x) TTA before voxelization and un-flip predictions')
    ap.add_argument('--scale', type=float, default=1.0, help='Apply global point cloud scale TTA in [0.5, 1.5] and un-scale predictions')
    args = ap.parse_args(argv)
    if not 0.5 <= args.scale <= 1.5:
        ap.error('--scale must be in [0.5, 1.5]')
    return args


def main(argv: list[str] | None = None):
    from evaluate_u1_val_fusion import run_stage_eval_val, run_stage_train_refiner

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
