#!/usr/bin/env python3
"""Pre-generate COCO YOLOv8s-seg PointPainting caches (uint8 for U1 or float32 8-ch for SECOND).

Zero KITTI training leakage: uses pure COCO-pretrained yolov8s-seg.pt.
All paths default relative to the repository root and can be overridden via CLI flags.
"""
from __future__ import annotations

import argparse
import json
import pickle
import shutil
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
DEFAULT_DATA = ROOT / 'data/processed/kitti_three_class_seed666'
DEFAULT_SEG_WEIGHTS = ROOT / 'outputs/three_class/upgrade_v2/weights/yolov8s-seg.pt'
DEFAULT_U8_OUT = ROOT / 'outputs/three_class/upgrade_v2/u1_uint8_labels'
DEFAULT_F32_OUT = ROOT / 'outputs/three_class/upgrade_v2/painted_kitti_float32'
DEFAULT_MANIFEST_DIR = ROOT / 'outputs/three_class/upgrade_v2'

U1_CAR_COCO = {2}           # strict COCO car only (no bus/truck)
SECOND_CAR_COCO = {2, 5, 7} # car, bus, truck
PED_COCO = {0}              # person
BIKE_COCO = {1, 3}          # bicycle, motorcycle
CONF_THRESH = 0.15


def dilate_mask_3x3(mask: np.ndarray) -> np.ndarray:
    """Exact 1-pixel 3x3 binary dilation using pure NumPy."""
    m = (mask > 0).astype(np.uint8)
    if m.ndim != 2 or m.size == 0:
        return m
    padded = np.pad(m, ((1, 1), (1, 1)), mode='constant', constant_values=0)
    h, w = m.shape
    out = np.zeros_like(m)
    for dy in range(3):
        for dx in range(3):
            out |= padded[dy:dy + h, dx:dx + w]
    return out


def is_paired_rider(person_box: np.ndarray, bike_boxes: list[np.ndarray], *, require_below_mid: bool = True) -> bool:
    """Return True if a COCO person box overlaps a bicycle/motorcycle box above the rider threshold."""
    px1, py1, px2, py2 = [float(v) for v in person_box]
    for bb in bike_boxes:
        bx1, by1, bx2, by2 = [float(v) for v in bb]
        ix1, iy1 = max(px1, bx1), max(py1, by1)
        ix2, iy2 = min(px2, bx2), min(py2, by2)
        if ix2 > ix1 and iy2 > iy1:
            inter = (ix2 - ix1) * (iy2 - iy1)
            area_b = max(1.0, (bx2 - bx1) * (by2 - by1))
            if inter / area_b >= 0.15:
                if not require_below_mid or py2 >= 0.5 * (by1 + by2):
                    return True
    return False


def build_uint8_label_map(
    height: int,
    width: int,
    cls_ids: np.ndarray,
    xyxy: np.ndarray,
    masks: np.ndarray | None = None,
) -> np.ndarray:
    """Build U1 discrete uint8 label map: 0=Bg, 1=Car(car=2), 2=Ped, 3=Cyc; priority 3>2>1>0."""
    label_map = np.zeros((height, width), dtype=np.uint8)
    if len(cls_ids) == 0:
        return label_map
    bike_boxes = [xyxy[i] for i, c in enumerate(cls_ids) if int(c) in BIKE_COCO]
    items = []
    for i, (c, box) in enumerate(zip(cls_ids, xyxy, strict=True)):
        ci = int(c)
        lbl = 0
        if ci in U1_CAR_COCO:
            lbl = 1
        elif ci in BIKE_COCO:
            lbl = 3
        elif ci in PED_COCO:
            lbl = 3 if is_paired_rider(box, bike_boxes, require_below_mid=True) else 2
        if lbl > 0:
            items.append((lbl, i, box))
    items.sort(key=lambda t: t[0])
    for lbl, i, box in items:
        if masks is not None:
            m = masks[i]
            if m.shape != (height, width):
                import cv2
                m = cv2.resize(m, (width, height), interpolation=cv2.INTER_NEAREST)
            m_u8 = (m > 0.5).astype(np.uint8)
            if lbl in (2, 3):
                m_u8 = dilate_mask_3x3(m_u8)
            label_map[m_u8 > 0] = lbl
        else:
            x1, y1 = max(0, int(np.floor(box[0]))), max(0, int(np.floor(box[1])))
            x2, y2 = min(width, int(np.ceil(box[2]))), min(height, int(np.ceil(box[3])))
            if x2 > x1 and y2 > y1:
                label_map[y1:y2, x1:x2] = lbl
    return label_map


def build_float32_score_map(
    height: int,
    width: int,
    cls_ids: np.ndarray,
    confs: np.ndarray,
    xyxy: np.ndarray,
    masks: np.ndarray | None = None,
) -> np.ndarray:
    """Build SECOND continuous float32 score map (H, W, 3) for [p_car, p_ped, p_cyc]."""
    smap = np.zeros((height, width, 3), dtype=np.float32)
    if len(cls_ids) == 0:
        return smap
    bike_boxes = [xyxy[i] for i, c in enumerate(cls_ids) if int(c) in BIKE_COCO]
    for i, (c, sc, box) in enumerate(zip(cls_ids, confs, xyxy, strict=True)):
        ci, score = int(c), float(sc)
        ch, rider = None, False
        if ci in SECOND_CAR_COCO:
            ch = 0
        elif ci in BIKE_COCO:
            ch = 2
        elif ci in PED_COCO:
            ch = 1
            rider = is_paired_rider(box, bike_boxes, require_below_mid=False)
        if ch is None:
            continue
        if masks is not None:
            m = masks[i]
            if m.shape != (height, width):
                import cv2
                m = cv2.resize(m, (width, height), interpolation=cv2.INTER_NEAREST)
            m_u8 = (m > 0.5).astype(np.uint8)
            if ch in (1, 2):
                m_u8 = dilate_mask_3x3(m_u8)
            mb = m_u8 > 0
            smap[:, :, ch] = np.where(mb, np.maximum(smap[:, :, ch], score), smap[:, :, ch])
            if rider:
                smap[:, :, 2] = np.where(mb, np.maximum(smap[:, :, 2], score * 0.9), smap[:, :, 2])
        else:
            x1, y1 = max(0, int(np.floor(box[0]))), max(0, int(np.floor(box[1])))
            x2, y2 = min(width, int(np.ceil(box[2]))), min(height, int(np.ceil(box[3])))
            if x2 > x1 and y2 > y1:
                smap[y1:y2, x1:x2, ch] = np.maximum(smap[y1:y2, x1:x2, ch], score)
                if rider:
                    smap[y1:y2, x1:x2, 2] = np.maximum(smap[y1:y2, x1:x2, 2], score * 0.9)
    return smap


def assign_points_uint8(pts_img: np.ndarray, pts_depth: np.ndarray, label_map: np.ndarray) -> np.ndarray:
    """Sample uint8 labels at valid projected image coordinates."""
    h, w = label_map.shape
    labels = np.zeros(len(pts_depth), dtype=np.uint8)
    valid = (pts_depth > 0.1) & (pts_img[:, 0] >= 0) & (pts_img[:, 0] < w) & (pts_img[:, 1] >= 0) & (pts_img[:, 1] < h)
    if valid.any():
        u = np.clip(np.rint(pts_img[valid, 0]).astype(int), 0, w - 1)
        v = np.clip(np.rint(pts_img[valid, 1]).astype(int), 0, h - 1)
        labels[valid] = label_map[v, u]
    return labels


def assign_points_float32(pts_raw: np.ndarray, pts_img: np.ndarray, pts_depth: np.ndarray, score_map: np.ndarray) -> np.ndarray:
    """Filter FOV points and concatenate [p_car, p_ped, p_cyc, p_bg] to produce (N_fov, 8) float32."""
    h, w = score_map.shape[:2]
    fov = (
        (pts_depth > 0.1) & (pts_raw[:, 0] >= 0.0) & (pts_raw[:, 0] <= 72.0) & (np.abs(pts_raw[:, 1]) <= 42.0)
        & (pts_img[:, 0] >= 0) & (pts_img[:, 0] < w) & (pts_img[:, 1] >= 0) & (pts_img[:, 1] < h)
    )
    pts = pts_raw[fov]
    if len(pts) == 0:
        return np.zeros((0, 8), dtype=np.float32)
    u = np.clip(np.rint(pts_img[fov, 0]).astype(int), 0, w - 1)
    v = np.clip(np.rint(pts_img[fov, 1]).astype(int), 0, h - 1)
    vals = score_map[v, u]
    bg = np.clip(1.0 - vals.max(axis=1, keepdims=True), 0.0, 1.0)
    return np.concatenate([pts.astype(np.float32), vals.astype(np.float32), bg.astype(np.float32)], axis=1)


def match_gt_labels_nn(obj_xyz_local: np.ndarray, box_center: np.ndarray, scene_xyz: np.ndarray, scene_u8: np.ndarray) -> np.ndarray:
    """Fallback nearest-neighbor match for GT points whose box boundary differed by floating-point epsilon."""
    if len(obj_xyz_local) == 0:
        return np.zeros(0, dtype=np.uint8)
    abs_pts = obj_xyz_local + box_center
    near = (np.abs(scene_xyz - box_center) <= 4.0).all(axis=1)
    cand_xyz, cand_u8 = scene_xyz[near], scene_u8[near]
    if len(cand_xyz) == 0:
        return np.zeros(len(obj_xyz_local), dtype=np.uint8)
    d2 = ((abs_pts[:, None, :] - cand_xyz[None, :, :]) ** 2).sum(axis=-1)
    return cand_u8[d2.argmin(axis=1)]


def run_uint8_pipeline(data_root: Path, out_root: Path, seg_weights: Path, manifest_path: Path, imgsz: int, conf: float, device: str, *, val_only: bool = False):
    import cv2
    import torch
    import ultralytics
    for p in (ROOT, ROOT / 'tools', ROOT / 'external/OpenPCDet'):
        if str(p) not in sys.path:
            sys.path.insert(0, str(p))
    from visualize_predictions import module

    vel_u8_dir, gt_u8_dir = out_root / 'velodyne_u8', out_root / 'gt_database_u8'
    vel_u8_dir.mkdir(parents=True, exist_ok=True)
    splits = ('val',) if val_only else ('train', 'val', 'holdout')
    all_ids = sorted({fid for sp in splits for fid in (data_root / 'ImageSets' / f'{sp}.txt').read_text().split()})

    yolo_seg = ultralytics.YOLO(str(seg_weights))
    t0, new_cnt, total_bytes = time.monotonic(), 0, 0
    with torch.inference_mode():
        for step, fid in enumerate(all_ids, 1):
            out_u8 = vel_u8_dir / f'{fid}.u8'
            lidar_path = data_root / 'training/velodyne' / f'{fid}.bin'
            point_count = lidar_path.stat().st_size // 16
            if out_u8.is_file() and out_u8.stat().st_size == point_count:
                total_bytes += out_u8.stat().st_size
                continue
            img = cv2.imread(str(data_root / 'training/image_2' / f'{fid}.png'))
            pts_raw = np.fromfile(lidar_path, dtype=np.float32).reshape(-1, 4)
            calib = module.Calibration(str(data_root / 'training/calib' / f'{fid}.txt'))
            pts_img, pts_depth = calib.lidar_to_img(pts_raw[:, :3])
            res = yolo_seg.predict(img, imgsz=imgsz, conf=conf, iou=0.70, device=device, retina_masks=True, verbose=False)[0]
            if res.boxes is not None and len(res.boxes):
                lmap = build_uint8_label_map(img.shape[0], img.shape[1], res.boxes.cls.cpu().numpy().astype(int),
                                             res.boxes.xyxy.cpu().numpy(), res.masks.data.cpu().numpy() if res.masks is not None else None)
            else:
                lmap = np.zeros(img.shape[:2], dtype=np.uint8)
            labels = assign_points_uint8(pts_img, pts_depth, lmap)
            tmp_u8 = out_u8.with_suffix('.u8.tmp')
            labels.tofile(tmp_u8)
            tmp_u8.replace(out_u8)
            total_bytes += len(labels)
            new_cnt += 1
            if step % (100 if val_only else 500) == 0 or step == len(all_ids):
                print(f'[u1-u8] {step}/{len(all_ids)} new={new_cnt}', flush=True)

    by_frame: dict[str, list[dict]] = {}
    if not val_only:
        from pcdet.ops.roiaware_pool3d import roiaware_pool3d_utils

        gt_u8_dir.mkdir(parents=True, exist_ok=True)
        db_infos = pickle.loads((data_root / 'kitti_dbinfos_train.pkl').read_bytes())
        for entries in db_infos.values():
            for e in entries:
                by_frame.setdefault(str(e['image_idx']), []).append(e)
    gt_files, gt_bytes, fallbacks = 0, 0, 0
    for fid, entries in sorted(by_frame.items()):
        pts_raw = np.fromfile(str(data_root / 'training/velodyne' / f'{fid}.bin'), dtype=np.float32).reshape(-1, 4)
        u8_all = np.fromfile(str(vel_u8_dir / f'{fid}.u8'), dtype=np.uint8)
        boxes = np.stack([np.asarray(e['box3d_lidar'], dtype=np.float32) for e in entries], axis=0)
        in_box = roiaware_pool3d_utils.points_in_boxes_cpu(torch.from_numpy(pts_raw[:, :3]), torch.from_numpy(boxes)).numpy() > 0
        for bi, e in enumerate(entries):
            obj_u8 = u8_all[in_box[bi]]
            exp_n = int(e['num_points_in_gt'])
            if len(obj_u8) != exp_n:
                fallbacks += 1
                gt_bin = data_root / 'gt_database' / Path(e['path']).name
                obj_4 = np.fromfile(str(gt_bin), dtype=np.float32).reshape(-1, 4)
                obj_u8 = match_gt_labels_nn(obj_4[:, :3], np.asarray(e['box3d_lidar'][:3], dtype=np.float32), pts_raw[:, :3], u8_all)
            assert len(obj_u8) == exp_n
            obj_u8.tofile(str(gt_u8_dir / f'{Path(e["path"]).stem}.u8'))
            gt_files += 1
            gt_bytes += len(obj_u8)

    manifest = {
        'status': 'complete', 'mode': 'uint8', 'seg_model': f'COCO pretrained {seg_weights.name} (zero KITTI leakage)',
        'ultralytics_version': ultralytics.__version__, 'splits': splits, 'imgsz': imgsz,
        'conf_thresh_all_classes': conf, 'velodyne_u8_files': len(all_ids),
        'velodyne_u8_mb': round(total_bytes / (1024 * 1024), 2), 'gt_database_u8_files': gt_files,
        'gt_database_u8_mb': round(gt_bytes / (1024 * 1024), 2),
        'total_disk_mb': round((total_bytes + gt_bytes) / (1024 * 1024), 2),
        'gt_boundary_nn_fallbacks': fallbacks, 'elapsed_total_s': round(time.monotonic() - t0, 1),
    }
    manifest_path.parent.mkdir(parents=True, exist_ok=True)
    manifest_path.write_text(json.dumps(manifest, ensure_ascii=False, indent=2) + '\n', encoding='utf-8')
    print('[PREP uint8 DONE]', json.dumps(manifest, ensure_ascii=False, indent=2), flush=True)


def run_float32_pipeline(data_root: Path, out_root: Path, seg_weights: Path, manifest_path: Path, imgsz: int, conf: float, device: str):
    import cv2
    import torch
    for p in (ROOT, ROOT / 'tools', ROOT / 'external/OpenPCDet'):
        if str(p) not in sys.path:
            sys.path.insert(0, str(p))
    from pcdet.ops.roiaware_pool3d import roiaware_pool3d_utils
    from ultralytics import YOLO
    from visualize_predictions import module

    for sub in ('training/velodyne', 'training/calib', 'training/label_2', 'ImageSets'):
        (out_root / sub).mkdir(parents=True, exist_ok=True)
    for sp in ('train', 'val', 'holdout'):
        shutil.copy2(data_root / 'ImageSets' / f'{sp}.txt', out_root / 'ImageSets' / f'{sp}.txt')
        shutil.copy2(data_root / f'kitti_infos_{sp}.pkl', out_root / f'kitti_infos_{sp}.pkl')
    all_ids = sorted({fid for sp in ('train', 'val', 'holdout') for fid in (data_root / 'ImageSets' / f'{sp}.txt').read_text().split()})

    yolo_seg = YOLO(str(seg_weights))
    t0 = time.monotonic()
    with torch.inference_mode():
        for step, fid in enumerate(all_ids, 1):
            shutil.copy2(data_root / 'training/calib' / f'{fid}.txt', out_root / 'training/calib' / f'{fid}.txt')
            shutil.copy2(data_root / 'training/label_2' / f'{fid}.txt', out_root / 'training/label_2' / f'{fid}.txt')
            out_bin = out_root / 'training/velodyne' / f'{fid}.bin'
            if out_bin.is_file() and out_bin.stat().st_size > 0:
                continue
            img = cv2.imread(str(data_root / 'training/image_2' / f'{fid}.png'))
            pts_raw = np.fromfile(str(data_root / 'training/velodyne' / f'{fid}.bin'), dtype=np.float32).reshape(-1, 4)
            calib = module.Calibration(str(data_root / 'training/calib' / f'{fid}.txt'))
            pts_img, pts_depth = calib.lidar_to_img(pts_raw[:, :3])
            res = yolo_seg.predict(img, imgsz=imgsz, conf=conf, iou=0.70, device=device, retina_masks=True, verbose=False)[0]
            if res.boxes is not None and len(res.boxes):
                smap = build_float32_score_map(img.shape[0], img.shape[1], res.boxes.cls.cpu().numpy().astype(int),
                                               res.boxes.conf.cpu().numpy().astype(np.float32), res.boxes.xyxy.cpu().numpy(),
                                               res.masks.data.cpu().numpy() if res.masks is not None else None)
            else:
                smap = np.zeros((*img.shape[:2], 3), dtype=np.float32)
            assign_points_float32(pts_raw, pts_img, pts_depth, smap).tofile(str(out_bin))
            if step % 500 == 0 or step == len(all_ids):
                print(f'[painted-f32] {step}/{len(all_ids)}', flush=True)

    db_dir = out_root / 'gt_database'
    if db_dir.exists():
        shutil.rmtree(db_dir)
    db_dir.mkdir(parents=True)
    train_infos = pickle.loads((out_root / 'kitti_infos_train.pkl').read_bytes())
    all_db: dict[str, list[dict]] = {}
    for info in train_infos:
        fid = info['point_cloud']['lidar_idx']
        pts = np.fromfile(str(out_root / 'training/velodyne' / f'{fid}.bin'), dtype=np.float32).reshape(-1, 8)
        annos = info['annos']
        gt_boxes = annos['gt_boxes_lidar']
        if len(gt_boxes) == 0 or len(pts) == 0:
            continue
        pidx = roiaware_pool3d_utils.points_in_boxes_cpu(torch.from_numpy(pts[:, :3]), torch.from_numpy(gt_boxes.astype(np.float32))).numpy()
        for i in range(len(gt_boxes)):
            cname = str(annos['name'][i])
            if cname == 'DontCare':
                continue
            gp = pts[pidx[i] > 0].copy()
            gp[:, :3] -= gt_boxes[i, :3].astype(np.float32)
            fname = f'{fid}_{cname}_{i}.bin'
            gp.astype(np.float32).tofile(str(db_dir / fname))
            all_db.setdefault(cname, []).append({
                'name': cname, 'path': f'gt_database/{fname}', 'image_idx': fid, 'gt_idx': i,
                'box3d_lidar': gt_boxes[i], 'num_points_in_gt': int(len(gp)),
                'difficulty': int(annos['difficulty'][i]), 'bbox': annos['bbox'][i], 'score': float(annos['score'][i]),
            })
    (out_root / 'kitti_dbinfos_train.pkl').write_bytes(pickle.dumps(all_db))
    manifest = {
        'status': 'complete', 'mode': 'float32', 'seg_model': f'COCO pretrained {seg_weights.name} (zero KITTI leakage)',
        'conf_thresh': conf, 'frames': len(all_ids), 'gt_db_counts': {k: len(v) for k, v in all_db.items()},
        'elapsed_total_s': round(time.monotonic() - t0, 1),
    }
    manifest_path.parent.mkdir(parents=True, exist_ok=True)
    manifest_path.write_text(json.dumps(manifest, ensure_ascii=False, indent=2) + '\n', encoding='utf-8')
    print('[PREP float32 DONE]', json.dumps(manifest, ensure_ascii=False, indent=2), flush=True)


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--mode', choices=('uint8', 'float32'), default='uint8')
    ap.add_argument('--data-root', type=Path, default=DEFAULT_DATA)
    ap.add_argument('--out-root', type=Path, default=None)
    ap.add_argument('--seg-weights', type=Path, default=DEFAULT_SEG_WEIGHTS)
    ap.add_argument('--manifest', type=Path, default=None)
    ap.add_argument('--imgsz', type=int, default=1024)
    ap.add_argument('--conf', type=float, default=CONF_THRESH)
    ap.add_argument('--device', default='0')
    ap.add_argument('--val-only', action='store_true', help='Generate only the uint8 validation-frame cache')
    args = ap.parse_args(argv)
    if args.val_only and (args.mode != 'uint8' or args.out_root is None or args.manifest is None):
        ap.error('--val-only requires uint8 mode, --out-root and --manifest')
    return args


def main(argv: list[str] | None = None):
    args = parse_args(argv)
    if args.mode == 'uint8':
        out_root = args.out_root or DEFAULT_U8_OUT
        manifest = args.manifest or (DEFAULT_MANIFEST_DIR / 'u1_uint8_prep_manifest.json')
        run_uint8_pipeline(args.data_root, out_root, args.seg_weights, manifest, args.imgsz, args.conf, args.device,
                           val_only=args.val_only)
    else:
        out_root = args.out_root or DEFAULT_F32_OUT
        manifest = args.manifest or (DEFAULT_MANIFEST_DIR / 'stage_a_painted_data_manifest.json')
        run_float32_pipeline(args.data_root, out_root, args.seg_weights, manifest, args.imgsz, args.conf, args.device)


if __name__ == '__main__':
    main()
