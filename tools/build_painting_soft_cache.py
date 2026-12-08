#!/usr/bin/env python3
"""Build the soft-painting PointPainting cache used by the U1 ablation.

Same COCO yolov8s-seg weights, same imgsz, conf and IoU as
``prepare_pointpainting_labels.py --mode uint8``, so the only difference from
the reference cache is the painted value: class id plus quantised confidence
instead of a bare class id (see ``soft_painting_labels.py``).

Writes ``velodyne_u8`` (one byte per laser point, unchanged format) and
``gt_database_u8`` for matched GT sampling, plus a manifest with the
concatenated SHA-256 of each group.

Usage:
    python tools/build_painting_soft_cache.py --splits train val holdout
    python tools/build_painting_soft_cache.py --verify-frames 12   # class-map spot check
"""
from __future__ import annotations

import argparse
import hashlib
import json
import pickle
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
DEFAULT_DATA = ROOT / 'data/processed/kitti_three_class_seed666'
DEFAULT_SEG = ROOT / 'outputs/three_class/upgrade_v2/weights/yolov8s-seg.pt'
DEFAULT_OUT = ROOT / 'outputs/three_class/upgrade_v2/u1_soft_labels_84216'
DEFAULT_MANIFEST = ROOT / 'outputs/three_class/upgrade_v2/u1_soft_labels_84216_manifest.json'
REFERENCE_CACHE = ROOT / 'outputs/three_class/upgrade_v2/u1_uint8_labels_84216'


def digest(files: list[Path]) -> tuple[str, int]:
    sha, total = hashlib.sha256(), 0
    for path in files:
        data = path.read_bytes()
        sha.update(data)
        total += len(data)
    return sha.hexdigest(), total


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--data-root', type=Path, default=DEFAULT_DATA)
    ap.add_argument('--out-root', type=Path, default=DEFAULT_OUT)
    ap.add_argument('--seg-weights', type=Path, default=DEFAULT_SEG)
    ap.add_argument('--manifest', type=Path, default=DEFAULT_MANIFEST)
    ap.add_argument('--splits', nargs='+', default=['train', 'val', 'holdout'])
    ap.add_argument('--imgsz', type=int, default=1024)
    ap.add_argument('--conf', type=float, default=0.15)
    ap.add_argument('--device', default='cuda')
    ap.add_argument('--verify-frames', type=int, default=0,
                    help='Recompute the plain class map for this many frames and compare the low bits')
    args = ap.parse_args()

    import cv2
    import torch
    import ultralytics
    for p in (ROOT, ROOT / 'tools', ROOT / 'external/OpenPCDet'):
        if str(p) not in sys.path:
            sys.path.insert(0, str(p))
    from prepare_pointpainting_labels import assign_points_uint8, build_uint8_label_map
    from soft_painting_labels import build_packed_maps
    from visualize_predictions import module

    vel_dir, gt_dir = args.out_root / 'velodyne_u8', args.out_root / 'gt_database_u8'
    vel_dir.mkdir(parents=True, exist_ok=True)
    ids = sorted({fid for sp in args.splits
                  for fid in (args.data_root / 'ImageSets' / f'{sp}.txt').read_text().split()})
    print(f'[soft cache] {len(ids)} frames across {args.splits}', flush=True)

    yolo_seg = ultralytics.YOLO(str(args.seg_weights))
    t0, new_cnt, checked, mismatched = time.monotonic(), 0, 0, 0
    verify_every = max(1, len(ids) // args.verify_frames) if args.verify_frames else 0
    with torch.inference_mode():
        for step, fid in enumerate(ids, 1):
            out_u8 = vel_dir / f'{fid}.u8'
            lidar = args.data_root / 'training/velodyne' / f'{fid}.bin'
            point_count = lidar.stat().st_size // 16
            if out_u8.is_file() and out_u8.stat().st_size == point_count:
                continue
            img = cv2.imread(str(args.data_root / 'training/image_2' / f'{fid}.png'))
            pts_raw = np.fromfile(lidar, dtype=np.float32).reshape(-1, 4)
            calib = module.Calibration(str(args.data_root / 'training/calib' / f'{fid}.txt'))
            pts_img, pts_depth = calib.lidar_to_img(pts_raw[:, :3])
            res = yolo_seg.predict(img, imgsz=args.imgsz, conf=args.conf, iou=0.70,
                                   device=args.device, retina_masks=True, verbose=False)[0]
            if res.boxes is not None and len(res.boxes):
                cls_ids = res.boxes.cls.cpu().numpy().astype(int)
                confs = res.boxes.conf.cpu().numpy()
                xyxy = res.boxes.xyxy.cpu().numpy()
                masks = res.masks.data.cpu().numpy() if res.masks is not None else None
                packed = build_packed_maps(img.shape[0], img.shape[1], cls_ids, confs, xyxy, masks)
                if verify_every and step % verify_every == 0:
                    plain = build_uint8_label_map(img.shape[0], img.shape[1], cls_ids, xyxy, masks)
                    checked += 1
                    if not np.array_equal(packed & 3, plain):
                        mismatched += 1
                        print(f'[verify] class map differs on {fid}', flush=True)
            else:
                packed = np.zeros(img.shape[:2], dtype=np.uint8)
            labels = assign_points_uint8(pts_img, pts_depth, packed)
            tmp = out_u8.with_suffix('.u8.tmp')
            labels.tofile(tmp)
            tmp.replace(out_u8)
            new_cnt += 1
            if step % 500 == 0 or step == len(ids):
                print(f'[soft cache] {step}/{len(ids)} new={new_cnt} '
                      f'{time.monotonic() - t0:.0f}s', flush=True)

    from pcdet.ops.roiaware_pool3d import roiaware_pool3d_utils
    gt_dir.mkdir(parents=True, exist_ok=True)
    db_infos = pickle.loads((args.data_root / 'kitti_dbinfos_train.pkl').read_bytes())
    by_frame: dict[str, list[dict]] = {}
    for entries in db_infos.values():
        for e in entries:
            by_frame.setdefault(str(e['image_idx']), []).append(e)
    gt_files = fallbacks = 0
    for fid, entries in sorted(by_frame.items()):
        if fid not in set(ids):
            continue
        pts_raw = np.fromfile(str(args.data_root / 'training/velodyne' / f'{fid}.bin'),
                              dtype=np.float32).reshape(-1, 4)
        packed_all = np.fromfile(str(vel_dir / f'{fid}.u8'), dtype=np.uint8)
        boxes = np.stack([np.asarray(e['box3d_lidar'], dtype=np.float32) for e in entries], axis=0)
        in_box = roiaware_pool3d_utils.points_in_boxes_cpu(
            torch.from_numpy(pts_raw[:, :3]), torch.from_numpy(boxes)).numpy() > 0
        for bi, e in enumerate(entries):
            obj = packed_all[in_box[bi]]
            if len(obj) != int(e['num_points_in_gt']):
                fallbacks += 1
                gt_bin = args.data_root / 'gt_database' / Path(e['path']).name
                obj_4 = np.fromfile(str(gt_bin), dtype=np.float32).reshape(-1, 4)
                near = (np.abs(pts_raw[:, :3] - np.asarray(e['box3d_lidar'][:3], dtype=np.float32)) <= 4.0).all(axis=1)
                cand = pts_raw[near, :3]
                cand_p = packed_all[near]
                d2 = ((obj_4[:, None, :3] - cand[None, :, :]) ** 2).sum(axis=-1)
                obj = cand_p[d2.argmin(axis=1)] if len(cand) else np.zeros(len(obj_4), np.uint8)
            assert len(obj) == int(e['num_points_in_gt'])
            obj.tofile(str(gt_dir / f'{Path(e["path"]).stem}.u8'))
            gt_files += 1

    full_sha, full_bytes = digest(sorted(vel_dir.glob('*.u8')))
    gt_sha, gt_bytes = digest(sorted(gt_dir.glob('*.u8')))
    manifest = {
        'schema': 'song_soft_painting_cache_v1',
        'status': 'complete', 'mode': 'soft_packed_class_conf',
        'encoding': 'value = class | (round(conf*63) << 2); class = value & 3; conf = (value >> 2)/63',
        'seg_model': f'COCO pretrained {args.seg_weights.name} (zero KITTI leakage)',
        'ultralytics_version': ultralytics.__version__,
        'reference_cache': str(REFERENCE_CACHE.relative_to(ROOT)),
        'splits': args.splits, 'imgsz': args.imgsz, 'conf_thresh_all_classes': args.conf, 'iou': 0.70,
        'velodyne_u8_files': len(list(vel_dir.glob('*.u8'))),
        'velodyne_sha256_concat_sorted': full_sha, 'velodyne_bytes': full_bytes,
        'gt_database_u8_files': gt_files, 'gt_database_sha256_concat_sorted': gt_sha,
        'gt_database_bytes': gt_bytes, 'gt_boundary_nn_fallbacks': fallbacks,
        'class_map_spot_checks': checked, 'class_map_mismatches': mismatched,
        'elapsed_s': round(time.monotonic() - t0, 1),
    }
    args.manifest.write_text(json.dumps(manifest, ensure_ascii=False, indent=2) + '\n', encoding='utf-8')
    print('[soft cache DONE]', json.dumps(manifest, ensure_ascii=False, indent=2), flush=True)


if __name__ == '__main__':
    main()
