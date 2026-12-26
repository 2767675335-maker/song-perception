#!/usr/bin/env python3
"""Shared CPU KITTI matching and overlap functions for three-class analyses."""
import ast
import copy
import csv
import functools
import importlib.util
from pathlib import Path
import cv2
import numpy as np
import visualize_predictions as vis

ROOT = Path(__file__).resolve().parents[1]
_ROTATE_IOU_FN = None
_CALIB_CLS = None


def _get_rotate_iou_fn():
    """Load CPU rotate_iou_gpu_eval directly without triggering pcdet/__init__."""
    global _ROTATE_IOU_FN
    if _ROTATE_IOU_FN is None:
        mod_path = ROOT / 'external/OpenPCDet/pcdet/datasets/kitti/kitti_object_eval_python/rotate_iou.py'
        spec = importlib.util.spec_from_file_location('_song_kitti_rotate_iou', mod_path)
        if spec is None or spec.loader is None:
            raise ImportError(f'Unable to load rotate_iou from {mod_path}')
        mod = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(mod)
        _ROTATE_IOU_FN = mod.rotate_iou_gpu_eval
    return _ROTATE_IOU_FN


def _get_calib_cls():
    """Load KITTI Calibration class without importing pcdet/__init__."""
    global _CALIB_CLS
    if _CALIB_CLS is None:
        mod_path = ROOT / 'external/OpenPCDet/pcdet/utils/calibration_kitti.py'
        spec = importlib.util.spec_from_file_location('_song_kitti_calibration', mod_path)
        if spec is None or spec.loader is None:
            raise ImportError(f'Unable to load calibration_kitti from {mod_path}')
        mod = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(mod)
        _CALIB_CLS = mod.Calibration
    return _CALIB_CLS


def resolve_kitti_training_file(data_root: Path, subdir: str, filename: str) -> Path:
    """Resolve a KITTI training file, falling back to kitti_format when POSIX symlinks are absent on Windows."""
    candidate = data_root / 'training' / subdir / filename
    if candidate.is_file():
        return candidate
    fallback = ROOT / 'data/processed/kitti_format/training' / subdir / filename
    if fallback.is_file():
        return fallback
    return candidate


@functools.lru_cache(maxsize=None)
def load_calibration(frame_id: str, data_root: str | Path | None = None):
    """Load and cache KITTI Calibration by frame_id."""
    root_path = Path(data_root) if data_root is not None else (ROOT / 'data/processed/kitti_three_class_seed666')
    calib_path = resolve_kitti_training_file(root_path, 'calib', f'{frame_id}.txt')
    return _get_calib_cls()(str(calib_path))


def boxes3d_lidar_to_kitti_camera(boxes3d_lidar: np.ndarray, calib) -> np.ndarray:
    """Pure-NumPy equivalent of pcdet.utils.box_utils.boxes3d_lidar_to_kitti_camera."""
    boxes3d_lidar_copy = copy.deepcopy(boxes3d_lidar)
    xyz_lidar = boxes3d_lidar_copy[:, 0:3]
    l, w, h = boxes3d_lidar_copy[:, 3:4], boxes3d_lidar_copy[:, 4:5], boxes3d_lidar_copy[:, 5:6]
    r = boxes3d_lidar_copy[:, 6:7]
    xyz_lidar[:, 2] -= h.reshape(-1) / 2
    xyz_cam = calib.lidar_to_rect(xyz_lidar)
    r = -r - np.pi / 2
    return np.concatenate([xyz_cam, l, h, w, r], axis=-1)


def boxes3d_kitti_camera_to_imageboxes(boxes3d: np.ndarray, calib, image_shape=None) -> np.ndarray:
    """Pure-NumPy equivalent of pcdet.utils.box_utils.boxes3d_kitti_camera_to_imageboxes."""
    boxes_num = boxes3d.shape[0]
    l, h, w = boxes3d[:, 3], boxes3d[:, 4], boxes3d[:, 5]
    x_corners = np.array([l / 2., l / 2., -l / 2., -l / 2., l / 2., l / 2., -l / 2., -l / 2.], dtype=np.float32).T
    z_corners = np.array([w / 2., -w / 2., -w / 2., w / 2., w / 2., -w / 2., -w / 2., w / 2.], dtype=np.float32).T
    y_corners = np.zeros((boxes_num, 8), dtype=np.float32)
    y_corners[:, 4:8] = -h.reshape(boxes_num, 1).repeat(4, axis=1)
    ry = boxes3d[:, 6]
    zeros, ones = np.zeros(ry.size, dtype=np.float32), np.ones(ry.size, dtype=np.float32)
    rot_list = np.array([[np.cos(ry), zeros, -np.sin(ry)],
                         [zeros, ones, zeros],
                         [np.sin(ry), zeros, np.cos(ry)]])
    R_list = np.transpose(rot_list, (2, 0, 1))
    temp_corners = np.concatenate((x_corners.reshape(-1, 8, 1), y_corners.reshape(-1, 8, 1),
                                   z_corners.reshape(-1, 8, 1)), axis=2)
    rotated_corners = np.matmul(temp_corners, R_list)
    x = boxes3d[:, 0].reshape(-1, 1) + rotated_corners[:, :, 0].reshape(-1, 8)
    y = boxes3d[:, 1].reshape(-1, 1) + rotated_corners[:, :, 1].reshape(-1, 8)
    z = boxes3d[:, 2].reshape(-1, 1) + rotated_corners[:, :, 2].reshape(-1, 8)
    corners3d = np.concatenate((x.reshape(-1, 8, 1), y.reshape(-1, 8, 1), z.reshape(-1, 8, 1)), axis=2).astype(np.float32)
    pts_img, _ = calib.rect_to_img(corners3d.reshape(-1, 3))
    corners_in_image = pts_img.reshape(-1, 8, 2)
    boxes2d_image = np.concatenate([np.min(corners_in_image, axis=1), np.max(corners_in_image, axis=1)], axis=1)
    if image_shape is not None:
        boxes2d_image[:, 0] = np.clip(boxes2d_image[:, 0], a_min=0, a_max=image_shape[1] - 1)
        boxes2d_image[:, 1] = np.clip(boxes2d_image[:, 1], a_min=0, a_max=image_shape[0] - 1)
        boxes2d_image[:, 2] = np.clip(boxes2d_image[:, 2], a_min=0, a_max=image_shape[1] - 1)
        boxes2d_image[:, 3] = np.clip(boxes2d_image[:, 3], a_min=0, a_max=image_shape[0] - 1)
    return boxes2d_image


def functions():
    path=ROOT/'external/OpenPCDet/pcdet/datasets/kitti/kitti_object_eval_python/eval.py'
    tree=ast.parse(path.read_text());ctx={'np':np}
    for name in ['clean_data','image_box_overlap','compute_statistics_jit','get_thresholds','get_mAP_R40']:
        n=next(n for n in tree.body if isinstance(n,ast.FunctionDef) and n.name==name)
        n.decorator_list=[]
        exec(compile(ast.Module(body=[n],type_ignores=[]),str(path),'exec'),ctx)
    return ctx


def annotation(path,pred=False):
    lines=[line.split() for line in path.read_text().splitlines() if line.strip()]
    return {'name':np.array([p[0] for p in lines]),
      'bbox':np.array([[float(x) for x in p[4:8]] for p in lines]).reshape(-1,4),
      'occluded':np.array([int(p[2]) for p in lines]),'truncated':np.array([float(p[1]) for p in lines]),
      'alpha':np.array([float(p[3]) for p in lines]),
      'boxes':np.array([[float(x) for x in p[8:15]] for p in lines]).reshape(-1,7),
      'score':np.array([float(p[15]) if pred else 0 for p in lines])}


def overlaps(dt, gt, metric=2):
    """Compute exact 3D (metric=2) or BEV (metric=1) IoU matrix using Numba rotate_iou."""
    db = np.asarray(dt['boxes'], dtype=np.float64)
    gb = np.asarray(gt['boxes'], dtype=np.float64)
    n_dt, n_gt = len(db), len(gb)
    if n_dt == 0 or n_gt == 0:
        return np.zeros((n_dt, n_gt), dtype=np.float64)

    valid_d = (db[:, 0] > 0) & (db[:, 1] > 0) & (db[:, 2] > 0)
    valid_g = (gb[:, 0] > 0) & (gb[:, 1] > 0) & (gb[:, 2] > 0)
    if not (valid_d.any() and valid_g.any()):
        return np.zeros((n_dt, n_gt), dtype=np.float64)

    # boxes are [h, w, l, x, y, z, ry]; rotate_iou expects [x, z, l, w, ry]
    rotate_iou_fn = _get_rotate_iou_fn()
    d_bev = db[:, [3, 5, 2, 1, 6]]
    g_bev = gb[:, [3, 5, 2, 1, 6]]
    rinc = rotate_iou_fn(
        np.ascontiguousarray(d_bev, dtype=np.float32),
        np.ascontiguousarray(g_bev, dtype=np.float32),
        2,
    ).astype(np.float64)
    # Guard against float32 rounding in rotate_iou returning 0 for identical rotated boxes.
    same_bev = (
        (np.abs(d_bev[:, None, 0] - g_bev[None, :, 0]) <= 1e-6)
        & (np.abs(d_bev[:, None, 1] - g_bev[None, :, 1]) <= 1e-6)
        & (np.abs(d_bev[:, None, 2] - g_bev[None, :, 2]) <= 1e-6)
        & (np.abs(d_bev[:, None, 3] - g_bev[None, :, 3]) <= 1e-6)
        & (np.abs(np.sin(d_bev[:, None, 4] - g_bev[None, :, 4])) <= 1e-6)
    )
    if same_bev.any():
        rinc = np.where(same_bev, (db[:, 1] * db[:, 2])[:, None], rinc)

    if metric == 2:
        h_inter = np.maximum(
            0.0,
            np.minimum(db[:, 4:5], gb[:, 4:5].T)
            - np.maximum(db[:, 4:5] - db[:, 0:1], (gb[:, 4:5] - gb[:, 0:1]).T),
        )
        intersection = rinc * h_inter
        union = np.prod(db[:, :3], axis=1, keepdims=True) + np.prod(gb[:, :3], axis=1, keepdims=True).T - intersection
    else:
        intersection = rinc
        union = (db[:, 1] * db[:, 2])[:, None] + (gb[:, 1] * gb[:, 2])[None, :] - intersection

    valid_mask = (union > 0) & valid_d[:, None] & valid_g[None, :]
    result = np.zeros((n_dt, n_gt), dtype=np.float64)
    np.divide(intersection, union, out=result, where=valid_mask)
    return result


def write_csv(path,rows):
    with path.open('w',encoding='utf-8-sig',newline='') as f:
        w=csv.DictWriter(f,fieldnames=rows[0].keys());w.writeheader();w.writerows(rows)
