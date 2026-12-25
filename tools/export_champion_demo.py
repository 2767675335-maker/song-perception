#!/usr/bin/env python3
"""Unified offline champion demo exporter for Tesla FSD v15 Reality View.

Supports two RTX 3050 4 GB VRAM-safe modes:
  1. champion_offline: arbitrary monocular MP4 -> staged 5-step pipeline
     (2D YOLO26m [+ optional YOLO11m WBF] -> Stage 10/9 day + CLRerNet night lanes
      -> per-frame depth_interval=1 -> stabilized 3D tracking/CIPV -> FSD v15 export)
  2. kitti_lidar_champion: read-only locked 4-Arch 12-Way KITTI Val 3D predictions
     -> FSD v15 Reality View (zero retraining, zero holdout access).
"""
from __future__ import annotations

import argparse
import base64
from collections import Counter
import csv
import gc
import json
import math
import os
from pathlib import Path
import pickle
import sys
import time

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.models.coco_road_adapter import COCO_ROAD_IDS, bbox_iou, map_coco_to_song_classes
from src.models.lane_adaptive import classify_lighting
from src.models.monocular_3d_lift import (
    CIPVRiskEstimator,
    CLASSES,
    LaneTemporalSmoother,
    MonocularGroundProjector,
    SimpleBEVTracker,
    estimate_ego_path,
)
from src.models.video_perception_engine import (
    EgoHoodReflectionFilter,
    YOLO11M_WEIGHTS,
    draw_annotated_frame,
    place_label_box,
    render_reality_view_html,
    resolve_yolo26_weights,
)

# Resolve heavy assets/outputs from SONG_ASSET_ROOT when running inside a clean git worktree
ASSET_ROOT = Path(os.environ['SONG_ASSET_ROOT']).resolve() if os.environ.get('SONG_ASSET_ROOT') else ROOT

# Paths for Stage 10 heterogeneous 6-model daytime lane ensemble & KITTI Val champion
CNX_WEIGHTS = ASSET_ROOT / 'outputs/road_training/upernet_convnext_lanes_v1/upernet_convnext_base_lanes_best.pth'
CNX_CONFIG_DIR = ASSET_ROOT / 'outputs/road_training/upernet_convnext_lanes_v1'
KITTI_DATA = ASSET_ROOT / 'data/processed/kitti_three_class_seed666'
KITTI_VAL_PKL_4ARCH = (
    ASSET_ROOT / 'outputs/three_class/upgrade_v2/ensemble_4arch_12way_cp70_cp60_perclass_route/val_joint_0.01.pkl'
)
KITTI_MAPPING_CSV = ASSET_ROOT / 'outputs/sequence_audit/current_split/frame_mapping.csv'
KITTI_GROUND_Z = -1.73
LANE_WORK_SIZE = (960, 540)

ENV_CLOUD_GRID = (128, 72)
ENV_DEPTH_RANGE = (2.8, 85.0)
MAPILLARY_ROAD_IDS = (13, 23, 24)
# Sky=27, Ego=64, CarMount=63, Vehicles/Persons/Riders/Animals
MAPILLARY_SKY_EGO_DYNAMIC_IDS = (
    0, 1, 19, 20, 21, 22, 27,
    52, 53, 54, 55, 56, 57, 58, 59, 60, 61, 62, 63, 64,
)
MAPILLARY_ROAD_SURFACE_IDS = (7, 8, 13, 14, 23, 24)


def _clear_cuda() -> None:
    gc.collect()
    try:
        import torch

        if torch.cuda.is_available():
            torch.cuda.empty_cache()
    except Exception:
        pass


def _peak_vram_mb() -> float | None:
    try:
        import torch

        if torch.cuda.is_available():
            return round(torch.cuda.max_memory_allocated() / 1048576.0, 1)
    except Exception:
        pass
    return None


def _reset_peak_vram() -> None:
    try:
        import torch

        if torch.cuda.is_available():
            torch.cuda.reset_peak_memory_stats()
    except Exception:
        pass


# ---------------------------------------------------------------------------
# Reusable pure-CPU helpers (covered by tests/test_export_champion_demo.py)
# ---------------------------------------------------------------------------

def calibrate_camera_from_road_depth(
    depth_maps: list[np.ndarray | None],
    semantic_grids: list[np.ndarray | None],
    img_w: int,
    img_h: int,
    *,
    fov_deg: float = 62.0,
    default_horizon: float = 0.44,
    default_cam_h: float = 1.45,
) -> tuple[float, float, float]:
    """Fit horizon_ratio and camera_height_m from Mapillary road pixels + metric depth (1/z = a*v + b)."""
    row_vs: list[float] = []
    row_invz: list[float] = []
    for dmap, sem in zip(depth_maps, semantic_grids):
        if dmap is None or sem is None:
            continue
        gh, gw = sem.shape[:2]
        if gh <= 0 or gw <= 0:
            continue
        d_s = cv2.resize(dmap.astype(np.float32, copy=False), (gw, gh), interpolation=cv2.INTER_NEAREST)
        road_mask = np.isin(sem, MAPILLARY_ROAD_IDS) & np.isfinite(d_s) & (d_s >= 4.0) & (d_s <= 55.0)
        min_px = max(6, int(0.08 * gw))
        r_lo = max(0, int(0.38 * gh))
        r_hi = min(gh, int(0.95 * gh))
        for r in range(r_lo, r_hi):
            rm = road_mask[r]
            if int(rm.sum()) >= min_px:
                row_vs.append((r + 0.5) / float(gh))
                row_invz.append(float(np.median(1.0 / d_s[r, rm])))

    if len(row_vs) < 8:
        return default_horizon, default_cam_h, 0.0
    vs = np.asarray(row_vs, dtype=np.float64)
    invz = np.asarray(row_invz, dtype=np.float64)
    if float(vs.max() - vs.min()) < 0.12:
        return default_horizon, default_cam_h, 0.0

    # 2-pass robust linear fit: trim outlier rows beyond max(0.004, 2.5 * MAD)
    A = np.column_stack([vs, np.ones_like(vs)])
    slope, intercept = np.linalg.lstsq(A, invz, rcond=None)[0]
    resid = invz - (slope * vs + intercept)
    mad = float(np.median(np.abs(resid - np.median(resid)))) * 1.4826
    keep = np.abs(resid) <= max(0.004, 2.5 * mad)
    if int(keep.sum()) >= 8 and float(vs[keep].max() - vs[keep].min()) >= 0.12:
        vs_f, invz_f = vs[keep], invz[keep]
    else:
        vs_f, invz_f = vs, invz

    A_f = np.column_stack([vs_f, np.ones_like(vs_f)])
    slope, intercept = np.linalg.lstsq(A_f, invz_f, rcond=None)[0]
    pred = slope * vs_f + intercept
    var_y = float(np.var(invz_f))
    r2 = (1.0 - float(np.var(invz_f - pred)) / var_y) if var_y > 1e-10 else 0.0
    if not np.isfinite(slope) or not np.isfinite(intercept) or slope <= 0.05 or r2 < 0.90:
        return default_horizon, default_cam_h, round(float(max(0.0, r2)), 4)

    h0 = -float(intercept) / float(slope)
    f_norm_y = (0.5 / math.tan(math.radians(float(fov_deg) * 0.5))) * (float(img_w) / max(1.0, float(img_h)))
    cam_h = 1.0 / (float(slope) * f_norm_y)
    if not (0.30 <= h0 <= 0.68 and 0.85 <= cam_h <= 3.20):
        return default_horizon, default_cam_h, round(float(r2), 4)
    return round(float(h0), 4), round(float(cam_h), 3), round(float(r2), 4)


def encode_env_rgb_jpg_b64(
    frame_bgr: np.ndarray,
    *,
    grid_size: tuple[int, int] = ENV_CLOUD_GRID,
    quality: int = 78,
) -> str:
    """Encode clean unannotated frame downsampled to ENV_CLOUD_GRID as compact JPEG base64."""
    gw, gh = int(grid_size[0]), int(grid_size[1])
    if frame_bgr is None or frame_bgr.size == 0:
        return ''
    rgb_s = cv2.resize(frame_bgr, (gw, gh), interpolation=cv2.INTER_AREA)
    ok, buf = cv2.imencode('.jpg', rgb_s, [int(cv2.IMWRITE_JPEG_QUALITY), int(quality)])
    return base64.b64encode(buf).decode('ascii') if ok else ''


def encode_env_depth_png_b64(
    depth_map: np.ndarray | None,
    dets: list[dict],
    projector: MonocularGroundProjector,
    *,
    grid_size: tuple[int, int] = ENV_CLOUD_GRID,
    z_range: tuple[float, float] = ENV_DEPTH_RANGE,
    max_y_m: float = 18.0,
    min_y_m: float = -0.6,
    max_abs_x_m: float = 52.0,
    semantic_grid: np.ndarray | None = None,
    filter_edges: bool = True,
) -> str:
    """Log-quantize a semantically-cleaned, foreground-masked depth map into 8-bit PNG (base64)."""
    if depth_map is None:
        return ''
    gw, gh = int(grid_size[0]), int(grid_size[1])
    z_min, z_max = float(z_range[0]), float(z_range[1])
    src_h, src_w = depth_map.shape[:2]
    if src_h <= 0 or src_w <= 0:
        return ''

    d = cv2.resize(depth_map.astype(np.float32, copy=False), (gw, gh), interpolation=cv2.INTER_NEAREST).copy()

    # 3x3 depth-discontinuity flying-pixel filter (removes stretched edge ramps)
    edge_bad = np.zeros((gh, gw), dtype=bool)
    if filter_edges:
        k3 = np.ones((3, 3), dtype=np.uint8)
        d_safe = np.where(np.isfinite(d) & (d > 0.0), d, z_max)
        d_min = cv2.erode(d_safe, k3)
        d_max = cv2.dilate(np.where(np.isfinite(d) & (d > 0.0), d, 0.0), k3)
        denom = np.maximum(d_safe, 1.0)
        edge_bad = ((d_max - d_min) / denom > 0.42) & ((d_safe - d_min) > 0.10 * d_safe) & ((d_max - d_safe) > 0.10 * d_safe)

    # Mask out foreground 2D detections (+1 cell margin) so point cloud never intersects 3D meshes
    sx = gw / float(max(1, projector.img_w))
    sy = gh / float(max(1, projector.img_h))
    for det in dets:
        box = det.get('bbox_xyxy')
        if not box or len(box) < 4:
            continue
        x1, y1, x2, y2 = (float(v) for v in box[:4])
        gx1 = max(0, min(gw, int(math.floor(x1 * sx)) - 1))
        gy1 = max(0, min(gh, int(math.floor(y1 * sy)) - 1))
        gx2 = max(0, min(gw, int(math.ceil(x2 * sx)) + 1))
        gy2 = max(0, min(gh, int(math.ceil(y2 * sy)) + 1))
        if gx2 > gx1 and gy2 > gy1:
            d[gy1:gy2, gx1:gx2] = 0.0

    # Pinhole back-projection consistent with MonocularGroundProjector
    u_norm = (np.arange(gw, dtype=np.float32) + 0.5) / float(gw)
    v_norm = (np.arange(gh, dtype=np.float32) + 0.5) / float(gh)
    f_norm_x = 0.5 / math.tan(math.radians(projector.fov_deg * 0.5))
    aspect = float(projector.img_w) / max(1.0, float(projector.img_h))
    x_right = ((u_norm[None, :] - 0.5) / f_norm_x) * d
    y_up = projector.camera_height_m - ((v_norm[:, None] - projector.horizon_ratio) / (f_norm_x * aspect)) * d

    valid = (
        np.isfinite(d)
        & (~edge_bad)
        & (d >= z_min)
        & (d <= z_max)
        & (y_up >= min_y_m)
        & (y_up <= max_y_m)
        & (np.abs(x_right) <= max_abs_x_m)
    )
    if semantic_grid is not None:
        sem = (
            cv2.resize(semantic_grid.astype(np.uint8, copy=False), (gw, gh), interpolation=cv2.INTER_NEAREST)
            if semantic_grid.shape[:2] != (gh, gw)
            else semantic_grid
        )
        valid &= ~np.isin(sem, MAPILLARY_SKY_EGO_DYNAMIC_IDS)
        # Keep roadside curbs/barriers/trees/bridges/buildings crisp while removing corridor asphalt Z-fighting
        valid &= ~(np.isin(sem, MAPILLARY_ROAD_SURFACE_IDS) & (np.abs(x_right) <= 9.5))
    else:
        valid &= ~((y_up < 0.22) & (np.abs(x_right) <= 7.5))
        valid &= d <= min(z_max, 78.0)

    log_min = math.log(z_min)
    log_span = math.log(z_max) - log_min
    safe_d = np.where(valid, d, z_min)
    t = np.clip((np.log(safe_d) - log_min) / log_span, 0.0, 1.0)
    q = np.where(valid, np.round(1.0 + t * 254.0), 0.0).astype(np.uint8)
    ok, buf = cv2.imencode('.png', q)
    if not ok:
        return ''
    return base64.b64encode(buf).decode('ascii')


def decode_env_depth_png_b64(b64: str, z_range: tuple[float, float] = (2.8, 62.0)) -> np.ndarray:
    """Decode base64 log-quantized 8-bit PNG back into float32 depth in meters (0 = invalid)."""
    if not b64:
        return np.zeros((0, 0), dtype=np.float32)
    raw = np.frombuffer(base64.b64decode(b64), dtype=np.uint8)
    q = cv2.imdecode(raw, cv2.IMREAD_GRAYSCALE)
    if q is None:
        return np.zeros((0, 0), dtype=np.float32)
    z_min, z_max = float(z_range[0]), float(z_range[1])
    out = np.zeros(q.shape, dtype=np.float32)
    mask = q > 0
    if np.any(mask):
        out[mask] = z_min * np.power(z_max / z_min, (q[mask].astype(np.float32) - 1.0) / 254.0)
    return out


def _height_gradient_rgb_u8(ys: np.ndarray) -> np.ndarray:
    """Vectorized sleek height-gradient palette matching reality_view.html."""
    rgb = np.empty((len(ys), 3), dtype=np.float32)
    m0 = ys < 0.25
    m1 = (ys >= 0.25) & (ys < 1.2)
    m2 = (ys >= 1.2) & (ys < 2.5)
    m3 = ys >= 2.5
    rgb[m0] = (0.22, 0.34, 0.50)
    if np.any(m1):
        t = (ys[m1] - 0.25) / 0.95
        rgb[m1, 0] = 0.14 + 0.04 * t
        rgb[m1, 1] = 0.62 + 0.32 * t
        rgb[m1, 2] = 0.88 + 0.10 * t
    if np.any(m2):
        t = (ys[m2] - 1.2) / 1.3
        rgb[m2, 0] = 0.18 + 0.72 * t
        rgb[m2, 1] = 0.86 - 0.04 * t
        rgb[m2, 2] = 0.66 - 0.42 * t
    if np.any(m3):
        t = np.clip((ys[m3] - 2.5) / 2.2, 0.0, 1.0)
        rgb[m3, 0] = 0.95
        rgb[m3, 1] = 0.64 - 0.28 * t
        rgb[m3, 2] = 0.20 - 0.06 * t
    return np.clip(np.round(rgb * 255.0), 0, 255).astype(np.uint8)


def _voxel_cap(pts: np.ndarray, voxel_m: float, cap: int, rng: np.random.Generator) -> np.ndarray:
    if pts.shape[0] == 0 or cap <= 0:
        return np.zeros((0, 3), dtype=np.float32)
    vox = np.floor(pts / float(voxel_m)).astype(np.int32)
    _, keep = np.unique(vox, axis=0, return_index=True)
    pts = pts[np.sort(keep)]
    if pts.shape[0] > cap:
        pts = pts[rng.choice(pts.shape[0], size=cap, replace=False)]
    return pts


def encode_kitti_lidar_colored_b64(
    bin_path: Path,
    *,
    max_points: int = 6000,
    voxel_m: float = 0.18,
    ground_voxel_m: float = 0.55,
    max_ground_points: int = 1200,
    scale: float = 100.0,
    seed: int = 0,
    calib: dict | None = None,
    image_bgr: np.ndarray | None = None,
    boxes_lidar: list | np.ndarray | None = None,
) -> tuple[str, str, int]:
    """Read KITTI velodyne .bin, mask 3D boxes, structure-downsample, and project true camera RGB."""
    if not bin_path.is_file():
        return '', '', 0
    raw = np.fromfile(str(bin_path), dtype=np.float32)
    if raw.size < 4:
        return '', '', 0
    pts = raw.reshape(-1, 4)[:, :3]
    mask = (
        np.isfinite(pts).all(axis=1)
        & (pts[:, 0] >= 2.0)
        & (pts[:, 0] <= 68.0)
        & (np.abs(pts[:, 1]) <= 28.0)
        & (pts[:, 2] >= -2.5)
        & (pts[:, 2] <= 5.2)
    )
    pts = pts[mask]
    if pts.shape[0] == 0:
        return '', '', 0

    # Mask out points inside detected 3D bounding boxes so LiDAR dots never poke through PBR car shells
    if boxes_lidar is not None and len(boxes_lidar) > 0:
        keep_mask = np.ones(pts.shape[0], dtype=bool)
        for box in boxes_lidar:
            bx, by, bz, bl, bw, bh, byaw = (float(v) for v in box[:7])
            dx = pts[:, 0] - bx
            dy = pts[:, 1] - by
            c, s = math.cos(byaw), math.sin(byaw)
            lx = c * dx + s * dy
            ly = -s * dx + c * dy
            inside = (
                (np.abs(lx) <= 0.52 * bl)
                & (np.abs(ly) <= 0.54 * bw)
                & (pts[:, 2] >= bz - 0.52 * bh)
                & (pts[:, 2] <= bz + 0.55 * bh)
            )
            keep_mask &= ~inside
        pts = pts[keep_mask]
        if pts.shape[0] == 0:
            return '', '', 0

    rng = np.random.default_rng(seed)
    yu_all = pts[:, 2] - KITTI_GROUND_Z
    is_struct = yu_all >= 0.22
    g_pts = _voxel_cap(pts[~is_struct], ground_voxel_m, min(max_ground_points, max_points), rng)
    s_cap = max(0, max_points - g_pts.shape[0])
    s_pts = _voxel_cap(pts[is_struct], voxel_m, s_cap, rng)
    pts = np.vstack([s_pts, g_pts]) if (s_pts.shape[0] and g_pts.shape[0]) else (s_pts if s_pts.shape[0] else g_pts)
    if pts.shape[0] == 0:
        return '', '', 0

    # Map KITTI LiDAR (x_fwd, y_left, z_up) -> Song ego (x_right, y_up_from_ground, z_fwd)
    xr = -pts[:, 1]
    yu = pts[:, 2] - KITTI_GROUND_Z
    zf = pts[:, 0]
    q = np.clip(np.round(np.stack([xr, yu, zf], axis=1) * float(scale)), -32767, 32767).astype('<i2')
    xyz_b64 = base64.b64encode(q.tobytes()).decode('ascii')

    # Initialize with sleek height-gradient fallback colors; override in-FOV points with real camera RGB
    rgb_u8 = _height_gradient_rgb_u8(yu)
    if calib is not None and image_bgr is not None and image_bgr.size > 0:
        try:
            ih, iw = image_bgr.shape[:2]
            proj = (calib['P2'] @ calib['R0_rect'] @ calib['Tr_velo_to_cam'])[:3, :]
            hom = np.column_stack([pts, np.ones(pts.shape[0], dtype=np.float32)])
            uvw = (proj @ hom.T).T
            depths = uvw[:, 2]
            in_front = depths > 0.5
            if np.any(in_front):
                u = uvw[in_front, 0] / depths[in_front]
                v = uvw[in_front, 1] / depths[in_front]
                ui = np.round(u).astype(np.int32)
                vi = np.round(v).astype(np.int32)
                in_img = (ui >= 0) & (ui < iw) & (vi >= 0) & (vi < ih)
                if np.any(in_img):
                    idxs = np.nonzero(in_front)[0][in_img]
                    rgb_u8[idxs] = image_bgr[vi[in_img], ui[in_img], ::-1]
        except Exception:
            pass
    rgb_b64 = base64.b64encode(rgb_u8.tobytes()).decode('ascii')
    return xyz_b64, rgb_b64, int(q.shape[0])


KITTI_3D_BOX_EDGES = (
    (0, 1), (1, 2), (2, 3), (3, 0),  # front face (+l/2)
    (4, 5), (5, 6), (6, 7), (7, 4),  # rear face (-l/2)
    (0, 4), (1, 5), (2, 6), (3, 7),  # connecting pillars
)
KITTI_PIP_CLASS_COLORS_BGR = {
    0: (255, 220, 48),   # Car: bright cyan-blue
    1: (52, 118, 255),   # Pedestrian: orange-red
    2: (80, 240, 110),   # Cyclist: bright green
}
KITTI_PIP_CIPV_COLOR_BGR = (0, 215, 255)  # CIPV: gold
KITTI_PIP_SHORT_NAMES = {0: 'Car', 1: 'Ped', 2: 'Cyc'}


def project_kitti_box_corners_2d(
    box_lidar: list[float] | np.ndarray,
    calib: dict,
) -> np.ndarray | None:
    """Project an OpenPCDet/KITTI LiDAR 3D box [cx,cy,cz,l,w,h,yaw] to 8 image pixels (8, 2)."""
    cx, cy, cz, l, w, h, yaw = (float(v) for v in box_lidar[:7])
    hl, hw, hh = 0.5 * l, 0.5 * w, 0.5 * h
    corners_local = np.array([
        [ hl,  hw, -hh], [ hl, -hw, -hh], [ hl, -hw,  hh], [ hl,  hw,  hh],
        [-hl,  hw, -hh], [-hl, -hw, -hh], [-hl, -hw,  hh], [-hl,  hw,  hh],
    ], dtype=np.float64)
    c, s = math.cos(yaw), math.sin(yaw)
    rot = np.array([[c, -s, 0.0], [s, c, 0.0], [0.0, 0.0, 1.0]], dtype=np.float64)
    corners_lidar = corners_local @ rot.T + np.array([cx, cy, cz], dtype=np.float64)
    proj = (calib['P2'] @ calib['R0_rect'] @ calib['Tr_velo_to_cam'])[:3, :]
    hom = np.column_stack([corners_lidar, np.ones(8, dtype=np.float64)])
    uvw = (proj @ hom.T).T
    depths = uvw[:, 2]
    if np.any(depths <= 0.3):
        return None
    pts_2d = uvw[:, :2] / depths[:, None]
    if not np.all(np.isfinite(pts_2d)):
        return None
    return pts_2d


def draw_kitti_3d_boxes_and_lanes(
    image_bgr: np.ndarray,
    boxes_lidar: list[list[float]],
    tracked_objs: list[list[float]],
    calib: dict,
    *,
    lanes_2d: list | None = None,
    cipv_track_id: int | None = None,
) -> tuple[np.ndarray, int]:
    """Overlay Stage 10 lanes and projected 8-corner 3D wireframes onto a KITTI front image copy."""
    vis = image_bgr.copy()
    ih, iw = vis.shape[:2]

    # 1. Semi-transparent Stage 10 lane lines
    if lanes_2d:
        lane_overlay = vis.copy()
        drawn_lane = False
        for ln in lanes_2d:
            pts_raw = ln.get('points') if isinstance(ln, dict) else ln
            if not pts_raw or len(pts_raw) < 2:
                continue
            pts_arr = np.round(np.asarray(pts_raw, dtype=np.float64)).astype(np.int32).reshape(-1, 1, 2)
            cv2.polylines(lane_overlay, [pts_arr], isClosed=False, color=(110, 225, 255), thickness=4, lineType=cv2.LINE_AA)
            drawn_lane = True
        if drawn_lane:
            cv2.addWeighted(lane_overlay, 0.55, vis, 0.45, 0.0, vis)

    # 2. Project & sort 3D boxes far-to-near so nearer wireframes paint cleanly on top
    items: list[tuple[float, np.ndarray, int, bool, float]] = []
    for box, obj in zip(boxes_lidar, tracked_objs):
        pts_2d = project_kitti_box_corners_2d(box, calib)
        if pts_2d is None:
            continue
        if (
            pts_2d[:, 0].max() < 0 or pts_2d[:, 0].min() >= iw
            or pts_2d[:, 1].max() < 0 or pts_2d[:, 1].min() >= ih
        ):
            continue
        cat = int(obj[0])
        tid = int(obj[7]) if len(obj) >= 8 else -1
        is_cipv = cipv_track_id is not None and tid == int(cipv_track_id)
        dist_m = math.hypot(float(box[0]), float(box[1]))
        items.append((dist_m, pts_2d, cat, is_cipv, float(box[0])))
    items.sort(key=lambda it: it[0], reverse=True)

    # Draw subtle translucent front-face highlights in one blended pass
    if items:
        face_overlay = vis.copy()
        for _, pts_2d, cat, is_cipv, _ in items:
            color = KITTI_PIP_CIPV_COLOR_BGR if is_cipv else KITTI_PIP_CLASS_COLORS_BGR.get(cat, (255, 220, 48))
            front_poly = np.round(pts_2d[:4]).astype(np.int32).reshape(-1, 1, 2)
            cv2.fillConvexPoly(face_overlay, front_poly, color, lineType=cv2.LINE_AA)
        cv2.addWeighted(face_overlay, 0.14, vis, 0.86, 0.0, vis)

    # Draw crisp anti-aliased 12-edge wireframes + compact translucent top labels (no front-face X)
    occupied: list[tuple[int, int, int, int]] = []
    label_specs: list[tuple[tuple[int, int, int, int], str, tuple[int, int, int]]] = []
    font = cv2.FONT_HERSHEY_SIMPLEX
    font_scale = 0.46
    for dist_m, pts_2d, cat, is_cipv, _ in items:
        color = KITTI_PIP_CIPV_COLOR_BGR if is_cipv else KITTI_PIP_CLASS_COLORS_BGR.get(cat, (255, 220, 48))
        thick = 2 if is_cipv else 1
        p_int = np.round(pts_2d).astype(np.int32)
        for a, b in KITTI_3D_BOX_EDGES:
            cv2.line(vis, tuple(p_int[a]), tuple(p_int[b]), color, thick, cv2.LINE_AA)

        short = KITTI_PIP_SHORT_NAMES.get(cat, 'Obj')
        text = f'CIPV {dist_m:.1f}m' if is_cipv else f'{short} {dist_m:.1f}m'
        (tw, th), baseline = cv2.getTextSize(text, font, font_scale, 1)
        box_w, box_h = tw + 8, th + baseline + 4
        x_anchor = int(round(float(pts_2d[:, 0].min())))
        y_top = int(round(float(pts_2d[:, 1].min())))
        y_bot = int(round(float(pts_2d[:, 1].max())))
        rect = place_label_box(x_anchor, y_top, y_bot, box_w, box_h, iw, ih, occupied, gap=2, margin=2)
        occupied.append(rect)
        label_specs.append((rect, text, color))

    if label_specs:
        lbl_overlay = vis.copy()
        for (rx1, ry1, rx2, ry2), _, color in label_specs:
            cv2.rectangle(lbl_overlay, (rx1, ry1), (rx2, ry2), (14, 20, 28), -1)
            cv2.rectangle(lbl_overlay, (rx1, ry1), (rx2, ry2), color, 1, cv2.LINE_AA)
        cv2.addWeighted(lbl_overlay, 0.72, vis, 0.28, 0.0, vis)
        for (rx1, ry1, rx2, ry2), text, color in label_specs:
            cv2.putText(vis, text, (rx1 + 4, ry2 - 4), font, font_scale, color, 1, cv2.LINE_AA)

    return vis, len(items)


def encode_kitti_lidar_points_b64(
    bin_path: Path,
    *,
    max_points: int = 3500,
    voxel_m: float = 0.25,
    scale: float = 100.0,
    seed: int = 0,
) -> tuple[str, int]:
    """Backward-compatible wrapper returning (xyz_int16_b64, point_count)."""
    xyz_b64, _, n_pts = encode_kitti_lidar_colored_b64(
        bin_path,
        max_points=max_points,
        voxel_m=voxel_m,
        ground_voxel_m=voxel_m,
        max_ground_points=max_points,
        scale=scale,
        seed=seed,
    )
    return xyz_b64, n_pts


def is_hard_scene_cut(
    prev_gray: np.ndarray | None,
    cur_gray: np.ndarray,
    prev_is_night: bool | None,
    cur_is_night: bool,
    *,
    corr_thr: float = 0.35,
    diff_thr: float = 45.0,
) -> bool:
    """Detect real hard scene cuts without false-triggering on low-FPS motion."""
    if prev_gray is None:
        return False
    if prev_is_night is not None and bool(prev_is_night) != bool(cur_is_night):
        return True
    h1 = cv2.calcHist([prev_gray], [0], None, [64], [0, 256])
    h2 = cv2.calcHist([cur_gray], [0], None, [64], [0, 256])
    cv2.normalize(h1, h1, alpha=1.0, norm_type=cv2.NORM_L1)
    cv2.normalize(h2, h2, alpha=1.0, norm_type=cv2.NORM_L1)
    corr = float(cv2.compareHist(h1, h2, cv2.HISTCMP_CORREL))
    prev_thumb = cv2.resize(prev_gray, (32, 18)).astype(np.float32)
    cur_thumb = cv2.resize(cur_gray, (32, 18)).astype(np.float32)
    mean_abs_diff = float(np.mean(np.abs(cur_thumb - prev_thumb)))
    return corr < corr_thr and mean_abs_diff > diff_thr


def filter_night_detections(
    dets: list[dict],
    img_w: int,
    img_h: int,
    *,
    is_night: bool,
    car_min_conf: float = 0.45,
    vr_min_conf: float = 0.50,
    min_area_frac: float = 0.00045,
    min_side_px: float = 14.0,
) -> tuple[list[dict], int]:
    """Suppress low-confidence / tiny glare ghost detections on night frames."""
    if not is_night:
        return list(dets), 0
    img_area = float(max(1, img_w * img_h))
    kept: list[dict] = []
    dropped = 0
    for d in dets:
        cls_name = str(d.get('class', ''))
        conf = float(d.get('confidence', 0.0))
        x1, y1, x2, y2 = [float(v) for v in d.get('bbox_xyxy', (0, 0, 0, 0))]
        bw = max(0.0, x2 - x1)
        bh = max(0.0, y2 - y1)
        min_conf = car_min_conf if cls_name == 'Car' else vr_min_conf
        if conf < min_conf or min(bw, bh) < min_side_px or (bw * bh) < min_area_frac * img_area:
            dropped += 1
            continue
        kept.append(d)
    return kept, dropped


def fuse_2d_wbf_same_class(
    primary: list[dict],
    secondary: list[dict],
    *,
    w1: float = 0.60,
    w2: float = 0.40,
    iou_thr: float = 0.55,
) -> list[dict]:
    """Simple class-aware weighted box fusion for optional YOLO26m + YOLO11m."""
    tagged = [(d, w1, 'p') for d in primary] + [(d, w2, 's') for d in secondary]
    tagged.sort(key=lambda item: float(item[0].get('confidence', 0.0)) * item[1], reverse=True)
    clusters: list[dict] = []
    for d, w, _ in tagged:
        cls_name = d.get('class')
        bb = [float(v) for v in d['bbox_xyxy']]
        conf = float(d.get('confidence', 0.0))
        best_cl = None
        best_iou = 0.0
        for cl in clusters:
            if cl['class'] != cls_name:
                continue
            ov = bbox_iou(bb, cl['rep_box'])
            if ov >= iou_thr and ov > best_iou:
                best_iou = ov
                best_cl = cl
        if best_cl is not None:
            ws = conf * w
            best_cl['wsum'] += ws
            best_cl['weight_total'] += w
            for k in range(4):
                best_cl['box_sum'][k] += bb[k] * ws
            best_cl['conf_sum'] += conf * w
            best_cl['rep_box'] = [v / best_cl['wsum'] for v in best_cl['box_sum']]
        else:
            ws = max(1e-6, conf * w)
            clusters.append({
                'class': cls_name,
                'wsum': ws,
                'weight_total': w,
                'box_sum': [v * ws for v in bb],
                'conf_sum': conf * w,
                'rep_box': list(bb),
                'vehicle_kind': d.get('vehicle_kind'),
            })
    w_norm = max(1e-6, w1 + w2)
    out: list[dict] = []
    for cl in clusters:
        entry = {
            'class': cl['class'],
            'confidence': round(min(1.0, cl['conf_sum'] / w_norm), 4),
            'bbox_xyxy': [round(v, 2) for v in cl['rep_box']],
        }
        if cl.get('vehicle_kind'):
            entry['vehicle_kind'] = cl['vehicle_kind']
        out.append(entry)
    return out


def compute_clamped_box_depth(
    bbox_xyxy: list[float] | tuple[float, ...],
    depth_map: np.ndarray | None,
    projector: MonocularGroundProjector,
    *,
    lo_ratio: float = 0.55,
    hi_ratio: float = 1.55,
    z_min: float = 2.0,
    z_max: float = 68.0,
) -> float | None:
    """Compute core-box (lower-middle) median depth clamped by y_bottom IPM distance."""
    h, w = projector.img_h, projector.img_w
    x1, y1, x2, y2 = [float(v) for v in bbox_xyxy]
    u_c = max(0.0, min(float(w - 1), 0.5 * (x1 + x2)))
    v_b = max(0.0, min(float(h - 1), y2))
    ipm_pt = projector.project_point(u_c, v_b, depth_map=None)
    z_ipm = float(ipm_pt[1]) if ipm_pt is not None else None

    z_med = None
    if depth_map is not None:
        dh, dw = depth_map.shape[:2]
        sx, sy = dw / float(max(1, w)), dh / float(max(1, h))
        ix1 = max(0, min(dw - 1, int(round((x1 + 0.25 * (x2 - x1)) * sx))))
        ix2 = max(ix1 + 1, min(dw, int(round((x1 + 0.75 * (x2 - x1)) * sx))))
        iy1 = max(0, min(dh - 1, int(round((y1 + 0.45 * (y2 - y1)) * sy))))
        iy2 = max(iy1 + 1, min(dh, int(round((y1 + 0.88 * (y2 - y1)) * sy))))
        patch = depth_map[iy1:iy2, ix1:ix2]
        valid = patch[np.isfinite(patch) & (patch >= z_min) & (patch <= z_max)]
        if valid.size > 0:
            z_med = float(np.median(valid))

    if z_med is None and z_ipm is None:
        return None
    if z_med is None:
        return max(z_min, min(z_max, z_ipm))
    if z_ipm is not None:
        lo = max(z_min, lo_ratio * z_ipm)
        hi = min(z_max, hi_ratio * z_ipm)
        if lo <= hi:
            z_med = max(lo, min(hi, z_med))
    return round(max(z_min, min(z_max, z_med)), 3)


def _lift_with_clamped_depth(
    det: dict,
    projector: MonocularGroundProjector,
    depth_map: np.ndarray | None,
) -> tuple[float, float, float, float, float] | None:
    """Lift a 2D box to 3D preferring clamped core-box median depth when available."""
    cls_name = det['class']
    vkind = det.get('vehicle_kind')
    base = projector.lift_box_2d(cls_name, det['bbox_xyxy'], depth_map=depth_map, vehicle_kind=vkind)
    if base is None:
        return None
    x_base, z_base, breadth, length, height = base
    z_clamp = det.get('depth_m_clamped')
    if z_clamp is None or not math.isfinite(float(z_clamp)) or float(z_clamp) <= 0.0:
        return base
    z_new = float(z_clamp)
    if z_base > 1e-3:
        x_new = max(-22.0, min(22.0, x_base * (z_new / z_base)))
    else:
        x_new = x_base
    return x_new, z_new, breadth, length, height


class StabilizedBEVTracker(SimpleBEVTracker):
    """BEV tracker with min_hits>=2 confirmation, night coast=1, and yaw clamp +-0.28 rad."""

    def __init__(
        self,
        *,
        min_hits: int = 2,
        day_coast_frames: int = 3,
        night_coast_frames: int = 1,
        max_abs_yaw: float = 0.28,
        lateral_move_thr_m: float = 0.12,
        lateral_streak_req: int = 3,
        **kwargs,
    ):
        super().__init__(enable_temporal_filter=True, coast_frames=day_coast_frames, **kwargs)
        self.min_hits = max(1, int(min_hits))
        self.day_coast_frames = max(0, int(day_coast_frames))
        self.night_coast_frames = max(0, int(night_coast_frames))
        self.max_abs_yaw = float(max_abs_yaw)
        self.lateral_move_thr_m = float(lateral_move_thr_m)
        self.lateral_streak_req = max(1, int(lateral_streak_req))
        self._lat_streak: dict[int, tuple[int, int]] = {}  # tid -> (sign, count)

    def reset(self) -> None:
        super().reset()
        self._lat_streak.clear()

    def _apply_match(self, tid: int, d: dict) -> None:
        prev_x = float(self._tracks[tid]['x'])
        prev_z = float(self._tracks[tid]['z'])
        super()._apply_match(tid, d)
        tr = self._tracks[tid]
        dx = float(tr['x']) - prev_x
        dz = float(tr['z']) - prev_z
        if abs(dx) >= self.lateral_move_thr_m:
            sign = 1 if dx > 0 else -1
            old_sign, old_cnt = self._lat_streak.get(tid, (0, 0))
            cnt = old_cnt + 1 if sign == old_sign else 1
            self._lat_streak[tid] = (sign, cnt)
        else:
            self._lat_streak[tid] = (0, 0)

        _, streak_cnt = self._lat_streak.get(tid, (0, 0))
        if tr['hits'] >= 3 and streak_cnt >= self.lateral_streak_req and abs(dz) >= 0.05:
            yaw_obs = max(-self.max_abs_yaw, min(self.max_abs_yaw, math.atan2(dx, max(1.0, abs(dz)))))
            tr['yaw'] = max(-self.max_abs_yaw, min(self.max_abs_yaw, 0.78 * tr['yaw'] + 0.22 * yaw_obs))
        else:
            # Straight / slow driving: smoothly converge yaw back to 0 along the lane.
            tr['yaw'] = float(tr['yaw']) * 0.75
            if abs(tr['yaw']) < 0.01:
                tr['yaw'] = 0.0

    def update(
        self,
        detections: list[dict],
        projector: MonocularGroundProjector,
        *,
        depth_map: np.ndarray | None = None,
        is_night: bool = False,
    ) -> list[list[float]]:
        self.coast_frames = self.night_coast_frames if is_night else self.day_coast_frames
        self._predict_tracks()

        high_dets, low_dets = [], []
        for det in detections:
            conf = float(det.get('confidence', 0.0))
            if conf < self.low_conf_thr:
                continue
            lifted = _lift_with_clamped_depth(det, projector, depth_map)
            if lifted is None:
                continue
            x, z, breadth, length, height = lifted
            item = {
                'cat': CLASSES.index(det['class']),
                'x': x,
                'y': float(det.get('y_m', 0.0)),
                'z': z,
                'breadth': breadth,
                'length': length,
                'height': height,
                'bbox': [float(v) for v in det['bbox_xyxy']],
                'conf': conf,
                'det': det,
            }
            if conf >= self.high_conf_thr:
                high_dets.append(item)
            else:
                low_dets.append(item)

        all_track_ids = list(self._tracks.keys())
        m1, mt1, md1 = self._match_stage(all_track_ids, high_dets)
        for tid, di in m1:
            self._apply_match(tid, high_dets[di])

        rescue_age = max(1, self.coast_frames)
        rem_tracks = [tid for tid in all_track_ids if tid not in mt1 and self._tracks[tid]['age'] <= rescue_age]
        m2, mt2, _ = self._match_stage(rem_tracks, low_dets)
        for tid, di in m2:
            self._apply_match(tid, low_dets[di])

        matched_track_ids = mt1 | mt2

        for di, d in enumerate(high_dets):
            if di in md1:
                continue
            from src.models.monocular_3d_lift import _ConstantVelocityAxis

            tid = self._next_id
            self._next_id += 1
            self._tracks[tid] = {
                'cat': d['cat'],
                'x': d['x'],
                'y': d['y'],
                'z': d['z'],
                'prev_x': d['x'],
                'prev_z': d['z'],
                'kf_x': _ConstantVelocityAxis(d['x'], init_p_pos=0.5, init_p_vel=0.5),
                'kf_y': _ConstantVelocityAxis(d['y'], init_p_pos=0.1, init_p_vel=0.1),
                'kf_z': _ConstantVelocityAxis(d['z'], init_p_pos=1.2, init_p_vel=1.0),
                'breadth': d['breadth'],
                'length': d['length'],
                'height': d['height'],
                'bbox': d['bbox'],
                'yaw': 0.0,
                'hits': 1,
                'conf': d['conf'],
                'age': 0,
                'coasted': False,
            }
            self._lat_streak[tid] = (0, 0)
            matched_track_ids.add(tid)
            d['det']['track_id'] = tid

        effective_max_age = max(self.max_age, self.coast_frames)
        stale = []
        for tid, tr in self._tracks.items():
            if tid not in matched_track_ids:
                tr['age'] += 1
                tr['coasted'] = True
                tr['yaw'] *= 0.85
                tr['conf'] = max(0.05, float(tr['conf']) * 0.90)
                if tr['age'] > effective_max_age:
                    stale.append(tid)
        for tid in stale:
            self._tracks.pop(tid, None)
            self._lat_streak.pop(tid, None)

        if len(self._tracks) > self.max_active_tracks:
            excess = len(self._tracks) - self.max_active_tracks
            victims = sorted(
                self._tracks.items(),
                key=lambda kv: (-kv[1]['age'], kv[1]['hits'], kv[1]['conf']),
            )[:excess]
            for tid, _ in victims:
                self._tracks.pop(tid, None)
                self._lat_streak.pop(tid, None)

        out: list[list[float]] = []
        for tid, tr in self._tracks.items():
            # Strict confirmation gate: drop single-frame unconfirmed ghost tracks.
            if int(tr['hits']) < self.min_hits:
                continue
            emit = tr['age'] == 0 or (tr['age'] <= self.coast_frames)
            if emit:
                yaw = max(-self.max_abs_yaw, min(self.max_abs_yaw, float(tr['yaw'])))
                out.append([
                    int(tr['cat']),
                    round(float(tr['x']), 3),
                    round(float(tr['z']), 3),
                    round(float(tr['breadth']), 3),
                    round(float(tr['length']), 3),
                    round(float(tr['height']), 3),
                    round(yaw, 3),
                    int(tid),
                    round(float(tr['conf']), 2),
                ])
        return out


# ---------------------------------------------------------------------------
# KITTI coordinate mapping & best-sequence selector (read-only)
# ---------------------------------------------------------------------------

def map_kitti_box_to_replay(label: str, score: float, box_lidar, track_id: int) -> list[float] | None:
    """Convert KITTI LiDAR box (fwd, left, z, l, w, h, yaw) to FSD reality_view tuple."""
    if label not in CLASSES:
        return None
    forward, left, _, length, breadth, height, yaw = [float(v) for v in box_lidar]
    if not (0.0 < forward <= 75.0 and abs(left) <= 24.0):
        return None
    return [
        CLASSES.index(label),
        round(-left, 4),
        round(forward, 4),
        round(breadth, 4),
        round(length, 4),
        round(height, 4),
        round(-yaw, 4),
        int(track_id),
        round(float(score), 4),
    ]


def _wrap_pi(angle: float) -> float:
    return (angle + math.pi) % (2.0 * math.pi) - math.pi


def assign_simple_lidar_track_ids(
    frames_raw_objs: list[list[list[float]]],
    *,
    max_dist_m: float = 4.0,
) -> list[list[list[float]]]:
    """Assign class-aware nearest-neighbor IDs across KITTI frames with +-pi yaw stabilization."""
    next_id = 1
    prev_tracks: list[tuple[int, int, float, float, float]] = []  # (tid, cat, x, z, prev_yaw)
    out_frames: list[list[list[float]]] = []
    for objs in frames_raw_objs:
        used_prev: set[int] = set()
        cur_tracks: list[tuple[int, int, float, float, float]] = []
        frame_out: list[list[float]] = []
        for row in objs:
            cat, x, z, yaw = int(row[0]), float(row[1]), float(row[2]), float(row[6])
            best_idx = -1
            best_d = max_dist_m
            for pi, (tid, pcat, px, pz, _pyaw) in enumerate(prev_tracks):
                if pi in used_prev or pcat != cat:
                    continue
                dist = math.hypot(x - px, z - pz)
                if dist < best_d:
                    best_d = dist
                    best_idx = pi
            if best_idx >= 0:
                used_prev.add(best_idx)
                tid = prev_tracks[best_idx][0]
                prev_yaw = prev_tracks[best_idx][4]
                if abs(_wrap_pi(yaw - prev_yaw)) > math.pi / 2.0:
                    yaw = _wrap_pi(yaw + math.pi)
                yaw = _wrap_pi(prev_yaw + 0.35 * _wrap_pi(yaw - prev_yaw))
            else:
                tid = next_id
                next_id += 1
                yaw = _wrap_pi(yaw)
            cur_tracks.append((tid, cat, x, z, yaw))
            updated = list(row)
            updated[6] = round(yaw, 4)
            if len(updated) >= 9:
                updated[7] = tid
            else:
                updated.extend([tid, 1.0])
            frame_out.append(updated)
        prev_tracks = cur_tracks
        out_frames.append(frame_out)
    return out_frames


def select_best_kitti_window(
    runs: dict[str, list[list[tuple[int, str]]]],
    by_id: dict[str, tuple[dict, dict]],
    *,
    seq_spec: str | None = None,
    min_frames: int = 30,
    max_frames: int = 60,
    score_thr: float = 0.50,
) -> tuple[str, list[tuple[int, str]]]:
    """Select an exciting 30-60 frame contiguous KITTI Val window (or honor --seq)."""
    if seq_spec:
        parts = seq_spec.split(':')
        drive = parts[0]
        if drive not in runs or not runs[drive]:
            raise ValueError(f'Drive not found in KITTI Val mapping: {drive}')
        seq = max(runs[drive], key=len)
        if len(parts) == 3:
            s_raw, e_raw = int(parts[1]), int(parts[2])
            seq = [(r, f) for r, f in seq if s_raw <= r <= e_raw]
        elif len(seq) > max_frames:
            seq = seq[:max_frames]
        if not seq:
            raise ValueError(f'No matching frames for --seq {seq_spec}')
        return drive, seq

    best_score = -1.0
    best_drive = ''
    best_seq: list[tuple[int, str]] = []
    for drive, drive_runs in runs.items():
        for run in drive_runs:
            if len(run) < min_frames:
                continue
            win = min(len(run), max_frames)
            for start in range(0, len(run) - win + 1, max(1, win // 4)):
                cand = run[start : start + win]
                cars = peds = cycs = 0
                for _, fid in cand:
                    pred, _ = by_id[fid]
                    for lbl, sc, box in zip(pred['name'], pred['score'], pred['boxes_lidar']):
                        if float(sc) < score_thr or not (0.0 < float(box[0]) <= 75.0 and abs(float(box[1])) <= 24.0):
                            continue
                        if lbl == 'Car':
                            cars += 1
                        elif lbl == 'Pedestrian':
                            peds += 1
                        elif lbl == 'Cyclist':
                            cycs += 1
                n_classes = int(cars > 0) + int(peds > 0) + int(cycs > 0)
                total_score = (cars + 4.0 * peds + 3.0 * cycs) / float(max(1, len(cand))) + 4.0 * n_classes
                if total_score > best_score:
                    best_score = total_score
                    best_drive = drive
                    best_seq = cand
    if not best_seq:
        # Fallback to longest available run
        for drive, drive_runs in runs.items():
            for run in drive_runs:
                if len(run) > len(best_seq):
                    best_drive = drive
                    best_seq = run[:max_frames]
    return best_drive, best_seq


# ---------------------------------------------------------------------------
# Staged GPU runners (RTX 3050 4 GB VRAM-safe)
# ---------------------------------------------------------------------------

def _run_stage1_2d_detection(
    frames: list[np.ndarray],
    lightings: list[dict],
    *,
    device: str,
    conf: float,
    fuse_yolo11m: bool,
) -> tuple[list[list[dict]], str, int, int]:
    from ultralytics import YOLO

    use_half = device == 'cuda'
    y26m_path = resolve_yolo26_weights('m')
    if y26m_path is None:
        raise FileNotFoundError('YOLO26m weights not found at expected path.')

    model = YOLO(str(y26m_path))
    primary_dets: list[list[dict]] = []
    for fr in frames:
        res, = model.predict(
            fr, device=device, imgsz=960, conf=conf, iou=0.65,
            half=use_half, max_det=200, classes=list(COCO_ROAD_IDS), verbose=False,
        )
        raw = [
            {'coco_id': int(c), 'confidence': float(s), 'bbox_xyxy': b}
            for b, s, c in zip(
                res.boxes.xyxy.cpu().tolist(),
                res.boxes.conf.cpu().tolist(),
                res.boxes.cls.cpu().tolist(),
            )
        ]
        primary_dets.append(map_coco_to_song_classes(raw, min_conf=conf))
    del model
    _clear_cuda()
    obj_label = 'YOLO26m@960'

    if fuse_yolo11m and YOLO11M_WEIGHTS.is_file():
        y11 = YOLO(str(YOLO11M_WEIGHTS))
        fused: list[list[dict]] = []
        for fr, pdets in zip(frames, primary_dets):
            res, = y11.predict(
                fr, device=device, imgsz=1280, conf=conf, iou=0.70,
                half=use_half, max_det=200, verbose=False,
            )
            sdets = [
                {'class': CLASSES[int(c)], 'confidence': float(s), 'bbox_xyxy': [round(float(v), 2) for v in b]}
                for b, s, c in zip(
                    res.boxes.xyxy.cpu().tolist(),
                    res.boxes.conf.cpu().tolist(),
                    res.boxes.cls.cpu().tolist(),
                )
                if 0 <= int(c) < len(CLASSES)
            ]
            fused.append(fuse_2d_wbf_same_class(pdets, sdets, w1=0.60, w2=0.40, iou_thr=0.55))
        primary_dets = fused
        del y11
        _clear_cuda()
        obj_label = 'YOLO26m@960+YOLO11m@1280(WBF)'

    hood_filter = EgoHoodReflectionFilter(enabled=True)
    cleaned: list[list[dict]] = []
    hood_dropped = 0
    night_dropped = 0
    for fr, dets, light in zip(frames, primary_dets, lightings):
        h, w = fr.shape[:2]
        dets, hd = hood_filter.filter_frame(dets, w, h)
        hood_dropped += hd
        dets, nd = filter_night_detections(dets, w, h, is_night=bool(light['is_night']))
        night_dropped += nd
        cleaned.append(dets)
    return cleaned, obj_label, hood_dropped, night_dropped


def _run_day_lanes_staged(
    frames_day: list[np.ndarray],
    *,
    device: str,
) -> tuple[list[list[dict]], str, list[np.ndarray | None]]:
    """Run Stage 10 6-model heterogeneous daytime ensemble serially (fallback to Stage 9)."""
    if not frames_day:
        return [], 'none', []

    import torch
    from src.models.lane_mapillary import (
        CLASS_LANE_GENERAL,
        MapillaryEnsembleLaneDetector,
        decode_lane_segments,
        resolve_default_model_dir,
        resolve_default_panoptic_dir,
    )
    from src.models.lane_segformer import (
        SegFormerLaneDetector,
        merge_non_overlapping_rescue_lines,
        resolve_default_b4_config_dir,
        resolve_default_b4_weights_path,
        resolve_default_b5_config_dir,
        resolve_default_b5_weights_path,
        resolve_default_config_dir,
        resolve_default_weights_path,
        split_and_veto_lines_with_prob_map,
    )

    use_fp16 = device == 'cuda' and torch.cuda.is_available()
    work_imgs = [
        cv2.resize(f, LANE_WORK_SIZE, interpolation=cv2.INTER_AREA) if (f.shape[1], f.shape[0]) != LANE_WORK_SIZE else f
        for f in frames_day
    ]
    scales = [(f.shape[1] / float(LANE_WORK_SIZE[0]), f.shape[0] / float(LANE_WORK_SIZE[1])) for f in frames_day]

    # 2a. Mapillary Mask2Former Semantic+Panoptic v3
    m2f = MapillaryEnsembleLaneDetector(
        semantic_dir=resolve_default_model_dir(),
        panoptic_dir=resolve_default_panoptic_dir(),
        device=device,
    )
    m2f_lines: list[list[dict]] = []
    argmax_maps: list[np.ndarray | None] = []
    for wimg in work_imgs:
        res = m2f.detect(wimg, return_argmax=True)
        m2f_lines.append(res['lines'])
        argmax_maps.append(res.get('argmax_map'))
    del m2f
    _clear_cuda()

    # 2b. SegFormer-B2 valley-split & veto
    b2_w, b2_c = resolve_default_weights_path(), resolve_default_config_dir()
    if b2_w.is_file() and (b2_c / 'config.json').is_file():
        b2 = SegFormerLaneDetector(weights_path=b2_w, config_dir=b2_c, device=device, use_fp16=use_fp16)
        vetoed: list[list[dict]] = []
        for lns, wimg in zip(m2f_lines, work_imgs):
            prob = b2.infer_prob(wimg, out_size=LANE_WORK_SIZE)
            vetoed.append(
                split_and_veto_lines_with_prob_map(
                    lns, prob, split_thr=0.25, max_gap=16, veto_thr=0.20, ksize=7, img_size=LANE_WORK_SIZE,
                )
            )
        del b2
        _clear_cuda()
    else:
        vetoed = m2f_lines

    # 2c. SegFormer-B4 & B5 probabilities
    b4_probs: list[np.ndarray] = []
    b4_w, b4_c = resolve_default_b4_weights_path(), resolve_default_b4_config_dir()
    if b4_w.is_file() and (b4_c / 'config.json').is_file():
        b4 = SegFormerLaneDetector(weights_path=b4_w, config_dir=b4_c, device=device, use_fp16=use_fp16)
        b4_probs = [b4.infer_prob(wimg, out_size=LANE_WORK_SIZE) for wimg in work_imgs]
        del b4
        _clear_cuda()

    b5_probs: list[np.ndarray] = []
    b5_w, b5_c = resolve_default_b5_weights_path(), resolve_default_b5_config_dir()
    if b5_w.is_file() and (b5_c / 'config.json').is_file():
        b5 = SegFormerLaneDetector(weights_path=b5_w, config_dir=b5_c, device=device, use_fp16=use_fp16)
        b5_probs = [b5.infer_prob(wimg, out_size=LANE_WORK_SIZE) for wimg in work_imgs]
        del b5
        _clear_cuda()

    # 2d. Optional Stage 10 UPerNet-ConvNeXt-Base
    cnx_probs: list[np.ndarray] = []
    stage10_ok = False
    if CNX_WEIGHTS.is_file() and (CNX_CONFIG_DIR / 'config.json').is_file():
        try:
            from tools.eval_stage10_convnext import UperNetConvNeXtLaneDetector

            cnx = UperNetConvNeXtLaneDetector(CNX_WEIGHTS, CNX_CONFIG_DIR, device=device, use_fp16=use_fp16)
            cnx_probs = [cnx.infer_prob(wimg, out_size=LANE_WORK_SIZE) for wimg in work_imgs]
            del cnx
            _clear_cuda()
            stage10_ok = True
        except Exception as exc:
            print(f'[WARN] Stage 10 UPerNet-ConvNeXt load failed ({exc}); falling back to Stage 9 5-model.', flush=True)
            _clear_cuda()

    # Merge rescue lines (Stage 10: 0.5*(avg45 + cnx); Stage 9: avg45)
    final_lines: list[list[dict]] = []
    for i, (base_lns, wimg, am, (sx, sy)) in enumerate(zip(vetoed, work_imgs, argmax_maps, scales)):
        merged = base_lns
        if b4_probs:
            avg45 = 0.5 * (b4_probs[i] + b5_probs[i]) if b5_probs else b4_probs[i]
            if stage10_ok and cnx_probs:
                rescue_prob = 0.5 * (avg45 + cnx_probs[i])
                mask_thr = 0.20
                min_sc = 0.85
                # Guard: decode from blended Stage 10 probability map
                cands = decode_lane_segments(
                    rescue_prob >= mask_thr,
                    rescue_prob,
                    am if am is not None else np.full((LANE_WORK_SIZE[1], LANE_WORK_SIZE[0]), CLASS_LANE_GENERAL, dtype=np.int32),
                    wimg,
                    semantic_guard=(am is not None),
                    max_side_edge_thr=0.15,
                    return_meta=True,
                )
            else:
                rescue_prob = avg45
                min_sc = 0.85
                cands = decode_lane_segments(
                    rescue_prob >= 0.55,
                    rescue_prob,
                    am if am is not None else np.full((LANE_WORK_SIZE[1], LANE_WORK_SIZE[0]), CLASS_LANE_GENERAL, dtype=np.int32),
                    wimg,
                    semantic_guard=(am is not None),
                    max_side_edge_thr=0.15,
                    return_meta=True,
                )
            merged = merge_non_overlapping_rescue_lines(
                base_lns, cands, min_score=min_sc, max_overlap=0.30, tol_px=10.0, img_size=LANE_WORK_SIZE,
            )
        if sx != 1.0 or sy != 1.0:
            merged = [
                {**it, 'points': [[round(p[0] * sx, 2), round(p[1] * sy, 2)] for p in it['points']]}
                for it in merged
            ]
        final_lines.append(merged)

    label = 'Stage10-6Model(M2F+B2+avg45+ConvNeXt)' if stage10_ok else 'Stage9-5Model(M2F+B2+B4+B5)'
    semantic_grids: list[np.ndarray | None] = [
        cv2.resize(am.astype(np.uint8, copy=False), ENV_CLOUD_GRID, interpolation=cv2.INTER_NEAREST)
        if am is not None
        else None
        for am in argmax_maps
    ]
    return final_lines, label, semantic_grids


def _run_night_lanes_staged(frames_night: list[np.ndarray], *, device: str) -> tuple[list[list[dict]], str]:
    """Run CLRerNet DLA-34 on night frames and release VRAM."""
    if not frames_night:
        return [], 'none'

    import torch
    import tools.run_clrernet_cpu as rc

    model, _ = rc.load_model(rc.WEIGHTS)
    model.eval()
    backend = 'cpu'
    if device == 'cuda' and torch.cuda.is_available():
        try:
            def _lane_nms_any_device(boxes, scores, overlap, top_k):
                dev = boxes.device
                keep, num, _ = rc.lane_nms(boxes.cpu(), scores.cpu(), overlap, top_k)
                return keep.to(dev), num, None

            if 'nms' in sys.modules:
                sys.modules['nms'].nms = _lane_nms_any_device
            for mname, mod in list(sys.modules.items()):
                if mname.endswith('clrernet_head') and hasattr(mod, 'nms'):
                    mod.nms = _lane_nms_any_device
            model.to('cuda').eval()
            backend = 'cuda'
        except RuntimeError:
            model.to('cpu').eval()
            _clear_cuda()

    out_lines: list[list[dict]] = []
    for fr in frames_night:
        oh, ow = fr.shape[:2]
        wimg = cv2.resize(fr, LANE_WORK_SIZE, interpolation=cv2.INTER_AREA) if (ow, oh) != LANE_WORK_SIZE else fr
        sx, sy = ow / float(LANE_WORK_SIZE[0]), oh / float(LANE_WORK_SIZE[1])
        if backend == 'cuda':
            try:
                test = model.bbox_head.test_cfg
                crop = round(wimg.shape[0] * test.cut_height / test.ori_img_h)
                resized = cv2.resize(wimg[crop:], (model.bbox_head.img_w, model.bbox_head.img_h))
                inp = torch.from_numpy(resized).permute(2, 0, 1).unsqueeze(0).to('cuda').float().div_(255)
                with torch.inference_mode(), torch.amp.autocast('cuda', enabled=True):
                    raw = model.bbox_head(model.neck(model.backbone(inp)))[-1]
                if isinstance(raw, dict):
                    raw = {k: (v.float() if torch.is_tensor(v) else v) for k, v in raw.items()}
                elif isinstance(raw, (list, tuple)):
                    raw = [v.float() if torch.is_tensor(v) else v for v in raw]
                raw_pts = rc.decoded_lines(model, raw, crop, wimg.shape)
            except RuntimeError:
                model.to('cpu').eval()
                backend = 'cpu'
                _clear_cuda()
                raw_pts = rc.predict(model, wimg)
        else:
            raw_pts = rc.predict(model, wimg)
        out_lines.append([
            {'points': [[round(float(x) * sx, 2), round(float(y) * sy, 2)] for x, y in pts], 'score': 1.0, 'source': 'clrernet_night'}
            for pts in raw_pts
        ])

    del model
    _clear_cuda()
    return out_lines, f'CLRerNet-DLA34({backend})'


def _run_stage3_depth_and_project(
    frames: list[np.ndarray],
    all_dets: list[list[dict]],
    all_lanes_2d: list[list[list]],
    projector: MonocularGroundProjector,
    *,
    semantic_grids: list[np.ndarray | None] | None = None,
    depth_backend: str = 'da2_metric_small',
    device: str,
) -> tuple[list[list[list[list[float]]]], list[bool], list[str], str, MonocularGroundProjector, dict]:
    """Auto-calibrate camera horizon/height from road+depth, run interval=1 depth, encode RGB-D env."""
    from src.models.metric_depth import create_depth_estimator

    use_fp16 = device == 'cuda'
    est = None
    depth_desc = 'IPM flat-ground fallback'
    try:
        est, active_name, _ = create_depth_estimator(depth_backend, device=device, use_fp16=use_fp16, allow_fallback=True)
        depth_desc = f'{active_name} ({est.device.type}, interval=1)'
    except Exception as exc:
        print(f'[WARN] Metric depth unavailable ({exc}); using IPM fallback.', flush=True)

    sem_list = semantic_grids if semantic_grids is not None else [None] * len(frames)
    calib_info = {
        'auto_calibrated': False,
        'horizon_ratio': projector.horizon_ratio,
        'camera_height_m': projector.camera_height_m,
        'r2': 0.0,
    }
    if est is not None and any(s is not None for s in sem_list):
        sem_idxs = [i for i, s in enumerate(sem_list) if s is not None]
        if len(sem_idxs) > 6:
            probe_idxs = [sem_idxs[int(round(k * (len(sem_idxs) - 1) / 5.0))] for k in range(6)]
        else:
            probe_idxs = sem_idxs
        probe_depths: list[np.ndarray | None] = []
        probe_sems: list[np.ndarray | None] = []
        for pi in probe_idxs:
            try:
                pd = est.infer_depth_meters(frames[pi])
            except RuntimeError:
                est.to_cpu_fallback()
                pd = est.infer_depth_meters(frames[pi])
            probe_depths.append(pd)
            probe_sems.append(sem_list[pi])
        if hasattr(est, 'reset_state'):
            est.reset_state()
        h0, cam_h, r2 = calibrate_camera_from_road_depth(
            probe_depths,
            probe_sems,
            projector.img_w,
            projector.img_h,
            fov_deg=projector.fov_deg,
            default_horizon=projector.horizon_ratio,
            default_cam_h=projector.camera_height_m,
        )
        applied = (h0 != projector.horizon_ratio or cam_h != projector.camera_height_m) and r2 >= 0.90
        calib_info = {
            'auto_calibrated': bool(applied),
            'horizon_ratio': h0,
            'camera_height_m': cam_h,
            'r2': r2,
            'probe_frames': len(probe_idxs),
        }
        if applied:
            projector = MonocularGroundProjector(
                projector.img_w,
                projector.img_h,
                fov_deg=projector.fov_deg,
                camera_height_m=cam_h,
                horizon_ratio=h0,
            )
            print(f'[Stage 3/5] Auto-calibrated camera: horizon={h0:.4f}, cam_h={cam_h:.2f}m (R2={r2:.4f}, n={len(probe_idxs)})', flush=True)
        else:
            print(f'[Stage 3/5] Kept default camera: horizon={projector.horizon_ratio:.4f}, cam_h={projector.camera_height_m:.2f}m (R2={r2:.4f})', flush=True)

    all_raw_lanes_3d: list[list[list[list[float]]]] = []
    depth_active_flags: list[bool] = []
    all_env_depth_b64: list[str] = []
    prev_luma = None
    for fr, dets, lanes_2d, sem in zip(frames, all_dets, all_lanes_2d, sem_list):
        mean_luma = float(fr[::8, ::8].mean())
        if est is not None and prev_luma is not None and abs(mean_luma - prev_luma) > 25.0 and hasattr(est, 'reset_state'):
            est.reset_state()
        prev_luma = mean_luma

        dmap = None
        if est is not None:
            try:
                dmap = est.infer_depth_meters(fr)
            except RuntimeError:
                est.to_cpu_fallback()
                dmap = est.infer_depth_meters(fr)
        depth_active_flags.append(dmap is not None)
        all_env_depth_b64.append(
            encode_env_depth_png_b64(dmap, dets, projector, semantic_grid=sem, filter_edges=True)
        )

        for d in dets:
            z_clamp = compute_clamped_box_depth(d['bbox_xyxy'], dmap, projector)
            if z_clamp is not None:
                d['depth_m_clamped'] = z_clamp

        segs_3d: list[list[list[float]]] = []
        for pts in lanes_2d:
            segs_3d.extend(projector.project_lane(pts, depth_map=dmap))
        all_raw_lanes_3d.append(segs_3d)

    if est is not None:
        del est
        _clear_cuda()
    return all_raw_lanes_3d, depth_active_flags, all_env_depth_b64, depth_desc, projector, calib_info


# ---------------------------------------------------------------------------
# Mode 1: champion_offline
# ---------------------------------------------------------------------------

def run_champion_offline(
    video_path: Path,
    out_dir: Path,
    *,
    device: str = 'auto',
    conf: float = 0.18,
    max_frames: int | None = None,
    fuse_yolo11m: bool = False,
    depth_backend: str = 'da2_metric_small',
) -> dict:
    import torch

    if device == 'auto':
        device = 'cuda' if torch.cuda.is_available() else 'cpu'
    out_dir.mkdir(parents=True, exist_ok=True)
    _reset_peak_vram()
    t_start = time.perf_counter()

    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        raise ValueError(f'Cannot open video: {video_path}')
    fps = float(cap.get(cv2.CAP_PROP_FPS) or 15.0)
    if not np.isfinite(fps) or fps <= 0:
        fps = 15.0
    frames: list[np.ndarray] = []
    while True:
        if max_frames is not None and len(frames) >= max_frames:
            break
        ok, fr = cap.read()
        if not ok:
            break
        frames.append(fr)
    cap.release()
    if not frames:
        raise ValueError(f'No decodable frames in video: {video_path}')

    h, w = frames[0].shape[:2]
    n_frames = len(frames)
    lightings = [classify_lighting(fr) for fr in frames]
    day_idxs = [i for i, l in enumerate(lightings) if not l['is_night']]
    night_idxs = [i for i, l in enumerate(lightings) if l['is_night']]
    print(f'[INFO] Loaded {n_frames} frames ({w}x{h} @ {fps:.2f} FPS) | day={len(day_idxs)} night={len(night_idxs)}', flush=True)

    # Stage 1: 2D detection
    t1 = time.perf_counter()
    all_dets, obj_label, hood_dropped, night_dropped = _run_stage1_2d_detection(
        frames, lightings, device=device, conf=conf, fuse_yolo11m=fuse_yolo11m,
    )
    print(f'[Stage 1/5] 2D ({obj_label}) done in {time.perf_counter()-t1:.1f}s | hood_drop={hood_dropped} night_drop={night_dropped}', flush=True)

    # Stage 2: Day/night auto-routed lanes (+ Mapillary semantic grids for sky/road filtering & auto-calib)
    t2 = time.perf_counter()
    day_lines, day_label, day_sems = _run_day_lanes_staged([frames[i] for i in day_idxs], device=device)
    night_lines, night_label = _run_night_lanes_staged([frames[i] for i in night_idxs], device=device)
    all_lane_dicts: list[list[dict]] = [[] for _ in range(n_frames)]
    all_sem_grids: list[np.ndarray | None] = [None] * n_frames
    for k, idx in enumerate(day_idxs):
        all_lane_dicts[idx] = day_lines[k]
        all_sem_grids[idx] = day_sems[k]
    for k, idx in enumerate(night_idxs):
        all_lane_dicts[idx] = night_lines[k]
    all_lanes_2d = [[ln['points'] if isinstance(ln, dict) else ln for ln in lns] for lns in all_lane_dicts]
    lane_label = f'day={day_label} / night={night_label}'
    print(f'[Stage 2/5] Lanes ({lane_label}) done in {time.perf_counter()-t2:.1f}s', flush=True)

    # Stage 3: Auto-calib + per-frame depth (interval=1) + clamped box depth + lane 3D + semantic RGB-D PNG
    t3 = time.perf_counter()
    projector = MonocularGroundProjector(w, h)
    all_raw_lanes_3d, depth_active_flags, all_env_depth_b64, depth_label, projector, calib_info = _run_stage3_depth_and_project(
        frames,
        all_dets,
        all_lanes_2d,
        projector,
        semantic_grids=all_sem_grids,
        depth_backend=depth_backend,
        device=device,
    )
    print(f'[Stage 3/5] Depth ({depth_label}) done in {time.perf_counter()-t3:.1f}s', flush=True)

    # Stage 4: Stabilized 3D tracking, lane smoothing, CIPV
    t4 = time.perf_counter()
    tracker = StabilizedBEVTracker(min_hits=2, day_coast_frames=3, night_coast_frames=1, max_abs_yaw=0.28)
    lane_smoother = LaneTemporalSmoother(enabled=True, coast_frames=3)
    cipv_estimator = CIPVRiskEstimator(fps=fps)
    prev_path = None
    prev_gray = None
    prev_is_night = None

    video_p = out_dir / 'annotated.mp4'
    html_p = out_dir / 'reality_view_fsd_v15.html'
    summary_p = out_dir / 'summary.json'
    writer = cv2.VideoWriter(str(video_p), cv2.VideoWriter_fourcc(*'mp4v'), fps, (w, h))
    if not writer.isOpened():
        raise OSError(f'Cannot create output video: {video_p}')

    replay_frames = []
    seen = Counter({c: 0 for c in CLASSES})
    night_seen = Counter({c: 0 for c in CLASSES})
    lane_total = 0
    cipv_frames = caution_frames = warning_frames = 0
    scene_resets = 0
    proc_fps = round(n_frames / max(1e-6, time.perf_counter() - t_start), 2)

    try:
        for idx in range(n_frames):
            fr = frames[idx]
            light = lightings[idx]
            is_night = bool(light['is_night'])
            cur_gray = cv2.cvtColor(fr, cv2.COLOR_BGR2GRAY)
            if is_hard_scene_cut(prev_gray, cur_gray, prev_is_night, is_night):
                tracker.reset()
                lane_smoother.reset()
                cipv_estimator = CIPVRiskEstimator(fps=fps)
                prev_path = None
                scene_resets += 1
            prev_gray = cur_gray
            prev_is_night = is_night

            objs_2d = all_dets[idx]
            objs_3d = tracker.update(objs_2d, projector, depth_map=None, is_night=is_night)
            lanes_2d = list(all_lanes_2d[idx])
            lanes_3d = lane_smoother.update(all_raw_lanes_3d[idx], lanes_2d=lanes_2d)
            if lane_smoother.last_coasted_lanes_2d:
                lanes_2d.extend(lane_smoother.last_coasted_lanes_2d)
            ego_path = estimate_ego_path(lanes_3d, prev_path)
            prev_path = ego_path
            cipv, track_risks = cipv_estimator.update(idx, objs_3d, ego_path)

            if cipv.get('has_cipv'):
                cipv_frames += 1
                if cipv.get('risk_level') == 'caution':
                    caution_frames += 1
                elif cipv.get('risk_level') == 'warning':
                    warning_frames += 1

            for obj in objs_2d:
                tid = obj.get('track_id')
                tr_info = track_risks.get(tid) if tid is not None else None
                if tr_info is not None:
                    obj['is_cipv'] = bool(tr_info['is_cipv'])
                    obj['distance_m'] = tr_info['distance_m']
                    obj['rel_speed_mps'] = tr_info['rel_speed_mps']
                    obj['ttc_s'] = tr_info['ttc_s']
                    obj['risk_level'] = tr_info['risk_level']
                else:
                    obj['is_cipv'] = False
                    obj['distance_m'] = None
                    obj['rel_speed_mps'] = None
                    obj['ttc_s'] = None
                    obj['risk_level'] = 'safe'

            confirmed_ids = {int(row[7]) for row in objs_3d}
            vis_2d = [o for o in objs_2d if o.get('track_id') in confirmed_ids]
            fcounts = Counter(CLASSES[int(row[0])] for row in objs_3d)
            seen.update(fcounts)
            if is_night:
                night_seen.update(fcounts)
            lane_total += len(lanes_2d)

            ann = draw_annotated_frame(
                fr, vis_2d, lanes_2d, light, proc_fps, 'high_quality',
                detector_label=obj_label,
                depth_active=depth_active_flags[idx],
                cipv=cipv,
            )
            writer.write(ann)
            pip_w = min(640, w)
            pip_h = max(1, int(round(h * pip_w / w)))
            pip = cv2.resize(ann, (pip_w, pip_h), interpolation=cv2.INTER_AREA) if pip_w != w else ann
            ok_jpg, buf = cv2.imencode('.jpg', pip, [int(cv2.IMWRITE_JPEG_QUALITY), 75])
            jpg_b64 = base64.b64encode(buf).decode('ascii') if ok_jpg else ''
            env_rgb_b64 = encode_env_rgb_jpg_b64(fr, grid_size=ENV_CLOUD_GRID, quality=78)
            replay_frames.append({
                'id': f'{idx:06d}',
                'raw': idx,
                'objects': objs_3d,
                'lanes': lanes_3d,
                'ego_path': ego_path,
                'cipv': cipv,
                'lighting': light,
                'route': 'clrernet' if is_night else 'stage10_adaptive',
                'depth_active': depth_active_flags[idx],
                'counts': {c: int(fcounts.get(c, 0)) for c in CLASSES},
                'image': jpg_b64,
                'env_depth_b64': all_env_depth_b64[idx],
                'env_rgb_b64': env_rgb_b64,
                'env_grid': [ENV_CLOUD_GRID[0], ENV_CLOUD_GRID[1]],
                'z_range': [ENV_DEPTH_RANGE[0], ENV_DEPTH_RANGE[1]],
            })
    finally:
        writer.release()

    elapsed_s = round(time.perf_counter() - t_start, 2)
    peak_vram = _peak_vram_mb()
    summary = {
        'mode': 'champion_offline',
        'input_file': video_path.name,
        'frames': n_frames,
        'day_frames': len(day_idxs),
        'night_frames': len(night_idxs),
        'output_size': [w, h],
        'playback_fps': round(fps, 3),
        'elapsed_s': elapsed_s,
        'peak_vram_mb': peak_vram,
        'ego_hood_filtered': int(hood_dropped),
        'night_glare_filtered': int(night_dropped),
        'scene_resets': int(scene_resets),
        'cipv_frames': int(cipv_frames),
        'caution_frames': int(caution_frames),
        'warning_frames': int(warning_frames),
        'class_counts': {c: int(seen.get(c, 0)) for c in CLASSES},
        'night_class_counts': {c: int(night_seen.get(c, 0)) for c in CLASSES},
        'lane_segments': int(lane_total),
        'camera_auto_calib': calib_info,
        'env_cloud_grid': [ENV_CLOUD_GRID[0], ENV_CLOUD_GRID[1]],
        'env_z_range': [ENV_DEPTH_RANGE[0], ENV_DEPTH_RANGE[1]],
        'model_info': {
            'mode': 'champion_offline',
            'object_model': obj_label,
            'lane_model': lane_label,
            'depth_model': depth_label,
            'depth_interval': 1,
            'min_hits': 2,
            'day_coast_frames': 3,
            'night_coast_frames': 1,
            'yaw_clamp_rad': 0.28,
            'device': device,
        },
        'files': {
            'reality_view_html': html_p.name,
            'annotated_mp4': video_p.name,
            'summary_json': summary_p.name,
        },
    }
    summary_p.write_text(json.dumps(summary, ensure_ascii=False, indent=2) + '\n', encoding='utf-8')
    packet = {
        'drive': video_path.stem,
        'source': 'champion_offline',
        'mode': 'champion_offline',
        'model_info': summary['model_info'],
        'env_cam': {
            'fov_deg': projector.fov_deg,
            'cam_h': projector.camera_height_m,
            'horizon': projector.horizon_ratio,
            'aspect': round(w / max(1, h), 4),
        },
        'fps': round(fps, 2),
        'frames': replay_frames,
    }
    html_p.write_text(render_reality_view_html(packet), encoding='utf-8')
    print(f'[Stage 5/5] Exported {html_p} ({html_p.stat().st_size:,} bytes) | peak_vram={peak_vram} MB | elapsed={elapsed_s}s', flush=True)
    return summary


# ---------------------------------------------------------------------------
# Mode 2: kitti_lidar_champion (strictly read-only locked 4-Arch Val cache)
# ---------------------------------------------------------------------------

def run_kitti_lidar_champion(
    out_dir: Path,
    *,
    seq_spec: str | None = None,
    min_frames: int = 30,
    max_frames: int = 60,
    score_thr: float = 0.50,
    device: str = 'auto',
) -> dict:
    import torch

    if device == 'auto':
        device = 'cuda' if torch.cuda.is_available() else 'cpu'
    out_dir.mkdir(parents=True, exist_ok=True)
    t_start = time.perf_counter()

    if not KITTI_VAL_PKL_4ARCH.is_file():
        raise FileNotFoundError(f'Missing locked 4-Arch Val predictions: {KITTI_VAL_PKL_4ARCH}')

    predictions = pickle.loads(KITTI_VAL_PKL_4ARCH.read_bytes())
    infos = pickle.loads((KITTI_DATA / 'kitti_infos_val.pkl').read_bytes())
    ids = (KITTI_DATA / 'ImageSets/val.txt').read_text().split()
    if ids != [r['frame_id'] for r in predictions] or ids != [r['point_cloud']['lidar_idx'] for r in infos]:
        raise ValueError('Saved 4-Arch predictions and KITTI Val infos differ')
    by_id = dict(zip(ids, zip(predictions, infos, strict=True), strict=True))

    drive_rows: dict[str, list[tuple[int, str]]] = {}
    with KITTI_MAPPING_CSV.open(encoding='utf-8') as stream:
        for row in csv.DictReader(stream):
            fid = row['object_id']
            if fid in by_id:
                drive_rows.setdefault(row['drive'], []).append((int(row['raw_frame']), fid))

    runs: dict[str, list[list[tuple[int, str]]]] = {}
    for drive, items in drive_rows.items():
        cur_runs: list[list[tuple[int, str]]] = []
        for raw, fid in sorted(items):
            if not cur_runs or raw != cur_runs[-1][-1][0] + 1:
                cur_runs.append([])
            cur_runs[-1].append((raw, fid))
        runs[drive] = cur_runs

    drive, sequence = select_best_kitti_window(
        runs, by_id, seq_spec=seq_spec, min_frames=min_frames, max_frames=max_frames, score_thr=score_thr,
    )
    print(f'[INFO] Selected KITTI Val sequence: {drive} ({len(sequence)} frames, raw {sequence[0][0]}..{sequence[-1][0]})', flush=True)

    # Load images + map LiDAR 3D boxes
    raw_imgs: list[np.ndarray] = []
    calibs: list[dict] = []
    raw_objs_per_frame: list[list[list[float]]] = []
    kept_boxes_per_frame: list[list[list[float]]] = []
    for raw_idx, fid in sequence:
        pred, info = by_id[fid]
        img = cv2.imread(str(KITTI_DATA / 'training/image_2' / f'{fid}.png'))
        if img is None:
            raise FileNotFoundError(f'Missing KITTI image for {fid}')
        raw_imgs.append(img)
        calibs.append(info['calib'])
        objs = []
        boxes_kept = []
        for tid_tmp, (lbl, sc, box) in enumerate(zip(pred['name'], pred['score'], pred['boxes_lidar'])):
            if float(sc) < score_thr:
                continue
            mapped = map_kitti_box_to_replay(lbl, float(sc), box, tid_tmp + 1)
            if mapped is not None:
                objs.append(mapped)
                boxes_kept.append([float(v) for v in box[:7]])
        raw_objs_per_frame.append(objs)
        kept_boxes_per_frame.append(boxes_kept)

    tracked_objs_per_frame = assign_simple_lidar_track_ids(raw_objs_per_frame, max_dist_m=4.0)

    # Stage: daytime lane detection (Stage 10 with Stage 9 fallback)
    lane_dicts, lane_label, _ = _run_day_lanes_staged(raw_imgs, device=device)

    from tools.build_reality_view import project_lanes

    lane_smoother = LaneTemporalSmoother(enabled=True, coast_frames=3)
    cipv_estimator = CIPVRiskEstimator(fps=10.0)
    prev_path = None
    replay_frames = []
    seen = Counter({c: 0 for c in CLASSES})
    cipv_frames = 0
    lidar_counts: list[int] = []
    for idx, ((raw_idx, fid), img, calib, objs, boxes_kept, lns) in enumerate(
        zip(sequence, raw_imgs, calibs, tracked_objs_per_frame, kept_boxes_per_frame, lane_dicts)
    ):
        h, w = img.shape[:2]
        lanes_raw = project_lanes(lns, calib, np.array([1.0, 1.0]))
        lanes_3d = lane_smoother.update(lanes_raw)
        ego_path = estimate_ego_path(lanes_3d, prev_path)
        prev_path = ego_path
        cipv, _ = cipv_estimator.update(idx, objs, ego_path)
        if cipv.get('has_cipv'):
            cipv_frames += 1

        fcounts = Counter(CLASSES[int(row[0])] for row in objs)
        seen.update(fcounts)
        light = classify_lighting(img)
        cipv_tid = cipv.get('track_id') if cipv.get('has_cipv') else None
        pip_canvas, _ = draw_kitti_3d_boxes_and_lanes(
            img,
            boxes_kept,
            objs,
            calib,
            lanes_2d=lns,
            cipv_track_id=cipv_tid,
        )
        pip_w = min(960, w)
        preview = cv2.resize(pip_canvas, (pip_w, round(h * pip_w / w)), interpolation=cv2.INTER_AREA)
        ok, jpeg = cv2.imencode('.jpg', preview, [cv2.IMWRITE_JPEG_QUALITY, 84])
        bin_path = KITTI_DATA / 'training/velodyne' / f'{fid}.bin'
        lidar_b64, lidar_rgb_b64, n_lidar_pts = encode_kitti_lidar_colored_b64(
            bin_path,
            max_points=6000,
            voxel_m=0.18,
            ground_voxel_m=0.55,
            max_ground_points=1200,
            scale=100.0,
            seed=idx,
            calib=calib,
            image_bgr=img,
            boxes_lidar=boxes_kept,
        )
        lidar_counts.append(n_lidar_pts)
        replay_frames.append({
            'id': fid,
            'raw': raw_idx,
            'objects': objs,
            'lanes': lanes_3d,
            'ego_path': ego_path,
            'cipv': cipv,
            'lighting': light,
            'route': 'stage10_kitti',
            'depth_active': True,
            'counts': {c: int(fcounts.get(c, 0)) for c in CLASSES},
            'image': base64.b64encode(jpeg).decode('ascii') if ok else '',
            'lidar_pts_b64': lidar_b64,
            'lidar_rgb_b64': lidar_rgb_b64,
            'lidar_scale': 100.0,
        })

    html_p = out_dir / 'reality_view_fsd_v15.html'
    summary_p = out_dir / 'summary.json'
    model_info = {
        'mode': 'kitti_lidar_champion',
        'object_model': '4-Arch 12-Way LiDAR 3D WBF (locked Val cache, read-only)',
        'lane_model': lane_label,
        'depth_model': 'LiDAR 3D Ground Truth Geometry',
        'score_thr': score_thr,
        'device': device,
    }
    packet = {
        'drive': f'{drive} ({sequence[0][0]}-{sequence[-1][0]})',
        'source': 'kitti_lidar_champion',
        'mode': 'kitti_lidar_champion',
        'model_info': model_info,
        'fps': 10,
        'frames': replay_frames,
    }
    html_p.write_text(render_reality_view_html(packet), encoding='utf-8')
    summary = {
        'mode': 'kitti_lidar_champion',
        'drive': drive,
        'raw_range': [sequence[0][0], sequence[-1][0]],
        'frames': len(replay_frames),
        'class_counts': {c: int(seen.get(c, 0)) for c in CLASSES},
        'frames_with_lanes': sum(bool(f['lanes']) for f in replay_frames),
        'cipv_frames': cipv_frames,
        'avg_lidar_points': round(sum(lidar_counts) / max(1, len(lidar_counts)), 1),
        'elapsed_s': round(time.perf_counter() - t_start, 2),
        'model_info': model_info,
        'predictions_source': os.path.relpath(KITTI_VAL_PKL_4ARCH, ASSET_ROOT).replace('\\', '/'),
        'files': {'reality_view_html': html_p.name, 'summary_json': summary_p.name},
    }
    summary_p.write_text(json.dumps(summary, ensure_ascii=False, indent=2) + '\n', encoding='utf-8')
    print(f'[DONE] Exported {html_p} ({html_p.stat().st_size:,} bytes) | counts={summary["class_counts"]}', flush=True)
    return summary


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--mode', required=True, choices=('champion_offline', 'kitti_lidar_champion'))
    ap.add_argument('--video', type=Path, default=None, help='Input MP4 path (champion_offline)')
    ap.add_argument('--out', type=Path, required=True, help='Output directory')
    ap.add_argument('--device', default='auto', choices=('auto', 'cuda', 'cpu'))
    ap.add_argument('--conf', type=float, default=0.18)
    ap.add_argument('--max-frames', type=int, default=None)
    ap.add_argument('--fuse-yolo11m', action='store_true', help='Fuse YOLO26m with YOLO11m via WBF')
    ap.add_argument('--depth-backend', default='da2_metric_small', choices=('da2_metric_small', 'mvda_small'))
    ap.add_argument('--seq', type=str, default=None, help='KITTI drive or drive:start:end (kitti_lidar_champion)')
    ap.add_argument('--min-frames', type=int, default=30)
    ap.add_argument('--max-kitti-frames', type=int, default=60)
    ap.add_argument('--score-thr', type=float, default=0.50)
    args = ap.parse_args()

    if args.mode == 'champion_offline':
        if args.video is None or not args.video.is_file():
            ap.error('--video must point to an existing file in champion_offline mode')
        run_champion_offline(
            args.video,
            args.out,
            device=args.device,
            conf=args.conf,
            max_frames=args.max_frames,
            fuse_yolo11m=args.fuse_yolo11m,
            depth_backend=args.depth_backend,
        )
    else:
        run_kitti_lidar_champion(
            args.out,
            seq_spec=args.seq,
            min_frames=args.min_frames,
            max_frames=args.max_kitti_frames,
            score_thr=args.score_thr,
            device=args.device,
        )
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
