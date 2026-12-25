#!/usr/bin/env python3
"""Run locked 5-Arch 16-Way + RescueUnion 3D detection & AdaptiveLaneDetector on continuous KITTI Raw sequences.

Produces a complete demonstration bundle in `--out-dir`:
  - annotated.mp4       (10 Hz continuous 3D cuboid wireframe + glowing lane lines + CIPV/TTC HUD)
  - preview_frames.jpg  (3x2 keyframe montage across the sequence)
  - reality_view.html   (standalone offline Three.js Tesla FSD 3D Reality View with 64E-LiDAR 3D boxes)
  - frames.jsonl        (per-frame 3D boxes, track IDs, lanes, CIPV/TTC telemetry)
  - summary.json        (sequence stats, split-overlap audit, latency & peak VRAM)
"""
from __future__ import annotations

import argparse
import base64
from collections import Counter
import copy
import csv
import hashlib
import json
import math
import os
import pickle
import sys
import time
from pathlib import Path

import cv2
import numpy as np
from scipy.optimize import linear_sum_assignment
import yaml

ROOT = Path(__file__).resolve().parents[1]
for _p in (ROOT, ROOT / 'tools', ROOT / 'external/OpenPCDet'):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

from src.models.coco_road_adapter import COCO_ROAD_IDS, map_coco_to_song_classes
from src.models.lane_adaptive import classify_lighting
from src.models.monocular_3d_lift import (
    CIPVRiskEstimator,
    CLASSES,
    LaneTemporalSmoother,
    estimate_ego_path,
)
from src.models.video_perception_engine import (
    BOX_COLORS,
    RISK_COLORS_BGR,
    place_label_box,
    render_reality_view_html,
    resolve_yolo26_weights,
)
from tools.export_champion_demo import (
    _run_day_lanes_staged,
    draw_kitti_3d_boxes_and_lanes,
    encode_kitti_lidar_colored_b64,
)

LOCK_YAML = ROOT / 'configs/ensemble_5arch_16way_lock.yaml'
SEG_WEIGHTS = ROOT / 'outputs/three_class/upgrade_v2/weights/yolov8s-seg.pt'
YOLO11M_W = ROOT / 'outputs/three_class/yolo/yolo11m_3class_1280_amp_seed666/weights/best.pt'
YOLOV8S_W = ROOT / 'outputs/three_class/yolo/yolov8s_3class_1024_amp_seed666/weights/best.pt'
REFINER_DIR = ROOT / 'outputs/three_class/upgrade_v2/ensemble_4arch_12way_cp70_cp60_perclass_route'
FRAME_MAPPING_CSV = ROOT / 'outputs/sequence_audit/current_split/frame_mapping.csv'
GROUND_Z = -1.73

# Val F1-optimal Stage 1 thresholds (Car F1=0.9419 @ 0.95, Cyc F1=0.8816 @ 0.90) + Val-locked Ped threshold (1.125)
DISPLAY_THRESHOLDS = {
    'Car': 0.95,
    'Pedestrian': 1.125,
    'Cyclist': 0.90,
}

# 6 checkpoints grouped cleanly -> produces the exact 16-Way pass order in configs/ensemble_5arch_16way_lock.yaml
MODEL_GROUPS_16WAY = (
    (
        'vrcnn',
        'configs/painted_voxel_rcnn_3class_u1.yaml',
        'outputs/three_class/upgrade_v2/painted_voxel_rcnn_u1_seed666/ckpt/checkpoint_epoch_80.pth',
        False,
        (
            ('vrcnn_orig', False, 1.0),
            ('vrcnn_flip_x', True, 1.0),
            ('vrcnn_s095', False, 0.95),
            ('vrcnn_s105', False, 1.05),
        ),
    ),
    (
        'pvrcnn',
        'configs/painted_pv_rcnn_3class_u1.yaml',
        'outputs/three_class/upgrade_v2/painted_pv_rcnn_u1_seed666/ckpt/checkpoint_epoch_80.pth',
        False,
        (
            ('pvrcnn_orig', False, 1.0),
            ('pvrcnn_flip_x', True, 1.0),
            ('pvrcnn_s095', False, 0.95),
            ('pvrcnn_s105', False, 1.05),
        ),
    ),
    (
        'pp',
        'configs/planb_pointpillar_012.yaml',
        'outputs/three_class/upgrade_v2/u1_pointpainting_pp012_bs2_amp_seed666/ckpt/checkpoint_epoch_80.pth',
        True,
        (
            ('pp_orig', False, 1.0),
            ('pp_flip_x', True, 1.0),
        ),
    ),
    (
        'cp70',
        'configs/painted_centerpoint_3class_u1.yaml',
        'outputs/three_class/upgrade_v2/painted_centerpoint_u1_seed666/ckpt/best_val.pth',
        True,
        (('cp70_orig', False, 1.0),),
    ),
    (
        'cp60',
        'configs/painted_centerpoint_3class_u1.yaml',
        'outputs/three_class/upgrade_v2/painted_centerpoint_u1_seed666/ckpt/checkpoint_epoch_60.pth',
        True,
        (('cp60_orig', False, 1.0),),
    ),
    (
        'parta2',
        'configs/painted_parta2_free_3class_u1.yaml',
        'outputs/three_class/upgrade_v2/painted_parta2_free_u1_seed666/ckpt/best_val.pth',
        False,
        (
            ('ep80_orig', False, 1.0),
            ('ep80_flip_x', True, 1.0),
            ('ep80_s095', False, 0.95),
            ('ep80_s105', False, 1.05),
        ),
    ),
)

ORDERED_16_PASS_NAMES = [p[0] for grp in MODEL_GROUPS_16WAY for p in grp[4]]


def _parse_kv_floats(path: Path) -> dict[str, np.ndarray]:
    out: dict[str, np.ndarray] = {}
    for raw_line in path.read_text(encoding='utf-8').splitlines():
        if ':' not in raw_line:
            continue
        k, val = raw_line.split(':', 1)
        k = k.strip()
        if k in ('calib_time',):
            continue
        parts = val.strip().split()
        try:
            out[k] = np.asarray([float(x) for x in parts], dtype=np.float64)
        except ValueError:
            continue
    return out


def convert_kitti_raw_calib(
    cam_to_cam_path: Path,
    velo_to_cam_path: Path,
    imu_to_velo_path: Path | None = None,
) -> str:
    """Convert KITTI Raw calib_{cam_to_cam,velo_to_cam,imu_to_velo}.txt into KITTI Object calib.txt format."""
    c2c = _parse_kv_floats(cam_to_cam_path)
    v2c = _parse_kv_floats(velo_to_cam_path)
    tr_v2c = np.hstack((v2c['R'].reshape(3, 3), v2c['T'].reshape(3, 1))).reshape(-1)
    if imu_to_velo_path is not None and imu_to_velo_path.is_file():
        i2v = _parse_kv_floats(imu_to_velo_path)
        tr_i2v = np.hstack((i2v['R'].reshape(3, 3), i2v['T'].reshape(3, 1))).reshape(-1)
    else:
        tr_i2v = np.eye(3, 4, dtype=np.float64).reshape(-1)

    def _fmt(tag: str, arr: np.ndarray) -> str:
        vals = ' '.join(f'{float(x):.12e}' for x in arr)
        return f'{tag}: {vals}'

    lines = [
        _fmt('P0', c2c['P_rect_00']),
        _fmt('P1', c2c['P_rect_01']),
        _fmt('P2', c2c['P_rect_02']),
        _fmt('P3', c2c['P_rect_03']),
        _fmt('R0_rect', c2c['R_rect_00']),
        _fmt('Tr_velo_to_cam', tr_v2c),
        _fmt('Tr_imu_to_velo', tr_i2v),
    ]
    return '\n'.join(lines) + '\n'


def wrap_angle_pi(a: float) -> float:
    return float((a + math.pi) % (2.0 * math.pi) - math.pi)


def lerp_angle_pi(a: float, b: float, t: float) -> float:
    return wrap_angle_pi(a + wrap_angle_pi(b - a) * float(t))


def project_3d_box_corners_to_image(
    box_lidar: np.ndarray,
    calib,
    img_w: int,
    img_h: int,
) -> np.ndarray | None:
    """Project one LiDAR 3D box [x, y, z, dx(l), dy(w), dz(h), yaw] to 8x2 image coordinates.

    Corner ordering:
      0..3: bottom face (front-right, front-left, rear-left, rear-right)
      4..7: top face    (front-right, front-left, rear-left, rear-right)
    Returns None if any corner lies behind the camera plane (z_rect <= 0.25m) or box is completely off-screen.
    """
    cx, cy, cz, dx, dy, dz, yaw = [float(v) for v in box_lidar[:7]]
    hx, hy, hz = 0.5 * dx, 0.5 * dy, 0.5 * dz
    local = np.array([
        [+hx, -hy, -hz],
        [+hx, +hy, -hz],
        [-hx, +hy, -hz],
        [-hx, -hy, -hz],
        [+hx, -hy, +hz],
        [+hx, +hy, +hz],
        [-hx, +hy, +hz],
        [-hx, -hy, +hz],
    ], dtype=np.float64)
    c, s = math.cos(yaw), math.sin(yaw)
    rot = np.array([[c, -s, 0.0], [s, c, 0.0], [0.0, 0.0, 1.0]], dtype=np.float64)
    pts_lidar = local @ rot.T + np.array([cx, cy, cz], dtype=np.float64)
    pts_img, pts_depth = calib.lidar_to_img(pts_lidar.astype(np.float32))
    if np.any(pts_depth <= 0.25):
        return None
    if (
        np.all(pts_img[:, 0] < 0)
        or np.all(pts_img[:, 0] >= img_w)
        or np.all(pts_img[:, 1] < 0)
        or np.all(pts_img[:, 1] >= img_h)
    ):
        return None
    return pts_img.astype(np.float64)


class Lidar3DBEVTracker:
    """Class-aware Hungarian 3D BEV tracker preserving full [-pi, pi] LiDAR heading."""

    def __init__(
        self,
        *,
        max_dist_m: float = 3.8,
        coast_frames: int = 2,
        pos_alpha: float = 0.68,
        size_alpha: float = 0.35,
        yaw_alpha: float = 0.55,
        max_tracks: int = 128,
    ):
        self.max_dist_m = float(max_dist_m)
        self.coast_frames = int(coast_frames)
        self.pos_alpha = float(pos_alpha)
        self.size_alpha = float(size_alpha)
        self.yaw_alpha = float(yaw_alpha)
        self.max_tracks = int(max_tracks)
        self._next_id = 1
        self._tracks: dict[int, dict] = {}

    def update(self, dets: list[dict]) -> tuple[list[dict], list[list[float]]]:
        """Update tracks with frame detections.

        Each input det dict has:
          class, score, box_lidar [x_fwd, y_left, z_up, l, w, h, yaw_lidar], bbox_2d [x1,y1,x2,y2]
        Returns:
          (tracked_dets_for_2d, reality_view_objects_3d)
        where each reality_view row is:
          [cat_idx, x_rv(-y_left), z_rv(x_fwd), w, l, h, yaw_rv(-yaw_lidar), track_id, conf]
        """
        for tr in self._tracks.values():
            damp = 0.75 if tr['age'] > 0 else 0.90
            tr['vx'] *= damp
            tr['vz'] *= damp
            tr['pred_x'] = tr['x'] + tr['vx']
            tr['pred_z'] = tr['z'] + tr['vz']

        tids = list(self._tracks.keys())
        matched_t, matched_d = set(), set()
        if tids and dets:
            big = 1e6
            cost = np.full((len(tids), len(dets)), big, dtype=np.float64)
            for ti, tid in enumerate(tids):
                tr = self._tracks[tid]
                for di, d in enumerate(dets):
                    if tr['class'] != d['class']:
                        continue
                    bx = d['box_lidar']
                    x_rv, z_rv = -float(bx[1]), float(bx[0])
                    dist = math.hypot(tr['pred_x'] - x_rv, tr['pred_z'] - z_rv)
                    gate = self.max_dist_m if d['class'] == 'Car' else 2.2
                    if dist <= gate:
                        cost[ti, di] = dist
            ri, ci = linear_sum_assignment(cost)
            for r, c in zip(ri, ci):
                if cost[r, c] < 1e5:
                    tid = tids[r]
                    matched_t.add(tid)
                    matched_d.add(int(c))
                    self._apply_match(tid, dets[int(c)])

        for di, d in enumerate(dets):
            if di in matched_d:
                continue
            bx = d['box_lidar']
            tid = self._next_id
            self._next_id += 1
            x_rv, z_rv = -float(bx[1]), float(bx[0])
            yaw_rv = wrap_angle_pi(-float(bx[6]))
            self._tracks[tid] = {
                'tid': tid,
                'class': d['class'],
                'cat': CLASSES.index(d['class']),
                'x': x_rv,
                'z': z_rv,
                'z_lidar': float(bx[2]),
                'vx': 0.0,
                'vz': 0.0,
                'l': float(bx[3]),
                'w': float(bx[4]),
                'h': float(bx[5]),
                'yaw_rv': yaw_rv,
                'score': float(d['score']),
                'bbox_2d': list(d['bbox_2d']),
                'hits': 1,
                'age': 0,
                'coasted': False,
            }
            d['track_id'] = tid

        expired = []
        for tid, tr in self._tracks.items():
            if tid in matched_t or (tr['hits'] == 1 and tr['age'] == 0 and any(d.get('track_id') == tid for d in dets)):
                continue
            tr['age'] += 1
            if tr['hits'] >= 2 and tr['age'] <= self.coast_frames and 1.5 <= tr['pred_z'] <= 72.0:
                tr['x'] = tr['pred_x']
                tr['z'] = tr['pred_z']
                tr['coasted'] = True
                tr['score'] *= 0.85
            else:
                expired.append(tid)
        for tid in expired:
            self._tracks.pop(tid, None)

        if len(self._tracks) > self.max_tracks:
            by_staleness = sorted(self._tracks.values(), key=lambda t: (-t['age'], t['score']))
            for tr in by_staleness[: len(self._tracks) - self.max_tracks]:
                self._tracks.pop(tr['tid'], None)

        out_dets, out_3d = [], []
        for tid, tr in sorted(self._tracks.items()):
            if tr['age'] > 0 and not tr['coasted']:
                continue
            box_lidar_smooth = np.array([
                tr['z'],
                -tr['x'],
                tr['z_lidar'],
                tr['l'],
                tr['w'],
                tr['h'],
                wrap_angle_pi(-tr['yaw_rv']),
            ], dtype=np.float32)
            out_dets.append({
                'track_id': tid,
                'class': tr['class'],
                'confidence': round(float(tr['score']), 3),
                'box_lidar': box_lidar_smooth,
                'bbox_xyxy': tr['bbox_2d'],
                'coasted': bool(tr['coasted']),
            })
            out_3d.append([
                int(tr['cat']),
                round(float(tr['x']), 4),
                round(float(tr['z']), 4),
                round(float(tr['w']), 4),
                round(float(tr['l']), 4),
                round(float(tr['h']), 4),
                round(float(tr['yaw_rv']), 4),
                int(tid),
                round(float(min(0.99, tr['score'] / 1.5)), 3),
            ])
        return out_dets, out_3d

    def _apply_match(self, tid: int, d: dict) -> None:
        tr = self._tracks[tid]
        bx = d['box_lidar']
        nx, nz = -float(bx[1]), float(bx[0])
        nyaw = wrap_angle_pi(-float(bx[6]))
        if tr['hits'] >= 3 and abs(wrap_angle_pi(nyaw - tr['yaw_rv'])) > 2.35:
            alt_yaw = wrap_angle_pi(nyaw + math.pi)
            if abs(wrap_angle_pi(alt_yaw - tr['yaw_rv'])) < 0.55 and math.hypot(tr['vx'], tr['vz']) > 0.25:
                vel_yaw = math.atan2(tr['vx'], tr['vz'])
                if abs(wrap_angle_pi(tr['yaw_rv'] - vel_yaw)) < 0.8:
                    nyaw = alt_yaw

        old_x, old_z = tr['x'], tr['z']
        tr['x'] = (1.0 - self.pos_alpha) * tr['x'] + self.pos_alpha * nx
        tr['z'] = (1.0 - self.pos_alpha) * tr['z'] + self.pos_alpha * nz
        tr['z_lidar'] = (1.0 - self.pos_alpha) * tr['z_lidar'] + self.pos_alpha * float(bx[2])
        tr['vx'] = 0.5 * tr['vx'] + 0.5 * max(-2.5, min(2.5, tr['x'] - old_x))
        tr['vz'] = 0.5 * tr['vz'] + 0.5 * max(-3.5, min(3.5, tr['z'] - old_z))
        tr['l'] = (1.0 - self.size_alpha) * tr['l'] + self.size_alpha * float(bx[3])
        tr['w'] = (1.0 - self.size_alpha) * tr['w'] + self.size_alpha * float(bx[4])
        tr['h'] = (1.0 - self.size_alpha) * tr['h'] + self.size_alpha * float(bx[5])
        tr['yaw_rv'] = lerp_angle_pi(tr['yaw_rv'], nyaw, self.yaw_alpha)
        tr['score'] = float(d['score'])
        tr['bbox_2d'] = list(d['bbox_2d'])
        tr['hits'] += 1
        tr['age'] = 0
        tr['coasted'] = False
        d['track_id'] = tid


def project_lanes_calibrated(
    lines: list[dict],
    calib,
    scale_xy: np.ndarray,
) -> tuple[list[list[list[float]]], list[list[list[float]]]]:
    """Intersect 2D lane polylines with the calibrated LiDAR ground plane (z = -1.73m)."""
    p2 = np.vstack((calib.P2, [0.0, 0.0, 0.0, 1.0]))
    r0 = np.eye(4, dtype=np.float64)
    r0[:3, :3] = calib.R0
    v2c = np.vstack((calib.V2C, [0.0, 0.0, 0.0, 1.0]))
    proj = (p2 @ r0 @ v2c)[:3]
    ground = proj[:, [0, 1, 3]].copy()
    ground[:, 2] += GROUND_Z * proj[:, 2]
    inv_g = np.linalg.inv(ground)

    segs_3d, src_2d = [], []
    for line in lines:
        pts_raw = line['points'] if isinstance(line, dict) else line
        if len(pts_raw) < 2:
            continue
        pts_full = (np.asarray(pts_raw, dtype=np.float64) * scale_xy).tolist()
        pixels = np.asarray(pts_full, dtype=np.float64)
        hom = (inv_g @ np.column_stack((pixels, np.ones(len(pixels)))).T).T
        seg = []
        for fwd, left, norm in hom:
            if norm > 1e-6:
                lat, dist = -left / norm, fwd / norm
                if 2.5 <= dist <= 58.0 and abs(lat) <= 14.0:
                    seg.append([round(float(lat), 3), round(float(dist), 3)])
                    continue
            if len(seg) >= 2:
                if seg[0][1] > seg[-1][1]:
                    seg.reverse()
                segs_3d.append(seg)
                src_2d.append([[round(p[0], 2), round(p[1], 2)] for p in pts_full])
            seg = []
        if len(seg) >= 2:
            if seg[0][1] > seg[-1][1]:
                seg.reverse()
            segs_3d.append(seg)
            src_2d.append([[round(p[0], 2), round(p[1], 2)] for p in pts_full])
    return segs_3d, src_2d


def draw_lidar_3d_frame(
    frame_bgr: np.ndarray,
    tracked_objs: list[dict],
    lanes_2d: list,
    calib,
    lighting: dict,
    drive_name: str,
    frame_idx: int,
    total_frames: int,
    cipv: dict | None,
) -> np.ndarray:
    """Render glowing lane markings + projected 8-corner 3D LiDAR cuboids + anti-overlap badges + CIPV HUD."""
    canvas = frame_bgr.copy()
    glow = frame_bgr.copy()
    h, w = canvas.shape[:2]

    for line in lanes_2d:
        pts_raw = line['points'] if isinstance(line, dict) else line
        if len(pts_raw) < 2:
            continue
        arr = np.rint(np.asarray(pts_raw, dtype=np.float32)).astype(np.int32)
        cv2.polylines(glow, [arr], False, (255, 224, 96), 7, cv2.LINE_AA)
        cv2.polylines(canvas, [arr], False, (255, 245, 195), 2, cv2.LINE_AA)
    cv2.addWeighted(glow, 0.35, canvas, 0.65, 0.0, canvas)

    hud1 = f"SONG 5-ARCH 16-WAY | 64E-LiDAR + RescueUnion | {drive_name} [{frame_idx + 1}/{total_frames}]"
    cipv_tid = cipv.get('track_id') if (cipv and cipv.get('has_cipv')) else None
    cipv_risk = cipv.get('risk_level', 'safe') if cipv else 'safe'
    hud2 = None
    if cipv_tid is not None:
        d_txt = f"{cipv['distance_m']:.1f}m"
        v_txt = f"{cipv['rel_speed_mps']:+.1f}m/s" if cipv.get('rel_speed_mps') is not None else '--'
        ttc_txt = f"{cipv['ttc_s']:.1f}s" if cipv.get('ttc_s') is not None else '--'
        hud2 = f"CIPV #{cipv_tid} {d_txt} | dv {v_txt} | TTC {ttc_txt} | {cipv_risk.upper()}"

    (w1, h1), _ = cv2.getTextSize(hud1, cv2.FONT_HERSHEY_SIMPLEX, 0.48, 1)
    box_w = w1
    box_h = 20 + h1
    if hud2:
        (w2, h2), _ = cv2.getTextSize(hud2, cv2.FONT_HERSHEY_SIMPLEX, 0.46, 1)
        box_w = max(box_w, w2)
        box_h += h2 + 8
    hud_rect = (10, 8, 22 + box_w, 8 + box_h)
    sub = canvas[hud_rect[1]:hud_rect[3], hud_rect[0]:hud_rect[2]]
    if sub.size:
        dark = np.zeros_like(sub)
        cv2.addWeighted(dark, 0.62, sub, 0.38, 0.0, sub)
    cv2.putText(canvas, hud1, (16, 14 + h1), cv2.FONT_HERSHEY_SIMPLEX, 0.48, (232, 244, 252), 1, cv2.LINE_AA)
    if hud2:
        rc = RISK_COLORS_BGR.get(cipv_risk, (160, 232, 110))
        cv2.putText(canvas, hud2, (16, 22 + h1 + h2), cv2.FONT_HERSHEY_SIMPLEX, 0.46, rc, 1, cv2.LINE_AA)

    occupied = [hud_rect]
    edges = (
        (0, 1), (1, 2), (2, 3), (3, 0),
        (4, 5), (5, 6), (6, 7), (7, 4),
        (0, 4), (1, 5), (2, 6), (3, 7),
    )

    ordered = sorted(tracked_objs, key=lambda o: float(o['box_lidar'][0]), reverse=True)
    label_queue = []
    for obj in ordered:
        cls_name = obj['class']
        is_cipv = obj.get('track_id') == cipv_tid and cipv_tid is not None
        color = RISK_COLORS_BGR.get(cipv_risk, (160, 232, 110)) if is_cipv else BOX_COLORS.get(cls_name, (220, 220, 220))
        thick = 2 if is_cipv else 1
        corners = project_3d_box_corners_to_image(obj['box_lidar'], calib, w, h)
        if corners is not None:
            pts_i = np.rint(corners).astype(np.int32)
            for a, b in edges:
                cv2.line(canvas, tuple(pts_i[a]), tuple(pts_i[b]), color, thick + (1 if a < 2 and b < 2 else 0), cv2.LINE_AA)
            if cls_name in ('Car', 'Cyclist'):
                cv2.line(canvas, tuple(pts_i[0]), tuple(pts_i[5]), color, 1, cv2.LINE_AA)
                cv2.line(canvas, tuple(pts_i[1]), tuple(pts_i[4]), color, 1, cv2.LINE_AA)
            ax1 = int(np.clip(pts_i[:, 0].min(), 2, w - 4))
            ay1 = int(np.clip(pts_i[:, 1].min(), 2, h - 4))
            ay2 = int(np.clip(pts_i[:, 1].max(), 2, h - 4))
        else:
            x1, y1, x2, y2 = [int(round(v)) for v in obj['bbox_xyxy']]
            cv2.rectangle(canvas, (x1, y1), (x2, y2), color, thick + 1, cv2.LINE_AA)
            ax1, ay1, ay2 = x1, y1, y2
        dist_m = float(math.hypot(float(obj['box_lidar'][0]), float(obj['box_lidar'][1])))
        prefix = 'CIPV ' if is_cipv else ''
        short_cls = {'Car': 'Car', 'Pedestrian': 'Ped', 'Cyclist': 'Cyc'}.get(cls_name, cls_name)
        txt = f"{prefix}{short_cls} #{obj['track_id']} {dist_m:.1f}m"
        label_queue.append((dist_m, ax1, ay1, ay2, txt, color))

    for _, ax1, ay1, ay2, txt, color in sorted(label_queue, key=lambda t: t[0]):
        (tw, th_t), _ = cv2.getTextSize(txt, cv2.FONT_HERSHEY_SIMPLEX, 0.42, 1)
        lx1, ly1, lx2, ly2 = place_label_box(ax1, ay1, ay2, tw + 8, th_t + 6, w, h, occupied)
        occupied.append((lx1, ly1, lx2, ly2))
        cv2.rectangle(canvas, (lx1, ly1), (lx2, ly2), color, -1)
        cv2.putText(canvas, txt, (lx1 + 4, ly2 - 4), cv2.FONT_HERSHEY_SIMPLEX, 0.42, (12, 16, 22), 1, cv2.LINE_AA)

    return canvas


def build_preview_montage(frames_bgr: list[np.ndarray], out_jpg: Path) -> None:
    if not frames_bgr:
        return
    idxs = np.linspace(0, len(frames_bgr) - 1, min(6, len(frames_bgr)), dtype=int).tolist()
    tiles = []
    for fi in idxs:
        im = frames_bgr[fi]
        th = int(round(im.shape[0] * 640 / im.shape[1]))
        tile = cv2.resize(im, (640, th), interpolation=cv2.INTER_AREA)
        tiles.append(tile)
    while len(tiles) < 6:
        tiles.append(np.zeros_like(tiles[0]))
    grid = np.vstack([
        np.hstack(tiles[:3]),
        np.hstack(tiles[3:6]),
    ])
    cv2.imwrite(str(out_jpg), grid, [int(cv2.IMWRITE_JPEG_QUALITY), 90])


def audit_split_overlap(drive_sync_name: str, selected_raw_indices: list[int]) -> dict:
    if not FRAME_MAPPING_CSV.is_file():
        return {'mapping_available': False}
    sel_set = set(selected_raw_indices)
    counts = Counter()
    with FRAME_MAPPING_CSV.open('r', encoding='utf-8') as f:
        for row in csv.DictReader(f):
            if row['drive'] == drive_sync_name and int(row['raw_frame']) in sel_set:
                counts[row['split']] += 1
    ov_total = sum(counts.values())
    return {
        'drive': drive_sync_name,
        'selected_frames': len(selected_raw_indices),
        'overlap_in_selected_window': {
            'train': int(counts.get('train', 0)),
            'val': int(counts.get('val', 0)),
            'holdout': int(counts.get('holdout', 0)),
            'unlabeled_never_seen': int(len(selected_raw_indices) - ov_total),
        },
        'zero_train_val_holdout_overlap': (ov_total == 0),
    }


def resolve_raw_drive_paths(raw_root: Path) -> tuple[Path, Path, str]:
    if (raw_root / 'image_02/data').is_dir() and (raw_root.parent / 'calib_cam_to_cam.txt').is_file():
        return raw_root.parent, raw_root, raw_root.name
    for c2c in raw_root.rglob('calib_cam_to_cam.txt'):
        date_dir = c2c.parent
        syncs = sorted(p for p in date_dir.iterdir() if p.is_dir() and (p / 'image_02/data').is_dir())
        if syncs:
            return date_dir, syncs[0], syncs[0].name
    raise FileNotFoundError(f'Could not locate KITTI Raw calib_cam_to_cam.txt + *_sync/image_02/data under {raw_root}')


def verify_lock_checkpoints(lock: dict) -> None:
    need_keys = [grp[2] for grp in MODEL_GROUPS_16WAY] + [
        'outputs/three_class/yolo/yolo11m_3class_1280_amp_seed666/weights/best.pt',
        'outputs/three_class/yolo/yolov8s_3class_1024_amp_seed666/weights/best.pt',
        'outputs/three_class/upgrade_v2/ensemble_4arch_12way_cp70_cp60_perclass_route/refiner.pt',
        'outputs/three_class/upgrade_v2/ensemble_4arch_12way_cp70_cp60_perclass_route/robust_box_fit.json',
    ]
    for rel in need_keys:
        want = lock['sha256'][rel]
        p = ROOT / rel
        h = hashlib.sha256()
        with p.open('rb') as f:
            for chunk in iter(lambda: f.read(1 << 20), b''):
                h.update(chunk)
        if h.hexdigest().lower() != want.lower():
            raise RuntimeError(f'SHA-256 mismatch on locked asset: {rel}')
    print(f'[lock] Verified {len(need_keys)} core 5-Arch 16-Way checkpoints & refiner hashes.', flush=True)


def run_pipeline(args) -> dict:
    import torch
    from easydict import EasyDict
    from ultralytics import YOLO

    import evaluate_pedestrian_refinement as ref_mod
    from analyze_three_class_pedestrians import training_dimensions
    from analyze_vehicle_results import (
        boxes3d_kitti_camera_to_imageboxes,
        boxes3d_lidar_to_kitti_camera,
    )
    from audit_perception_precision import camera_overlap
    from ensemble_3d_wbf import fuse_split_predictions
    from eval_kitti_ped_2d_router import build_ped_routed_packet
    from evaluate_three_class_nms import BASELINE, select_boxes
    from evaluate_voxel_rcnn_val_fusion import extract_voxel_rcnn_preds
    from export_parta2_val_tta import build_tta_batch, load_fov_frame
    from pcdet.models import build_network, load_data_to_gpu
    from pcdet.utils import calibration_kitti
    from pcdet.utils.common_utils import create_logger
    from prepare_pointpainting_labels import assign_points_uint8, build_uint8_label_map
    from train_painted_voxel_rcnn import load_voxel_rcnn_configs
    from train_pointpainting_u1 import build_u1_configs, create_u1_dataset

    t_all = time.perf_counter()
    if torch.cuda.is_available():
        torch.cuda.reset_peak_memory_stats()

    lock = yaml.safe_load(LOCK_YAML.read_text(encoding='utf-8'))
    verify_lock_checkpoints(lock)

    date_dir, sync_dir, drive_name = resolve_raw_drive_paths(args.raw_dir)
    img_files = sorted((sync_dir / 'image_02/data').glob('*.png'))
    bin_files = sorted((sync_dir / 'velodyne_points/data').glob('*.bin'))
    common_stems = sorted({p.stem for p in img_files} & {p.stem for p in bin_files})
    if not common_stems:
        raise RuntimeError(f'No matching image_02/velodyne_points frames in {sync_dir}')

    start_i = max(0, int(args.start_frame))
    end_i = len(common_stems) if args.max_frames is None else min(len(common_stems), start_i + int(args.max_frames))
    sel_stems = common_stems[start_i:end_i]
    raw_indices = [int(s) for s in sel_stems]
    overlap_report = audit_split_overlap(drive_name, raw_indices)
    print(f'[sequence] {drive_name}: selected {len(sel_stems)} continuous frames ({sel_stems[0]}..{sel_stems[-1]})', flush=True)
    print(f'[overlap ] {json.dumps(overlap_report["overlap_in_selected_window"])}', flush=True)

    out_dir = Path(args.out_dir)
    cache_dir = out_dir / '_cache'
    ds_root = cache_dir / 'dataset'
    u8_root = cache_dir / 'u1_u8'
    for sub in (
        ds_root / 'ImageSets',
        ds_root / 'training/calib',
        ds_root / 'training/image_2',
        ds_root / 'training/velodyne',
        u8_root / 'velodyne_u8',
    ):
        sub.mkdir(parents=True, exist_ok=True)

    # --- Stage A: Stage calibration, mini-dataset infos, and U1 PointPainting uint8 labels ---
    calib_txt = convert_kitti_raw_calib(
        date_dir / 'calib_cam_to_cam.txt',
        date_dir / 'calib_velo_to_cam.txt',
        date_dir / 'calib_imu_to_velo.txt',
    )
    fids = [f'{ri:06d}' for ri in raw_indices]
    (ds_root / 'ImageSets/raw.txt').write_text('\n'.join(fids) + '\n', encoding='utf-8')

    infos = []
    for stem, fid in zip(sel_stems, fids, strict=True):
        src_img = sync_dir / 'image_02/data' / f'{stem}.png'
        src_bin = sync_dir / 'velodyne_points/data' / f'{stem}.bin'
        dst_cal = ds_root / 'training/calib' / f'{fid}.txt'
        dst_img = ds_root / 'training/image_2' / f'{fid}.png'
        dst_bin = ds_root / 'training/velodyne' / f'{fid}.bin'
        if not dst_cal.is_file():
            dst_cal.write_text(calib_txt, encoding='utf-8')
        for src_p, dst_p in ((src_img, dst_img), (src_bin, dst_bin)):
            if not dst_p.exists():
                try:
                    os.symlink(src_p.resolve(), dst_p)
                except OSError:
                    dst_p.write_bytes(src_p.read_bytes())
        im = cv2.imread(str(src_img))
        h, w = im.shape[:2]
        cal_obj = calibration_kitti.Calibration(dst_cal)
        infos.append({
            'point_cloud': {'num_features': 4, 'lidar_idx': fid},
            'image': {'image_idx': fid, 'image_shape': np.array([h, w], dtype=np.int32)},
            'calib': {
                'P2': np.vstack((cal_obj.P2, [0.0, 0.0, 0.0, 1.0])),
                'R0_rect': np.pad(cal_obj.R0, ((0, 1), (0, 1)), constant_values=0.0) + np.diag([0, 0, 0, 1.0]),
                'Tr_velo_to_cam': np.vstack((cal_obj.V2C, [0.0, 0.0, 0.0, 1.0])),
            },
        })
    (ds_root / 'kitti_infos_raw.pkl').write_bytes(pickle.dumps(infos, protocol=pickle.HIGHEST_PROTOCOL))
    info_map = {inf['point_cloud']['lidar_idx']: inf for inf in infos}

    need_u8 = [
        fid for fid in fids
        if not (u8_root / 'velodyne_u8' / f'{fid}.u8').is_file()
        or (u8_root / 'velodyne_u8' / f'{fid}.u8').stat().st_size != (ds_root / 'training/velodyne' / f'{fid}.bin').stat().st_size // 16
    ]
    if need_u8:
        print(f'[Stage A] Running U1 PointPainting (YOLOv8s-seg@1280) on {len(need_u8)} frames...', flush=True)
        yolo_seg = YOLO(str(SEG_WEIGHTS))
        cal_shared = calibration_kitti.Calibration(ds_root / 'training/calib' / f'{fids[0]}.txt')
        with torch.inference_mode():
            for i, fid in enumerate(need_u8, 1):
                img = cv2.imread(str(ds_root / 'training/image_2' / f'{fid}.png'))
                pts_raw = np.fromfile(str(ds_root / 'training/velodyne' / f'{fid}.bin'), dtype=np.float32).reshape(-1, 4)
                pts_img, pts_depth = cal_shared.lidar_to_img(pts_raw[:, :3])
                res = yolo_seg.predict(img, imgsz=1280, conf=0.15, iou=0.70, device='cuda', half=True, retina_masks=True, verbose=False)[0]
                if res.boxes is not None and len(res.boxes):
                    lmap = build_uint8_label_map(
                        img.shape[0], img.shape[1],
                        res.boxes.cls.cpu().numpy().astype(int),
                        res.boxes.xyxy.cpu().numpy(),
                        res.masks.data.cpu().numpy() if res.masks is not None else None,
                    )
                else:
                    lmap = np.zeros(img.shape[:2], dtype=np.uint8)
                u8 = assign_points_uint8(pts_img, pts_depth, lmap)
                u8.tofile(str(u8_root / 'velodyne_u8' / f'{fid}.u8'))
                if i % 50 == 0 or i == len(need_u8):
                    print(f'  [u1-u8] {i}/{len(need_u8)}', flush=True)
        del yolo_seg
        torch.cuda.empty_cache()

    # --- Stage B: 2D Per-Class Camera Corroboration + RescueUnion(YOLO11m + COCO_YOLO26m) ---
    cam_base_p = cache_dir / 'cam_base.json'
    cam_rescue_p = cache_dir / 'cam_rescue.json'
    if not (cam_base_p.is_file() and cam_rescue_p.is_file()):
        print(f'[Stage B] Running 2D Camera Router (YOLO11m@1280 + YOLOv8s@1024 + COCO_YOLO26m@1280) on {len(fids)} frames...', flush=True)

        def _run_kitti_yolo(w_path: Path, imgsz: int, keep: set[str]) -> dict[str, list[dict]]:
            m = YOLO(str(w_path))
            names = m.names
            out = {}
            for fid in fids:
                res = m.predict(str(ds_root / 'training/image_2' / f'{fid}.png'), imgsz=imgsz, conf=0.01, iou=0.65, half=True, verbose=False)[0]
                rows = []
                if res.boxes is not None and len(res.boxes):
                    for box, cf, cl in zip(res.boxes.xyxy.cpu().tolist(), res.boxes.conf.cpu().tolist(), res.boxes.cls.cpu().tolist()):
                        cn = names[int(cl)]
                        if cn in keep:
                            rows.append({'category': int(CLASSES.index(cn)), 'score': float(cf), 'bbox': [float(v) for v in box]})
                out[fid] = rows
            del m
            torch.cuda.empty_cache()
            return out

        y11 = _run_kitti_yolo(YOLO11M_W, 1280, {'Car', 'Pedestrian'})
        v8 = _run_kitti_yolo(YOLOV8S_W, 1024, {'Cyclist'})
        base_pkt = {'split': 'raw', 'imgsz': 'ensemble', 'frames': {fid: y11[fid] + v8[fid] for fid in fids}}

        y26_w = resolve_yolo26_weights('m')
        if y26_w is None:
            raise FileNotFoundError('Missing COCO YOLO26m weights for RescueUnion')
        m26 = YOLO(str(y26_w))
        y26_filtered = {}
        for fid in fids:
            res = m26.predict(
                str(ds_root / 'training/image_2' / f'{fid}.png'),
                imgsz=1280, conf=0.01, iou=0.65, half=True, classes=list(COCO_ROAD_IDS), verbose=False,
            )[0]
            raw_dets = []
            if res.boxes is not None and len(res.boxes):
                for box, cf, cl in zip(res.boxes.xyxy.cpu().tolist(), res.boxes.conf.cpu().tolist(), res.boxes.cls.cpu().tolist()):
                    raw_dets.append({'coco_id': int(cl), 'confidence': float(cf), 'bbox_xyxy': [float(v) for v in box]})
            mapped = map_coco_to_song_classes(raw_dets, min_conf=0.01)
            y26_filtered[fid] = [
                {'category': 1, 'score': float(d['confidence']), 'bbox': [float(v) for v in d['bbox_xyxy']]}
                for d in mapped if d['class'] == 'Pedestrian'
            ]
        del m26
        torch.cuda.empty_cache()

        rescue_pkt = build_ped_routed_packet(base_pkt, {'split': 'raw', 'frames': y26_filtered}, mode='rescue_union', rescue_conf=0.20)
        cam_base_p.write_text(json.dumps(base_pkt) + '\n', encoding='utf-8')
        cam_rescue_p.write_text(json.dumps(rescue_pkt) + '\n', encoding='utf-8')

    base_cam_frames = json.loads(cam_base_p.read_text(encoding='utf-8'))['frames']
    rescue_cam_frames = json.loads(cam_rescue_p.read_text(encoding='utf-8'))['frames']

    # --- Stage C: 5-Arch 16-Way 3D LiDAR Inference (6 checkpoints loaded once each) ---
    passes_dir = cache_dir / 'passes'
    passes_dir.mkdir(parents=True, exist_ok=True)
    logger = create_logger()

    for grp_name, cfg_rel, ckpt_rel, use_amp, tta_list in MODEL_GROUPS_16WAY:
        if all(
            (passes_dir / pname / 'joint_0.01.pkl').is_file()
            and (passes_dir / pname / 'ped_0.20.pkl').is_file()
            for pname, _, _ in tta_list
        ):
            print(f'[Stage C] Cached {grp_name} ({len(tta_list)} passes)', flush=True)
            continue

        t_g = time.perf_counter()
        if grp_name == 'pp':
            ds_cfg, model_cfg = build_u1_configs(ROOT / cfg_rel, ds_root)
        else:
            ds_cfg, model_cfg, _ = load_voxel_rcnn_configs(ROOT / cfg_rel, ds_root)
        cfg = copy.deepcopy(ds_cfg)
        cfg['DATA_SPLIT']['test'] = 'raw'
        cfg['INFO_PATH']['test'] = ['kitti_infos_raw.pkl']
        ds = create_u1_dataset(cfg, ds_root, u8_root, False, logger, 0.0)

        model = build_network(model_cfg=EasyDict(model_cfg), num_class=len(CLASSES), dataset=ds)
        model.load_params_from_file(filename=str(ROOT / ckpt_rel), logger=logger, to_cpu=False)
        model.cuda().eval()
        post_cfg = model.model_cfg.POST_PROCESSING

        joint_acc = {pname: [] for pname, _, _ in tta_list}
        alt_acc = {pname: [] for pname, _, _ in tta_list}
        print(f'[Stage C] Running {grp_name} ({len(tta_list)} TTA passes) over {len(ds)} frames...', flush=True)

        with torch.inference_mode():
            for idx in range(len(ds)):
                fid, calib, img_shape, fov_pts = load_fov_frame(ds, idx)
                for pname, flip_x, scale in tta_list:
                    batch = build_tta_batch(ds, fid, calib, img_shape, fov_pts, flip_x=flip_x, scale=scale)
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
                        joint_acc[pname].append(
                            ds.generate_prediction_dicts(batch, [{'pred_boxes': boxes[k0], 'pred_scores': scores[k0], 'pred_labels': labels[k0] + 1}], list(CLASSES))[0]
                        )
                        k1 = sel['per_class_ped_0.20']
                        alt_acc[pname].append(
                            ds.generate_prediction_dicts(batch, [{'pred_boxes': boxes[k1], 'pred_scores': scores[k1], 'pred_labels': labels[k1] + 1}], list(CLASSES))[0]
                        )
                    else:
                        pred_dicts, _ = model.post_processing(batch)
                        boxes = pred_dicts[0]['pred_boxes'].detach().float().cpu().clone().contiguous()
                        if scale != 1.0:
                            boxes[:, :6] /= float(scale)
                        if flip_x:
                            boxes[:, 1] = -boxes[:, 1]
                            boxes[:, 6] = -boxes[:, 6]
                        scores = pred_dicts[0]['pred_scores'].detach().float().cpu().contiguous()
                        labels = (pred_dicts[0]['pred_labels'].detach().long().cpu() - 1).contiguous()
                        row = ds.generate_prediction_dicts(batch, [{'pred_boxes': boxes, 'pred_scores': scores, 'pred_labels': labels + 1}], list(CLASSES))[0]
                        joint_acc[pname].append(row)
                        alt_acc[pname].append(row)

                if (idx + 1) % 50 == 0 or (idx + 1) == len(ds):
                    print(f'  [{grp_name}] {idx + 1}/{len(ds)} ({time.perf_counter() - t_g:.1f}s)', flush=True)

        for pname, _, _ in tta_list:
            pdir = passes_dir / pname
            pdir.mkdir(parents=True, exist_ok=True)
            (pdir / 'joint_0.01.pkl').write_bytes(pickle.dumps(joint_acc[pname], protocol=pickle.HIGHEST_PROTOCOL))
            (pdir / 'ped_0.20.pkl').write_bytes(pickle.dumps(alt_acc[pname], protocol=pickle.HIGHEST_PROTOCOL))

        del model
        torch.cuda.empty_cache()

    # --- Stage D: 16-Way WBF + Locked Stage 1/2 Refinement + Lanes + FSD 3D Video Export ---
    print('[Stage D] Fusing 16-Way 3D WBF + Stage 1/2 Refinement + Lanes + Three.js FSD Reality View...', flush=True)
    w_cfg = lock['wbf_config']['class_weights']
    iou_cfg = lock['wbf_config']['class_iou_thresh']
    joint_lists = [pickle.loads((passes_dir / pn / 'joint_0.01.pkl').read_bytes()) for pn in ORDERED_16_PASS_NAMES]
    alt_lists = [pickle.loads((passes_dir / pn / 'ped_0.20.pkl').read_bytes()) for pn in ORDERED_16_PASS_NAMES]

    fused_base = fuse_split_predictions(joint_lists, w_cfg, iou_cfg, data_root=ds_root, infos_by_id=info_map)
    fused_alt = fuse_split_predictions(alt_lists, w_cfg, iou_cfg, data_root=ds_root, infos_by_id=info_map)

    ref_model = ref_mod.restore(REFINER_DIR / 'refiner.pt')
    mean_bf, scale_bf, coef_bf = ref_mod.restore_box_fit(
        json.loads((REFINER_DIR / 'robust_box_fit.json').read_text(encoding='utf-8'))
    )[0]
    dims_hwl = training_dimensions([])
    ped_rule = lock['fusion']['pedestrian_ranking']
    s1_weights = lock['fusion']['stage1_tuned_weights']
    ped_th = float(DISPLAY_THRESHOLDS['Pedestrian'])
    car_th = float(DISPLAY_THRESHOLDS['Car'])
    cyc_th = float(DISPLAY_THRESHOLDS['Cyclist'])

    # Stage D.1: Run Stage 10 6-model daytime lane ensemble serially (VRAM-safe) before final render loop
    raw_imgs_stage_d = [cv2.imread(str(ds_root / 'training/image_2' / f'{fid}.png')) for fid in fids]
    lane_dicts_stage10, lane_label_stage10, _ = _run_day_lanes_staged(raw_imgs_stage_d, device='cuda' if torch.cuda.is_available() else 'cpu')
    lane_smoother = LaneTemporalSmoother(enabled=True, coast_frames=3)
    tracker = Lidar3DBEVTracker(coast_frames=2)
    cipv_estimator = CIPVRiskEstimator(fps=10.0)
    cal_shared = calibration_kitti.Calibration(ds_root / 'training/calib' / f'{fids[0]}.txt')

    video_p = out_dir / 'annotated.mp4'
    preview_p = out_dir / 'preview_frames.jpg'
    html_p = out_dir / 'reality_view_fsd_v15.html'
    jsonl_p = out_dir / 'frames.jsonl'
    summary_p = out_dir / 'summary.json'

    writer = None
    rendered_frames_bgr = []
    replay_frames = []
    class_totals = Counter({c: 0 for c in CLASSES})
    unique_tracks_by_cls = {c: set() for c in CLASSES}
    lane_seg_total = 0
    frames_with_lanes = 0
    lidar_pt_counts: list[int] = []
    cipv_frames = 0
    caution_frames = 0
    warning_frames = 0
    prev_path = None

    try:
        with jsonl_p.open('w', encoding='utf-8') as f_jsonl:
            for idx, (fid, img, lns_s10, row_b, row_a, inf) in enumerate(
                zip(fids, raw_imgs_stage_d, lane_dicts_stage10, fused_base, fused_alt, infos, strict=True)
            ):
                h, w = img.shape[:2]
                img_shape = inf['image']['image_shape']
                bin_path = ds_root / 'training/velodyne' / f'{fid}.bin'
                pts_raw = np.fromfile(str(bin_path), dtype=np.float32).reshape(-1, 4)

                ev_base = camera_overlap(row_b['bbox'], row_b['name'], base_cam_frames[fid], score_weighted=True)
                frame_dets = []
                for bi, cname in enumerate(row_b['name']):
                    if cname == 'Car':
                        sc = float(row_b['score'][bi]) + float(s1_weights['Car']) * float(ev_base[bi])
                        if sc >= car_th and 1.2 <= float(row_b['boxes_lidar'][bi, 0]) <= 72.0:
                            frame_dets.append({
                                'class': 'Car',
                                'score': sc,
                                'box_lidar': row_b['boxes_lidar'][bi].copy(),
                                'bbox_2d': row_b['bbox'][bi].tolist(),
                            })
                    elif cname == 'Cyclist':
                        sc = float(row_b['score'][bi]) + float(s1_weights['Cyclist']) * float(ev_base[bi])
                        if sc >= cyc_th and 1.2 <= float(row_b['boxes_lidar'][bi, 0]) <= 68.0:
                            frame_dets.append({
                                'class': 'Cyclist',
                                'score': sc,
                                'box_lidar': row_b['boxes_lidar'][bi].copy(),
                                'bbox_2d': row_b['bbox'][bi].tolist(),
                            })

                merged_ped = ref_mod.merge_frame(row_b, row_a)
                sel_ped = np.flatnonzero(merged_ped['name'] == 'Pedestrian')
                if len(sel_ped):
                    descs = ref_mod.point_features(pts_raw, merged_ped['boxes_lidar'][sel_ped], merged_ped['score'][sel_ped])
                    _, quality = ref_mod.predict_frame(ref_model, descs, merged_ped, rescue_cam_frames[fid])
                    cam_sup = camera_overlap(merged_ped['bbox'], merged_ped['name'], rescue_cam_frames[fid], score_weighted=True)[sel_ped]
                    q_w = ref_mod.pedestrian_quality_weight(
                        ped_rule['quality_weight'], ped_rule['depth_quality_shift'], merged_ped['location'][sel_ped, 2]
                    )
                    ped_scores = (
                        merged_ped['score'][sel_ped].astype(np.float64)
                        + float(ped_rule['camera_weight']) * cam_sup
                        + q_w * quality.astype(np.float64)
                    )
                    ped_scores = ref_mod.suppress_duplicate_scores(merged_ped, sel_ped, ped_scores)

                    active = ped_scores >= ped_th
                    if np.any(active):
                        act_pos = np.flatnonzero(active)
                        act_sel = sel_ped[act_pos]
                        f176 = ref_mod.with_camera_features(descs, merged_ped, rescue_cam_frames[fid])[act_pos]
                        std_f = ((f176[:, ref_mod.BOX_FIT_FEATURE_START:] - mean_bf) / scale_bf).clip(-6.0, 6.0)
                        fitted = ref_mod.decode_repairs(
                            merged_ped['boxes_lidar'][act_sel],
                            np.column_stack((np.ones(len(f176)), std_f)) @ coef_bf,
                            1.0,
                        )
                        ped_boxes = merged_ped['boxes_lidar'][act_sel].copy()
                        blend_lwh = np.array([1.0, 0.5, 0.0], dtype=np.float32)
                        target_lwh = dims_hwl[[2, 1, 0]]
                        ped_boxes[:, 3:6] = ped_boxes[:, 3:6] * (1.0 - blend_lwh) + target_lwh * blend_lwh
                        ped_boxes[:, :3] = fitted[:, :3]
                        cam_b = boxes3d_lidar_to_kitti_camera(ped_boxes.copy(), cal_shared)
                        img_b = boxes3d_kitti_camera_to_imageboxes(cam_b, cal_shared, img_shape)
                        for p_box, p_bb, p_sc in zip(ped_boxes, img_b, ped_scores[act_pos], strict=True):
                            if 1.0 <= float(p_box[0]) <= 62.0:
                                frame_dets.append({
                                    'class': 'Pedestrian',
                                    'score': float(p_sc),
                                    'box_lidar': p_box,
                                    'bbox_2d': p_bb.tolist(),
                                })

                tracked_objs, objects_3d = tracker.update(frame_dets)
                light = classify_lighting(img)
                raw_lanes_3d, raw_lanes_2d = project_lanes_calibrated(
                    lns_s10, cal_shared, np.array([1.0, 1.0], dtype=np.float64)
                )
                lanes_3d = lane_smoother.update(raw_lanes_3d, lanes_2d=raw_lanes_2d)
                lanes_2d_draw = list(raw_lanes_2d) + list(lane_smoother.last_coasted_lanes_2d)
                if lanes_3d:
                    frames_with_lanes += 1
                ego_path = estimate_ego_path(lanes_3d, prev_path)
                prev_path = ego_path

                cipv, _ = cipv_estimator.update(idx, objects_3d, ego_path)
                if cipv.get('has_cipv'):
                    cipv_frames += 1
                    if cipv.get('risk_level') == 'caution':
                        caution_frames += 1
                    elif cipv.get('risk_level') == 'warning':
                        warning_frames += 1

                annotated = draw_lidar_3d_frame(
                    img, tracked_objs, lanes_2d_draw, cal_shared, light,
                    drive_name, idx, len(fids), cipv,
                )
                if writer is None:
                    writer = cv2.VideoWriter(str(video_p), cv2.VideoWriter_fourcc(*'mp4v'), 10.0, (w, h))
                writer.write(annotated)
                if len(rendered_frames_bgr) < len(fids):
                    rendered_frames_bgr.append(annotated)

                # FSD v15 crisp 960px thin-wireframe 3D PiP + 6,000-pt true-color LiDAR (clean unannotated img)
                boxes_for_fsd = [o['box_lidar'].tolist() for o in tracked_objs]
                cipv_tid = cipv.get('track_id') if cipv.get('has_cipv') else None
                pip_canvas, _ = draw_kitti_3d_boxes_and_lanes(
                    img,
                    boxes_for_fsd,
                    objects_3d,
                    inf['calib'],
                    lanes_2d=lanes_2d_draw,
                    cipv_track_id=cipv_tid,
                )
                pip_w = min(960, w)
                pip_h = max(1, int(round(h * pip_w / w)))
                pip = cv2.resize(pip_canvas, (pip_w, pip_h), interpolation=cv2.INTER_AREA)
                _, jpg_buf = cv2.imencode('.jpg', pip, [int(cv2.IMWRITE_JPEG_QUALITY), 84])
                jpg_b64 = base64.b64encode(jpg_buf).decode('ascii')

                lidar_b64, lidar_rgb_b64, n_lidar_pts = encode_kitti_lidar_colored_b64(
                    bin_path,
                    max_points=6000,
                    voxel_m=0.18,
                    ground_voxel_m=0.55,
                    max_ground_points=1200,
                    scale=100.0,
                    seed=idx,
                    calib=inf['calib'],
                    image_bgr=img,
                    boxes_lidar=boxes_for_fsd,
                )
                lidar_pt_counts.append(n_lidar_pts)

                frame_cls_cnt = Counter(o['class'] for o in tracked_objs)
                class_totals.update(frame_cls_cnt)
                for o in tracked_objs:
                    unique_tracks_by_cls[o['class']].add(int(o['track_id']))
                lane_seg_total += len(lanes_3d)

                f_jsonl.write(json.dumps({
                    'frame_index': idx,
                    'frame_id': fid,
                    'counts': {c: int(frame_cls_cnt.get(c, 0)) for c in CLASSES},
                    'cipv': cipv,
                    'objects_3d': objects_3d,
                    'lanes_3d': lanes_3d,
                    'ego_path': ego_path,
                }, ensure_ascii=False) + '\n')

                replay_frames.append({
                    'id': fid,
                    'raw': int(fid),
                    'objects': objects_3d,
                    'lanes': lanes_3d,
                    'ego_path': ego_path,
                    'cipv': cipv,
                    'lighting': light,
                    'route': 'stage10_kitti',
                    'depth_active': True,
                    'counts': {c: int(frame_cls_cnt.get(c, 0)) for c in CLASSES},
                    'image': jpg_b64,
                    'lidar_pts_b64': lidar_b64,
                    'lidar_rgb_b64': lidar_rgb_b64,
                    'lidar_scale': 100.0,
                })

                if (idx + 1) % 30 == 0 or (idx + 1) == len(fids):
                    print(f'  [render] {idx + 1}/{len(fids)} | boxes={dict(frame_cls_cnt)} lanes={len(lanes_3d)}', flush=True)
    finally:
        if writer is not None:
            writer.release()

    build_preview_montage(rendered_frames_bgr, preview_p)
    peak_vram_mb = round(torch.cuda.max_memory_allocated() / 1048576.0, 1) if torch.cuda.is_available() else None
    elapsed_s = round(time.perf_counter() - t_all, 2)

    model_info = {
        'mode': 'kitti_lidar_5arch',
        'object_model': '5-Arch 16-Way LiDAR WBF + RescueUnion',
        'lane_model': lane_label_stage10,
        'depth_model': 'Velodyne HDL-64E True 3D LiDAR (6000pt RGB)',
    }
    packet = {
        'drive': drive_name,
        'source': 'kitti_lidar_5arch',
        'video_file': 'annotated.mp4',
        'mode': 'kitti_lidar_5arch',
        'model_info': model_info,
        'fps': 10,
        'frames': replay_frames,
    }
    html_p.write_text(render_reality_view_html(packet), encoding='utf-8')

    summary = {
        'schema': 'song_kitti_raw_5arch_16way_video_v2_fsd_v15',
        'drive': drive_name,
        'frames': len(fids),
        'frame_range': [sel_stems[0], sel_stems[-1]],
        'duration_video_s': round(len(fids) / 10.0, 1),
        'split_overlap_audit': overlap_report,
        'thresholds': DISPLAY_THRESHOLDS,
        'total_box_detections': {c: int(class_totals.get(c, 0)) for c in CLASSES},
        'unique_3d_tracks': {c: len(unique_tracks_by_cls[c]) for c in CLASSES},
        'frames_with_lanes': int(frames_with_lanes),
        'lane_frame_ratio': round(frames_with_lanes / max(1, len(fids)), 4),
        'avg_lanes_3d_per_frame': round(lane_seg_total / max(1, len(fids)), 2),
        'avg_lidar_points': round(sum(lidar_pt_counts) / max(1, len(lidar_pt_counts)), 1),
        'cipv_frames': int(cipv_frames),
        'caution_frames': int(caution_frames),
        'warning_frames': int(warning_frames),
        'peak_vram_mb': peak_vram_mb,
        'total_elapsed_s': elapsed_s,
        'model_info': model_info,
        'files': {
            'annotated_mp4': str(video_p),
            'preview_frames_jpg': str(preview_p),
            'reality_view_fsd_v15_html': str(html_p),
            'frames_jsonl': str(jsonl_p),
        },
    }
    summary_p.write_text(json.dumps(summary, ensure_ascii=False, indent=2) + '\n', encoding='utf-8')
    print('\n=== KITTI RAW 5-ARCH 16-WAY VIDEO SUMMARY ===', flush=True)
    print(json.dumps(summary, ensure_ascii=False, indent=2), flush=True)
    return summary


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--raw-dir', type=Path, required=True, help='Path to KITTI Raw drive directory')
    ap.add_argument('--out-dir', type=Path, required=True, help='Output bundle directory')
    ap.add_argument('--start-frame', type=int, default=0, help='0-based start index within sorted raw frames')
    ap.add_argument('--max-frames', type=int, default=None, help='Maximum number of continuous frames to run')
    args = ap.parse_args()
    run_pipeline(args)


if __name__ == '__main__':
    main()
