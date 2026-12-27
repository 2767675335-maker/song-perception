"""Dual-mode (realtime & high-quality) video perception + Tesla FSD Three.js Reality View exporter."""
from __future__ import annotations

import base64
from collections import Counter
import json
import math
import os
from pathlib import Path
import queue
import sys
import threading
import time

import cv2
import numpy as np

from src.models.coco_road_adapter import COCO_ROAD_IDS, bbox_iou, map_coco_to_song_classes
from src.models.lane_adaptive import AdaptiveLaneDetector, classify_lighting
from src.models.metric_depth import (
    SUPPORTED_DEPTH_BACKENDS,
    create_depth_estimator,
)
from src.models.monocular_3d_lift import (
    CIPVRiskEstimator,
    CLASSES,
    LaneTemporalSmoother,
    MonocularGroundProjector,
    SimpleBEVTracker,
    estimate_ego_path,
)

ROOT = Path(__file__).resolve().parents[2]
YOLO11M_WEIGHTS = ROOT / 'outputs/three_class/yolo/yolo11m_3class_1280_amp_seed666/weights/best.pt'
YOLOV8S_WEIGHTS = ROOT / 'outputs/three_class/yolo/yolov8s_3class_1024_amp_seed666/weights/best.pt'
YOLO26S_CANDIDATES = (
    Path('/mnt/c/Users/27676/AI/external/yolo26/yolo26s.pt'),
    Path(r'C:\Users\27676\AI\external\yolo26\yolo26s.pt'),
)
YOLO26M_CANDIDATES = (
    Path('/mnt/c/Users/27676/AI/external/yolo26/yolo26m.pt'),
    Path(r'C:\Users\27676\AI\external\yolo26\yolo26m.pt'),
)
REALITY_TEMPLATE = ROOT / 'tools/reality_view.html'
THREE_JS_ASSET = ROOT / 'tools/assets/three.min.js'

BOX_COLORS = {
    'Car': (242, 194, 72),
    'Pedestrian': (92, 178, 255),
    'Cyclist': (240, 152, 206),
}
RISK_COLORS_BGR = {
    'safe': (160, 232, 110),
    'caution': (48, 190, 255),
    'warning': (64, 68, 255),
}


def resolve_yolo26_weights(variant: str = 's') -> Path | None:
    cands = YOLO26S_CANDIDATES if variant == 's' else YOLO26M_CANDIDATES
    for p in cands:
        if p.is_file():
            return p
    return None


def render_reality_view_html(packet: dict) -> str:
    """Embed replay packet and offline Three.js bundle into standalone HTML."""
    html = REALITY_TEMPLATE.read_text(encoding='utf-8')
    three_src = THREE_JS_ASSET.read_text(encoding='utf-8') if THREE_JS_ASSET.is_file() else ''
    html = html.replace('__THREE_JS_INLINE__', three_src, 1)
    packet_json = json.dumps(packet, separators=(',', ':'), allow_nan=False)
    return html.replace('__REPLAY_DATA__', packet_json, 1)


def _rect_overlap_area(a: tuple[int, int, int, int], b: tuple[int, int, int, int], pad: int = 0) -> int:
    ix1 = max(a[0] - pad, b[0])
    iy1 = max(a[1] - pad, b[1])
    ix2 = min(a[2] + pad, b[2])
    iy2 = min(a[3] + pad, b[3])
    if ix2 <= ix1 or iy2 <= iy1:
        return 0
    return (ix2 - ix1) * (iy2 - iy1)


def place_label_box(
    anchor_x1: int,
    anchor_y1: int,
    anchor_y2: int,
    box_w: int,
    box_h: int,
    canvas_w: int,
    canvas_h: int,
    occupied: list[tuple[int, int, int, int]],
    *,
    gap: int = 2,
    margin: int = 2,
) -> tuple[int, int, int, int]:
    """Place a label rectangle with vertical dodging and canvas-boundary clipping."""
    max_w = max(1, int(canvas_w) - 2 * margin)
    max_h = max(1, int(canvas_h) - 2 * margin)
    bw = min(int(box_w), max_w)
    bh = min(int(box_h), max_h)
    x1 = max(margin, min(int(anchor_x1), max(margin, int(canvas_w) - margin - bw)))
    x2 = x1 + bw
    y_max = max(margin, int(canvas_h) - margin - bh)

    def _is_free(y_top: int) -> bool:
        cand = (x1, y_top, x2, y_top + bh)
        return all(_rect_overlap_area(cand, occ, pad=1) == 0 for occ in occupied)

    step = bh + gap
    candidates: list[int] = []
    # Prefer stacked upward from just above the bounding box top
    y_up = int(anchor_y1) - bh
    if y_up >= margin:
        y = y_up
        while y >= margin:
            if _is_free(y):
                return (x1, y, x2, y + bh)
            candidates.append(y)
            y -= step
    # Next try downward inside/below box top and then below box bottom
    for start_y in (max(margin, int(anchor_y1) + gap), max(margin, int(anchor_y2) + gap)):
        y = min(start_y, y_max)
        while y <= y_max:
            if _is_free(y):
                return (x1, y, x2, y + bh)
            candidates.append(y)
            if y == y_max:
                break
            y += step
    # Also allow clamped preferred position if nothing above/below was free
    preferred = max(margin, min(y_up, y_max))
    candidates.append(preferred)
    # Include fine vertical sweep across canvas as fallback in ultra-dense scenes
    for y in range(margin, y_max + 1, max(4, bh)):
        candidates.append(y)

    best_y = min(
        dict.fromkeys(candidates),
        key=lambda yt: (
            sum(_rect_overlap_area((x1, yt, x2, yt + bh), occ, pad=1) for occ in occupied),
            abs(yt - preferred),
        ),
    )
    return (x1, best_y, x2, best_y + bh)


def encode_realtime_env_rgbd(
    frame_bgr: np.ndarray,
    depth_map: np.ndarray,
    objects_2d: list[dict],
    *,
    grid_size: tuple[int, int] = (128, 72),
    z_range: tuple[float, float] = (2.8, 85.0),
) -> tuple[str, str]:
    """Encode a clean RGB-D environment point cloud grid into `(env_depth_b64, env_rgb_b64)`.

    Masks sky top band, ego-hood bottom band, dynamic 2D object boxes (6% margin),
    and sharp flying-pixel depth discontinuities. Log-quantizes depth into [1, 255]
    with 0 reserved for invalid pixels.
    """
    gw, gh = int(grid_size[0]), int(grid_size[1])
    z_min, z_max = float(z_range[0]), float(z_range[1])
    if gw <= 0 or gh <= 0 or z_max <= z_min or z_min <= 0.0:
        return '', ''

    d_grid = cv2.resize(np.asarray(depth_map, dtype=np.float32), (gw, gh), interpolation=cv2.INTER_NEAREST)
    rgb_grid = cv2.resize(frame_bgr, (gw, gh), interpolation=cv2.INTER_AREA)

    valid = np.isfinite(d_grid) & (d_grid >= z_min) & (d_grid <= z_max)
    sky_rows = int(0.22 * gh)
    hood_rows = int(0.92 * gh)
    if sky_rows > 0:
        valid[:sky_rows, :] = False
    if hood_rows < gh:
        valid[hood_rows:, :] = False

    # Suppress dynamic foreground boxes so vehicles/pedestrians don't double-render as static cloud walls
    oh, ow = frame_bgr.shape[:2]
    if objects_2d and ow > 0 and oh > 0:
        for obj in objects_2d:
            bb = obj.get('bbox_xyxy')
            if not bb or len(bb) != 4:
                continue
            bx1, by1, bx2, by2 = (float(v) for v in bb)
            bw, bh = max(0.0, bx2 - bx1), max(0.0, by2 - by1)
            gx1 = max(0, int(np.floor(((bx1 - 0.06 * bw) / ow) * gw)))
            gy1 = max(0, int(np.floor(((by1 - 0.06 * bh) / oh) * gh)))
            gx2 = min(gw, int(np.ceil(((bx2 + 0.06 * bw) / ow) * gw)))
            gy2 = min(gh, int(np.ceil(((by2 + 0.06 * bh) / oh) * gh)))
            if gx2 > gx1 and gy2 > gy1:
                valid[gy1:gy2, gx1:gx2] = False

    # Suppress flying-pixel edge jumps between adjacent depth cells
    z_safe = np.maximum(d_grid, 0.5)
    dx = np.zeros_like(d_grid)
    dy = np.zeros_like(d_grid)
    dx[:, 1:] = np.abs(d_grid[:, 1:] - d_grid[:, :-1])
    dx[:, :-1] = np.maximum(dx[:, :-1], dx[:, 1:])
    dy[1:, :] = np.abs(d_grid[1:, :] - d_grid[:-1, :])
    dy[:-1, :] = np.maximum(dy[:-1, :], dy[1:, :])
    edge_ratio = np.maximum(dx, dy) / z_safe
    valid &= edge_ratio <= 0.14

    q_u8 = np.zeros((gh, gw), dtype=np.uint8)
    if np.any(valid):
        log_denom = float(np.log(z_max / z_min))
        norm = np.log(np.clip(d_grid[valid], z_min, z_max) / z_min) / log_denom
        q_u8[valid] = np.rint(1.0 + 254.0 * norm).clip(1, 255).astype(np.uint8)

    ok_d, buf_d = cv2.imencode('.png', q_u8)
    ok_r, buf_r = cv2.imencode('.jpg', rgb_grid, [int(cv2.IMWRITE_JPEG_QUALITY), 76])
    d_b64 = base64.b64encode(buf_d).decode('ascii') if ok_d else ''
    r_b64 = base64.b64encode(buf_r).decode('ascii') if ok_r else ''
    return d_b64, r_b64


class _AsyncVideoReader:
    """Bounded background thread frame prefetcher for cv2.VideoCapture."""

    def __init__(self, cap, max_frames: int | None = None, queue_size: int = 4):
        self._cap = cap
        self._max_frames = max_frames
        self._queue: queue.Queue = queue.Queue(maxsize=max(1, int(queue_size)))
        self._stop = threading.Event()
        self._error: BaseException | None = None
        self._thread = threading.Thread(target=self._run, name='song_async_video_reader', daemon=True)
        self._thread.start()

    def _run(self) -> None:
        count = 0
        try:
            while not self._stop.is_set():
                if self._max_frames is not None and count >= self._max_frames:
                    break
                ok, frame = self._cap.read()
                if not ok:
                    break
                count += 1
                while not self._stop.is_set():
                    try:
                        self._queue.put(frame, timeout=0.05)
                        break
                    except queue.Full:
                        continue
        except BaseException as exc:
            self._error = exc
        finally:
            while not self._stop.is_set():
                try:
                    self._queue.put(None, timeout=0.05)
                    break
                except queue.Full:
                    continue

    def read(self) -> tuple[bool, np.ndarray | None]:
        item = self._queue.get()
        if item is None:
            if self._error is not None:
                raise self._error
            return False, None
        return True, item

    def close(self) -> None:
        self._stop.set()
        while True:
            try:
                self._queue.get_nowait()
            except queue.Empty:
                break
        if self._thread.is_alive():
            self._thread.join(timeout=2.0)


class _AsyncBundleWriter:
    """Bounded background writer overlapping MP4 encoding & JSONL flush with GPU inference."""

    def __init__(self, video_p: Path, jsonl_p: Path, fps_out: float, size_out: tuple[int, int], queue_size: int = 8):
        self._video_p = video_p
        self._jsonl_p = jsonl_p
        self._fps_out = fps_out
        self._size_out = size_out
        self._queue: queue.Queue = queue.Queue(maxsize=max(1, int(queue_size)))
        self._error: BaseException | None = None
        self._thread = threading.Thread(target=self._run, name='song_async_bundle_writer', daemon=True)
        self._thread.start()

    def _run(self) -> None:
        writer = None
        try:
            writer = cv2.VideoWriter(str(self._video_p), cv2.VideoWriter_fourcc(*'mp4v'), self._fps_out, self._size_out)
            if not writer.isOpened():
                raise OSError(f'OpenCV 无法创建输出视频：{self._video_p}')
            with self._jsonl_p.open('w', encoding='utf-8') as f_jsonl:
                while True:
                    item = self._queue.get()
                    if item is None:
                        break
                    ann_bgr, line_str = item
                    writer.write(ann_bgr)
                    f_jsonl.write(line_str)
        except BaseException as exc:
            self._error = exc
        finally:
            if writer is not None:
                writer.release()

    def write(self, ann_bgr: np.ndarray, line_str: str) -> None:
        if self._error is not None:
            raise self._error
        self._queue.put((ann_bgr, line_str))

    def close(self) -> None:
        if self._thread.is_alive():
            self._queue.put(None)
            self._thread.join(timeout=30.0)
        if self._error is not None:
            raise self._error


def draw_annotated_frame(
    frame_bgr: np.ndarray,
    objects: list[dict],
    lanes: list,
    lighting: dict,
    fps_val: float,
    mode: str,
    *,
    detector_label: str = '',
    depth_active: bool = False,
    cipv: dict | None = None,
) -> np.ndarray:
    overlay = frame_bgr.copy()
    canvas_h, canvas_w = overlay.shape[:2]

    polylines: list[np.ndarray] = []
    min_x, min_y = canvas_w, canvas_h
    max_x, max_y = 0, 0
    for line in lanes:
        pts_raw = line['points'] if isinstance(line, dict) else line
        if len(pts_raw) < 2:
            continue
        arr = np.rint(np.asarray(pts_raw, dtype=np.float32)).astype(np.int32)
        polylines.append(arr)
        min_x = min(min_x, int(arr[:, 0].min()))
        min_y = min(min_y, int(arr[:, 1].min()))
        max_x = max(max_x, int(arr[:, 0].max()))
        max_y = max(max_y, int(arr[:, 1].max()))

    if polylines:
        pad = 10
        rx0 = max(0, min_x - pad)
        ry0 = max(0, min_y - pad)
        rx1 = min(canvas_w, max_x + pad + 1)
        ry1 = min(canvas_h, max_y + pad + 1)
        if rx1 > rx0 and ry1 > ry0:
            roi = overlay[ry0:ry1, rx0:rx1]
            glow_roi = roi.copy()
            offset = np.array([rx0, ry0], dtype=np.int32)
            shifted = [pl - offset for pl in polylines]
            cv2.polylines(glow_roi, shifted, False, (255, 224, 96), 8, cv2.LINE_AA)
            cv2.polylines(roi, shifted, False, (255, 245, 195), 2, cv2.LINE_AA)
            cv2.addWeighted(glow_roi, 0.35, roi, 0.65, 0.0, roi)

    mode_txt = 'REALTIME' if mode == 'realtime' else 'HQ-0.7500'
    light_txt = 'NIGHT' if lighting.get('is_night') else 'DAY'
    depth_txt = 'DEPTH-M' if depth_active else 'IPM'
    det_txt = f' | {detector_label}' if detector_label else ''
    hud = f"SONG | {mode_txt}{det_txt} | {depth_txt} | {light_txt} | {fps_val:.1f} FPS"
    cipv_tid = cipv.get('track_id') if (cipv and cipv.get('has_cipv')) else None
    cipv_risk = cipv.get('risk_level', 'safe') if cipv else 'safe'
    cipv_hud = None
    if cipv_tid is not None:
        d_txt = f"{cipv['distance_m']:.1f}m"
        v_txt = f"{cipv['rel_speed_mps']:+.1f}m/s" if cipv.get('rel_speed_mps') is not None else '--'
        ttc_txt = f"{cipv['ttc_s']:.1f}s" if cipv.get('ttc_s') is not None else '--'
        cipv_hud = f"CIPV {d_txt} | dv {v_txt} | TTC {ttc_txt} | {cipv_risk.upper()}"
    (hw, hh), _ = cv2.getTextSize(hud, cv2.FONT_HERSHEY_SIMPLEX, 0.48, 1)
    hud_w = hw
    hud_h_bottom = 22 + hh
    if cipv_hud:
        (cw, ch), _ = cv2.getTextSize(cipv_hud, cv2.FONT_HERSHEY_SIMPLEX, 0.45, 1)
        hud_w = max(hud_w, cw)
        hud_h_bottom += ch + 8
    hud_rect = (10, 10, min(canvas_w - 1, 22 + hud_w), min(canvas_h - 1, hud_h_bottom))

    # First pass: draw all bounding boxes so box borders never cover label text
    visible_items: list[tuple[int, int, int, int, tuple[int, int, int], str]] = []
    for obj in objects:
        if obj.get('track_id') is None and float(obj.get('confidence', 0.0)) < 0.25:
            continue
        cls_name = obj['class']
        x1, y1, x2, y2 = (int(round(v)) for v in obj['bbox_xyxy'])
        cx1 = max(0, min(canvas_w - 1, x1))
        cy1 = max(0, min(canvas_h - 1, y1))
        cx2 = max(0, min(canvas_w - 1, x2))
        cy2 = max(0, min(canvas_h - 1, y2))
        tid = obj.get('track_id')
        is_cipv = bool(obj.get('is_cipv') or (cipv_tid is not None and tid == cipv_tid))
        color = RISK_COLORS_BGR.get(obj.get('risk_level', cipv_risk), BOX_COLORS.get(cls_name, (230, 230, 230))) if is_cipv else BOX_COLORS.get(cls_name, (230, 230, 230))
        cv2.rectangle(overlay, (cx1, cy1), (cx2, cy2), color, 3 if is_cipv else 2, cv2.LINE_AA)
        if is_cipv and obj.get('distance_m') is not None:
            ttc_part = f" TTC {obj['ttc_s']:.1f}s" if obj.get('ttc_s') is not None else ''
            tag = f"CIPV {obj['distance_m']:.1f}m{ttc_part} #{tid}"
        else:
            tag = f"{cls_name} {obj['confidence']:.2f}" + (f" #{tid}" if tid is not None else '')
        visible_items.append((cx1, cy1, cx2, cy2, color, tag))

    # Second pass: place and draw label pills with vertical dodging + canvas clipping
    occupied: list[tuple[int, int, int, int]] = [hud_rect]
    visible_items.sort(key=lambda it: (it[1], it[0]))
    for x1, y1, _x2, y2, color, tag in visible_items:
        (tw, th), _ = cv2.getTextSize(tag, cv2.FONT_HERSHEY_SIMPLEX, 0.46, 1)
        pill_w = tw + 8
        pill_h = th + 8
        lx1, ly1, lx2, ly2 = place_label_box(x1, y1, y2, pill_w, pill_h, canvas_w, canvas_h, occupied)
        occupied.append((lx1, ly1, lx2, ly2))
        cv2.rectangle(overlay, (lx1, ly1), (lx2, ly2), color, -1)
        cv2.putText(overlay, tag, (lx1 + 4, ly2 - 3), cv2.FONT_HERSHEY_SIMPLEX, 0.46, (18, 22, 26), 1, cv2.LINE_AA)

    cv2.rectangle(overlay, (hud_rect[0], hud_rect[1]), (hud_rect[2], hud_rect[3]), (14, 22, 28), -1)
    border_col = RISK_COLORS_BGR.get(cipv_risk, (88, 208, 240)) if cipv_tid is not None and cipv_risk != 'safe' else (88, 208, 240)
    cv2.rectangle(overlay, (hud_rect[0], hud_rect[1]), (hud_rect[2], hud_rect[3]), border_col, 1)
    cv2.putText(overlay, hud, (16, 16 + hh), cv2.FONT_HERSHEY_SIMPLEX, 0.48, (226, 244, 248), 1, cv2.LINE_AA)
    if cipv_hud:
        cv2.putText(overlay, cipv_hud, (16, 24 + hh + ch), cv2.FONT_HERSHEY_SIMPLEX, 0.45, RISK_COLORS_BGR.get(cipv_risk, (160, 232, 110)), 1, cv2.LINE_AA)
    return overlay


def is_ego_hood_geometry(
    det: dict,
    img_w: int,
    img_h: int,
    *,
    bottom_y2_ratio: float = 0.96,
    min_width_ratio: float = 0.50,
    max_height_ratio: float = 0.42,
    center_left_max: float = 0.35,
    center_right_min: float = 0.65,
    min_aspect_ratio: float = 3.5,
    min_area_ratio: float = 0.10,
) -> bool:
    """Return True when a Car bbox matches the flat, bottom-edge-spanning ego-hood reflection signature."""
    if det.get('class') != 'Car' or img_w <= 0 or img_h <= 0:
        return False
    x1, y1, x2, y2 = (float(v) for v in det['bbox_xyxy'])
    bw = max(0.0, x2 - x1)
    bh = max(1.0, y2 - y1)
    w_f, h_f = float(img_w), float(img_h)
    return (
        (y2 / h_f) >= bottom_y2_ratio
        and (bw / w_f) >= min_width_ratio
        and (bh / h_f) <= max_height_ratio
        and (x1 / w_f) <= center_left_max
        and (x2 / w_f) >= center_right_min
        and (bw / bh) >= min_aspect_ratio
        and ((bw * bh) / (w_f * h_f)) >= min_area_ratio
    )


class EgoHoodReflectionFilter:
    """Conservative geometric + optional cross-frame static filter for dashcam ego-hood/windshield FPs."""

    def __init__(
        self,
        *,
        enabled: bool = True,
        min_static_frames: int = 3,
        relaxed_aspect_ratio: float = 2.8,
        static_iou_thr: float = 0.70,
        static_dx_ratio: float = 0.04,
    ):
        self.enabled = bool(enabled)
        self.min_static_frames = max(1, int(min_static_frames))
        self.relaxed_aspect_ratio = float(relaxed_aspect_ratio)
        self.static_iou_thr = float(static_iou_thr)
        self.static_dx_ratio = float(static_dx_ratio)
        self._prev_candidates: list[dict] = []

    def reset(self) -> None:
        self._prev_candidates.clear()

    def filter_frame(self, objects_2d: list[dict], img_w: int, img_h: int) -> tuple[list[dict], int]:
        if not self.enabled:
            return objects_2d, 0
        kept: list[dict] = []
        dropped = 0
        next_candidates: list[dict] = []
        w_f = max(1.0, float(img_w))

        for det in objects_2d:
            if is_ego_hood_geometry(det, img_w, img_h):
                dropped += 1
                continue
            # Secondary path: catch slightly taller windshield glare that stays anchored across frames.
            if is_ego_hood_geometry(
                det, img_w, img_h,
                max_height_ratio=0.45,
                min_aspect_ratio=self.relaxed_aspect_ratio,
                min_area_ratio=0.09,
            ):
                bb = [float(v) for v in det['bbox_xyxy']]
                xc = 0.5 * (bb[0] + bb[2])
                streak = 1
                for prev in self._prev_candidates:
                    if bbox_iou(prev['bbox'], bb) >= self.static_iou_thr and abs(xc - prev['xc']) / w_f <= self.static_dx_ratio:
                        streak = max(streak, prev['streak'] + 1)
                next_candidates.append({'bbox': bb, 'xc': xc, 'streak': streak})
                if streak >= self.min_static_frames:
                    dropped += 1
                    continue
            kept.append(det)

        self._prev_candidates = next_candidates
        return kept, dropped


class DualModeVideoPerception:
    """Unified dual-mode engine for arbitrary Chinese/KITTI monocular driving videos."""

    def __init__(
        self,
        mode: str = 'realtime',
        device: str | None = None,
        conf: float = 0.18,
        detector_profile: str = 'china_general',
        use_metric_depth: bool = True,
        realtime_lane_model: str = 'segformer_b4',
        depth_interval: int | None = None,
        depth_backend: str = 'da2_metric_small',
        enable_temporal_filter: bool = True,
        coast_frames: int = 3,
        filter_ego_hood: bool | None = None,
        enable_lane_temporal_fusion: bool = True,
        lane_coast_frames: int = 3,
        lane_interval: int | None = None,
        enable_env_cloud: bool = True,
        render_coasted_objects: bool = False,
    ):
        if mode not in ('realtime', 'high_quality'):
            raise ValueError(f'Unsupported mode: {mode}')
        if detector_profile not in ('china_general', 'kitti_locked'):
            raise ValueError(f'Unsupported detector_profile: {detector_profile}')
        if realtime_lane_model not in ('segformer_b4', 'segformer_b2'):
            raise ValueError(f'Unsupported realtime_lane_model: {realtime_lane_model}')
        if depth_backend not in SUPPORTED_DEPTH_BACKENDS:
            raise ValueError(f'Unsupported depth_backend: {depth_backend}')
        import torch

        self.mode = mode
        self.conf = float(conf)
        self.detector_profile = detector_profile
        self.use_metric_depth = bool(use_metric_depth)
        self.realtime_lane_model = realtime_lane_model
        self.depth_backend = depth_backend
        self.enable_temporal_filter = bool(enable_temporal_filter)
        self.coast_frames = max(0, int(coast_frames))
        self.enable_lane_temporal_fusion = bool(enable_lane_temporal_fusion)
        self.lane_coast_frames = max(0, int(lane_coast_frames))
        if lane_interval is None:
            self.lane_interval = 2 if (mode == 'realtime' and self.enable_lane_temporal_fusion) else 1
        else:
            self.lane_interval = max(1, int(lane_interval))
        self.enable_env_cloud = bool(enable_env_cloud)
        self.render_coasted_objects = bool(render_coasted_objects)
        # Auto-enable hood reflection filter for dashcam profile; default off for roof-mounted KITTI.
        self.filter_ego_hood = (detector_profile == 'china_general') if filter_ego_hood is None else bool(filter_ego_hood)
        if depth_interval is None:
            self.depth_interval = 3 if (mode == 'realtime' and depth_backend == 'da2_metric_small') else 1
        else:
            self.depth_interval = max(1, int(depth_interval))
        if device is None or device == 'auto':
            self.device = 'cuda' if torch.cuda.is_available() else 'cpu'
        else:
            self.device = device
        self._yolo_primary = None
        self._yolo_cyclist = None
        self._active_profile = None
        self._active_obj_label = ''
        self._lane_rt_day = None
        self._lane_rt_day_fp16 = False
        self._lane_rt_night = None
        self._lane_hq = None
        self._depth_estimator = None
        self._depth_backend_active = 'none'
        self._depth_fallback_reason: str | None = None
        self._depth_cache: np.ndarray | None = None
        self._depth_cache_meta: tuple[tuple[int, int], float] | None = None
        self._depth_frame_idx = 0
        self.last_peak_vram_mb: float | None = None
        self._loaded = False

    def _ensure_loaded(self) -> None:
        if self._loaded:
            return
        import torch

        os.environ.setdefault('YOLO_CONFIG_DIR', str(ROOT / 'outputs/video_perception/.ultralytics'))
        os.environ.setdefault('MPLCONFIGDIR', str(ROOT / 'outputs/video_perception/.matplotlib'))
        from ultralytics import YOLO

        use_half = self.device == 'cuda'
        if self.device == 'cuda' and torch.cuda.is_available():
            torch.backends.cudnn.benchmark = True

        # 1. Object Detector
        y26_path = resolve_yolo26_weights('s' if self.mode == 'realtime' else 'm') if self.detector_profile == 'china_general' else None
        if y26_path is not None:
            self._yolo_primary = YOLO(str(y26_path))
            self._yolo_cyclist = None
            self._active_profile = 'china_general'
            self._active_obj_label = f"YOLO26{y26_path.stem[-1].lower()}"
        elif self.mode == 'realtime':
            self._yolo_primary = YOLO(str(YOLOV8S_WEIGHTS))
            self._yolo_cyclist = None
            self._active_profile = 'kitti_locked'
            self._active_obj_label = 'YOLOv8s-KITTI'
        else:
            if YOLO11M_WEIGHTS.is_file():
                self._yolo_primary = YOLO(str(YOLO11M_WEIGHTS))
                self._yolo_cyclist = YOLO(str(YOLOV8S_WEIGHTS))
                self._active_obj_label = 'YOLO11m+v8s-KITTI'
            else:
                self._yolo_primary = YOLO(str(YOLOV8S_WEIGHTS))
                self._yolo_cyclist = None
                self._active_obj_label = 'YOLOv8s-KITTI'
            self._active_profile = 'kitti_locked'

        # 2. Lane Detector
        if self.mode == 'realtime':
            from src.models.lane_segformer import (
                SegFormerLaneDetector,
                resolve_default_b4_config_dir,
                resolve_default_b4_weights_path,
                resolve_default_config_dir,
                resolve_default_weights_path,
            )

            b4_w, b4_c = resolve_default_b4_weights_path(), resolve_default_b4_config_dir()
            b2_w, b2_c = resolve_default_weights_path(), resolve_default_config_dir()
            choices = (
                [('segformer_b2', b2_w, b2_c), ('segformer_b4', b4_w, b4_c)]
                if self.realtime_lane_model == 'segformer_b2'
                else [('segformer_b4', b4_w, b4_c), ('segformer_b2', b2_w, b2_c)]
            )
            self._lane_rt_day = ('none', None)
            for name, w_path, c_dir in choices:
                if w_path.is_file() and (c_dir / 'config.json').is_file():
                    det = SegFormerLaneDetector(weights_path=w_path, config_dir=c_dir, device=self.device, use_fp16=use_half)
                    if use_half:
                        # Convert realtime-only SegFormer instance weights to true FP16 for ~22% lower latency
                        det.model.half()
                        self._lane_rt_day_fp16 = True
                    self._lane_rt_day = (name, det)
                    break
        else:
            self._lane_hq = AdaptiveLaneDetector(device=self.device)

        # 3. Metric Depth Estimator (pluggable backend + graceful CPU/default fallback)
        if self.use_metric_depth:
            try:
                est, active_name, fb_reason = create_depth_estimator(
                    self.depth_backend,
                    device=self.device,
                    use_fp16=use_half,
                    allow_fallback=True,
                )
                self._depth_estimator = est
                self._depth_backend_active = active_name
                self._depth_fallback_reason = fb_reason
            except RuntimeError as exc:
                if torch.cuda.is_available():
                    torch.cuda.empty_cache()
                try:
                    est, active_name, fb_reason = create_depth_estimator(
                        'da2_metric_small', device='cpu', use_fp16=False, allow_fallback=False,
                    )
                    self._depth_estimator = est
                    self._depth_backend_active = active_name
                    self._depth_fallback_reason = f'CUDA load failed ({exc}); using da2_metric_small on CPU'
                except FileNotFoundError as fnf:
                    self._depth_estimator = None
                    self._depth_backend_active = 'none'
                    self._depth_fallback_reason = str(fnf)
            except FileNotFoundError as fnf:
                self._depth_estimator = None
                self._depth_backend_active = 'none'
                self._depth_fallback_reason = str(fnf)
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
        self._loaded = True

    def _get_rt_night_lane(self):
        if self._lane_rt_night is None:
            import torch
            import tools.run_clrernet_cpu as rc

            model, _ = rc.load_model(rc.WEIGHTS)
            model.eval()
            use_cuda = self.device == 'cuda' and torch.cuda.is_available()
            if use_cuda:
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
                    self._lane_rt_night = (model, rc, 'cuda')
                    return self._lane_rt_night
                except RuntimeError:
                    model.to('cpu').eval()
                    torch.cuda.empty_cache()
            self._lane_rt_night = (model, rc, 'cpu')
        return self._lane_rt_night

    def _predict_rt_night(self, work_img: np.ndarray) -> list:
        import torch

        model, rc, backend = self._get_rt_night_lane()
        if backend == 'cuda':
            try:
                test = model.bbox_head.test_cfg
                crop = round(work_img.shape[0] * test.cut_height / test.ori_img_h)
                resized = cv2.resize(work_img[crop:], (model.bbox_head.img_w, model.bbox_head.img_h))
                inp = torch.from_numpy(resized).permute(2, 0, 1).unsqueeze(0).to('cuda').float().div_(255)
                with torch.inference_mode(), torch.amp.autocast('cuda', enabled=True):
                    raw = model.bbox_head(model.neck(model.backbone(inp)))[-1]
                if isinstance(raw, dict):
                    raw = {k: (v.float() if torch.is_tensor(v) else v) for k, v in raw.items()}
                elif isinstance(raw, (list, tuple)):
                    raw = [v.float() if torch.is_tensor(v) else v for v in raw]
                return rc.decoded_lines(model, raw, crop, work_img.shape)
            except RuntimeError:
                model.to('cpu').eval()
                if torch.cuda.is_available():
                    torch.cuda.empty_cache()
                self._lane_rt_night = (model, rc, 'cpu')
        return rc.predict(model, work_img)

    def _infer_segformer_rt_fast(self, det, frame_bgr: np.ndarray, prob_thr: float = 0.55) -> list[dict]:
        """Run realtime SegFormer with true FP16 weights and torch.inference_mode."""
        import torch
        import torch.nn.functional as F
        from src.models.lane_mapillary import decode_lane_segments

        orig_h, orig_w = frame_bgr.shape[:2]
        work_w, work_h = det.WORKING_SIZE
        if (orig_w, orig_h) != (work_w, work_h):
            work_img = cv2.resize(frame_bgr, (work_w, work_h), interpolation=cv2.INTER_AREA)
            sx, sy = orig_w / float(work_w), orig_h / float(work_h)
        else:
            work_img = frame_bgr
            sx, sy = 1.0, 1.0

        x = det.preprocess(work_img).to(device=det.device, dtype=torch.float16, non_blocking=False)
        with torch.inference_mode():
            logits = det.model(pixel_values=x).logits
            logits = F.interpolate(logits.float(), size=(work_h, work_w), mode='bilinear', align_corners=False)
            prob = torch.sigmoid(logits)[0, 0].cpu().numpy().astype(np.float32)

        lines = decode_lane_segments(
            prob >= float(prob_thr),
            lane_prob=prob,
            image_bgr=work_img,
            return_meta=True,
        )
        for item in lines:
            item['source'] = 'segformer_rt_512x960'
            if sx != 1.0 or sy != 1.0:
                item['points'] = [[round(p[0] * sx, 2), round(p[1] * sy, 2)] for p in item['points']]
        return lines

    def model_info(self) -> dict:
        if self._depth_estimator is not None:
            label_map = {
                'da2_metric_small': 'Depth-Anything-V2-Metric-Small',
                'mvda_small': 'Metric-Video-Depth-Anything-Small',
            }
            active = getattr(self._depth_estimator, 'backend_name', self._depth_backend_active)
            depth_desc = f"{label_map.get(active, active)} ({self._depth_estimator.device.type})"
        else:
            depth_desc = 'IPM flat-ground fallback'
        lane_desc = (
            f"{self._lane_rt_day[0] if self._lane_rt_day else self.realtime_lane_model} (day) / CLRerNet (night)"
            if self.mode == 'realtime'
            else 'Stage 9 AdaptiveLaneDetector 5-model (0.7500 day / 0.7532 night)'
        )
        info = {
            'mode': self.mode,
            'detector_profile': self._active_profile or self.detector_profile,
            'object_model': self._active_obj_label or self.detector_profile,
            'lane_model': lane_desc,
            'depth_model': depth_desc,
            'depth_backend': self._depth_backend_active if self._depth_estimator is not None else self.depth_backend,
            'depth_interval': self.depth_interval,
            'temporal_filter': self.enable_temporal_filter,
            'coast_frames': self.coast_frames if self.enable_temporal_filter else 0,
            'lane_temporal_fusion': self.enable_lane_temporal_fusion,
            'lane_coast_frames': self.lane_coast_frames if self.enable_lane_temporal_fusion else 0,
            'lane_interval': self.lane_interval,
            'enable_env_cloud': self.enable_env_cloud,
            'ego_hood_filter': self.filter_ego_hood,
            'device': self.device,
        }
        if self._depth_fallback_reason:
            info['depth_fallback_reason'] = self._depth_fallback_reason
        return info

    def reset_depth_cache(self) -> None:
        self._depth_cache = None
        self._depth_cache_meta = None
        self._depth_frame_idx = 0
        if self._depth_estimator is not None and hasattr(self._depth_estimator, 'reset_state'):
            self._depth_estimator.reset_state()

    def infer_depth(self, frame_bgr: np.ndarray, *, frame_index: int | None = None) -> np.ndarray | None:
        if self._depth_estimator is None:
            return None
        idx = self._depth_frame_idx if frame_index is None else int(frame_index)
        self._depth_frame_idx = idx + 1
        shape_key = (int(frame_bgr.shape[0]), int(frame_bgr.shape[1]))
        mean_luma = float(frame_bgr[::8, ::8].mean())
        scene_cut = (
            self._depth_cache_meta is None
            or self._depth_cache_meta[0] != shape_key
            or abs(mean_luma - self._depth_cache_meta[1]) > 25.0
        )
        if scene_cut and self._depth_cache_meta is not None and hasattr(self._depth_estimator, 'reset_state'):
            # Prevent streaming video depth caches from bleeding across hard cuts / day-night jumps.
            self._depth_estimator.reset_state()
        need_refresh = self._depth_cache is None or scene_cut or (idx % self.depth_interval == 0)
        if not need_refresh:
            return self._depth_cache
        try:
            dmap = self._depth_estimator.infer_depth_meters(frame_bgr)
        except RuntimeError:
            self._depth_estimator.to_cpu_fallback()
            dmap = self._depth_estimator.infer_depth_meters(frame_bgr)
        self._depth_cache = dmap
        self._depth_cache_meta = (shape_key, mean_luma)
        return dmap

    def detect_objects(self, frame_bgr: np.ndarray) -> list[dict]:
        self._ensure_loaded()
        use_half = self.device == 'cuda'
        if self._active_profile == 'china_general':
            imgsz = 640 if self.mode == 'realtime' else 960
            res, = self._yolo_primary.predict(
                frame_bgr, device=self.device, imgsz=imgsz, conf=self.conf,
                iou=0.65, half=use_half, max_det=200, classes=list(COCO_ROAD_IDS), verbose=False,
            )
            raw = [
                {'coco_id': int(c), 'confidence': float(s), 'bbox_xyxy': b}
                for b, s, c in zip(res.boxes.xyxy.cpu().tolist(), res.boxes.conf.cpu().tolist(), res.boxes.cls.cpu().tolist())
            ]
            return map_coco_to_song_classes(raw, min_conf=self.conf)

        if self.mode == 'realtime' or self._yolo_cyclist is None:
            imgsz = 640 if self.mode == 'realtime' else 1024
            res, = self._yolo_primary.predict(
                frame_bgr, device=self.device, imgsz=imgsz, conf=self.conf,
                iou=0.70, half=use_half, max_det=200, verbose=False,
            )
            return [
                {'class': CLASSES[int(c)], 'confidence': float(s), 'bbox_xyxy': [round(float(v), 2) for v in b]}
                for b, s, c in zip(res.boxes.xyxy.cpu().tolist(), res.boxes.conf.cpu().tolist(), res.boxes.cls.cpu().tolist())
                if 0 <= int(c) < len(CLASSES)
            ]

        res_p, = self._yolo_primary.predict(
            frame_bgr, device=self.device, imgsz=1280, conf=self.conf,
            iou=0.70, half=use_half, max_det=200, verbose=False,
        )
        objs = [
            {'class': CLASSES[int(c)], 'confidence': float(s), 'bbox_xyxy': [round(float(v), 2) for v in b]}
            for b, s, c in zip(res_p.boxes.xyxy.cpu().tolist(), res_p.boxes.conf.cpu().tolist(), res_p.boxes.cls.cpu().tolist())
            if int(c) in (0, 1)
        ]
        res_c, = self._yolo_cyclist.predict(
            frame_bgr, device=self.device, imgsz=1024, conf=self.conf,
            iou=0.70, half=use_half, max_det=100, verbose=False,
        )
        objs.extend(
            {'class': CLASSES[int(c)], 'confidence': float(s), 'bbox_xyxy': [round(float(v), 2) for v in b]}
            for b, s, c in zip(res_c.boxes.xyxy.cpu().tolist(), res_c.boxes.conf.cpu().tolist(), res_c.boxes.cls.cpu().tolist())
            if int(c) == 2
        )
        return objs

    def detect_lanes(self, frame_bgr: np.ndarray) -> dict:
        self._ensure_loaded()
        if self.mode == 'high_quality':
            res = self._lane_hq.detect(frame_bgr)
            return {
                'lines': res.get('lines', []),
                'route': res.get('route', 'mapillary'),
                'lighting': res.get('lighting', classify_lighting(frame_bgr)),
            }

        lighting = classify_lighting(frame_bgr)
        if lighting['is_night']:
            oh, ow = frame_bgr.shape[:2]
            work_w, work_h = 960, 540
            work_img = cv2.resize(frame_bgr, (work_w, work_h), interpolation=cv2.INTER_AREA) if (ow, oh) != (work_w, work_h) else frame_bgr
            sx, sy = ow / float(work_w), oh / float(work_h)
            raw_pts = self._predict_rt_night(work_img)
            lines = [
                {'points': [[round(float(x) * sx, 2), round(float(y) * sy, 2)] for x, y in pts], 'score': 1.0, 'source': 'clrernet_night'}
                for pts in raw_pts
            ]
            return {'lines': lines, 'route': 'clrernet', 'lighting': lighting}

        rt_name, rt_det = self._lane_rt_day
        if rt_det is None:
            return {'lines': [], 'route': 'none', 'lighting': lighting}
        if self._lane_rt_day_fp16:
            return {'lines': self._infer_segformer_rt_fast(rt_det, frame_bgr, prob_thr=0.55), 'route': rt_name, 'lighting': lighting}
        res = rt_det.detect(frame_bgr, prob_thr=0.55)
        return {'lines': res.get('lines', []), 'route': rt_name, 'lighting': lighting}

    def iter_process_video(self, source_path: Path | str, max_frames: int | None = None):
        self._ensure_loaded()
        self.reset_depth_cache()
        cap = cv2.VideoCapture(str(source_path))
        if not cap.isOpened():
            raise ValueError(f'无法读取视频：{source_path}')
        reader = None
        try:
            fps = float(cap.get(cv2.CAP_PROP_FPS) or 15.0)
            if not np.isfinite(fps) or fps <= 0:
                fps = 15.0
            total_raw = int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
            total = min(total_raw, max_frames) if (max_frames and total_raw > 0) else (max_frames or total_raw or None)

            reader = _AsyncVideoReader(cap, max_frames=max_frames, queue_size=4)
            ok, frame = reader.read()
            if not ok or frame is None:
                raise ValueError('视频没有可解码的画面。')
            h, w = frame.shape[:2]
            import torch

            if self.device == 'cuda' and torch.cuda.is_available():
                torch.cuda.reset_peak_memory_stats()
            projector = MonocularGroundProjector(w, h)
            tracker = SimpleBEVTracker(
                enable_temporal_filter=self.enable_temporal_filter,
                max_age=max(3, self.coast_frames),
                coast_frames=(self.coast_frames if self.render_coasted_objects else 0),
            )
            hood_filter = EgoHoodReflectionFilter(enabled=self.filter_ego_hood)
            cipv_estimator = CIPVRiskEstimator(
                fps=fps,
                speed_ema_alpha=0.25,
                vel_window_s=0.45,
                min_vel_span_s=0.20,
                max_abs_rel_speed_mps=18.0,
                warning_debounce_frames=4,
                max_warning_dist_m=28.0,
            )
            lane_smoother = LaneTemporalSmoother(
                enabled=self.enable_lane_temporal_fusion,
                coast_frames=self.lane_coast_frames,
            )
            prev_path = None
            prev_thumb = None
            last_lane_res: dict | None = None
            last_lane_is_night: bool | None = None
            t_start = time.perf_counter()
            idx = 0

            while ok and frame is not None:
                t0 = time.perf_counter()
                cur_thumb = cv2.resize(cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY), (32, 18)).astype(np.float32)
                scene_cut = prev_thumb is not None and float(np.mean(np.abs(cur_thumb - prev_thumb))) > 28.0
                if scene_cut:
                    # Hard scene cut (e.g., spliced clips): flush stale lane tracks so old lanes never bleed over new scenes.
                    lane_smoother.reset()
                    prev_path = None
                    last_lane_res = None
                prev_thumb = cur_thumb
                raw_objects_2d = self.detect_objects(frame)
                objects_2d, hood_dropped = hood_filter.filter_frame(raw_objects_2d, w, h)
                cur_lighting = classify_lighting(frame)
                lighting_flip = last_lane_is_night is not None and bool(cur_lighting['is_night']) != last_lane_is_night
                need_lane = (
                    last_lane_res is None
                    or scene_cut
                    or lighting_flip
                    or self.lane_interval <= 1
                    or (idx % self.lane_interval == 0)
                )
                if need_lane:
                    lane_res = self.detect_lanes(frame)
                    last_lane_res = lane_res
                    last_lane_is_night = bool(lane_res['lighting'].get('is_night'))
                else:
                    lane_res = last_lane_res
                depth_map = self.infer_depth(frame, frame_index=idx)
                env_depth_b64 = ''
                env_rgb_b64 = ''
                if self.enable_env_cloud and depth_map is not None:
                    env_depth_b64, env_rgb_b64 = encode_realtime_env_rgbd(frame, depth_map, objects_2d)
                lanes_2d = [ln['points'] if isinstance(ln, dict) else ln for ln in lane_res['lines']]
                objects_3d = tracker.update(objects_2d, projector, depth_map=depth_map)
                raw_lanes_3d = []
                raw_lanes_2d_src = []
                for pts in lanes_2d:
                    segs = projector.project_lane(pts, depth_map=depth_map)
                    for seg in segs:
                        raw_lanes_3d.append(seg)
                        raw_lanes_2d_src.append(pts)
                lanes_3d = lane_smoother.update(raw_lanes_3d, lanes_2d=raw_lanes_2d_src)
                if lane_smoother.last_coasted_lanes_2d:
                    lanes_2d = list(lanes_2d) + list(lane_smoother.last_coasted_lanes_2d)
                ego_path = estimate_ego_path(lanes_3d, prev_path)
                prev_path = ego_path
                cipv, track_risks = cipv_estimator.update(
                    idx,
                    objects_3d,
                    ego_path,
                    active_track_ids=tracker.last_active_track_ids,
                    lanes_3d=lanes_3d,
                )
                for obj in objects_2d:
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

                dt_ms = (time.perf_counter() - t0) * 1000.0
                proc_fps = (idx + 1) / max(1e-6, time.perf_counter() - t_start)
                annotated = draw_annotated_frame(
                    frame, objects_2d, lanes_2d, lane_res['lighting'], proc_fps, self.mode,
                    detector_label=self._active_obj_label,
                    depth_active=(depth_map is not None),
                    cipv=cipv,
                )

                pip_w = min(640, w)
                pip_h = max(1, int(round(h * pip_w / w)))
                pip = cv2.resize(annotated, (pip_w, pip_h), interpolation=cv2.INTER_AREA) if pip_w != w else annotated
                ok_jpg, buf = cv2.imencode('.jpg', pip, [int(cv2.IMWRITE_JPEG_QUALITY), 75])
                jpg_b64 = base64.b64encode(buf).decode('ascii') if ok_jpg else ''

                vis_objs = [o for o in objects_2d if o.get('track_id') is not None or float(o.get('confidence', 0.0)) >= 0.25]
                frame_counts = Counter(o['class'] for o in vis_objs)
                out_item = {
                    'frame_index': idx,
                    'total_frames': total,
                    'fps': round(fps, 3),
                    'timestamp_s': round(idx / fps, 4),
                    'frame_ms': round(dt_ms, 1),
                    'processing_fps': round(proc_fps, 2),
                    'annotated_bgr': annotated,
                    'annotated_jpeg_b64': jpg_b64,
                    'objects_2d': vis_objs,
                    'objects_3d': objects_3d,
                    'lanes_2d': lanes_2d,
                    'lanes_3d': lanes_3d,
                    'ego_path': ego_path,
                    'cipv': cipv,
                    'lighting': lane_res['lighting'],
                    'route': lane_res['route'],
                    'depth_active': depth_map is not None,
                    'ego_hood_dropped': int(hood_dropped),
                    'active_tracks': len(tracker._tracks),
                    'cipv_history_size': len(cipv_estimator._history),
                    'lane_tracks_active': len(lane_smoother._tracks),
                    'lanes_coasted': int(lane_smoother.last_coasted_count),
                    'lane_refreshed': bool(need_lane),
                    'counts': {c: int(frame_counts.get(c, 0)) for c in CLASSES},
                    'mode': self.mode,
                }
                if env_depth_b64:
                    out_item['env_depth_b64'] = env_depth_b64
                    out_item['env_rgb_b64'] = env_rgb_b64
                    out_item['env_grid'] = [128, 72]
                    out_item['z_range'] = [2.8, 85.0]
                yield out_item
                idx += 1
                if max_frames is not None and idx >= max_frames:
                    break
                ok, frame = reader.read()
        finally:
            if reader is not None:
                reader.close()
            import torch

            if self.device == 'cuda' and torch.cuda.is_available():
                self.last_peak_vram_mb = round(torch.cuda.max_memory_allocated() / 1048576.0, 1)
            else:
                self.last_peak_vram_mb = None
            cap.release()

    def export_video_bundle(
        self,
        source_path: Path | str,
        output_dir: Path | str,
        *,
        max_frames: int | None = None,
        progress_cb=None,
    ) -> dict:
        source_p = Path(source_path)
        out_p = Path(output_dir)
        out_p.mkdir(parents=True, exist_ok=True)
        video_p = out_p / 'annotated.mp4'
        jsonl_p = out_p / 'frames.jsonl'
        html_p = out_p / 'reality_view.html'
        summary_p = out_p / 'summary.json'

        writer = None
        replay_frames = []
        seen = Counter({c: 0 for c in CLASSES})
        lane_total = 0
        hood_dropped_total = 0
        cipv_frames = 0
        caution_frames = 0
        warning_frames = 0
        max_active_tracks = 0
        max_cipv_history = 0
        max_lane_tracks = 0
        lanes_coasted_total = 0
        fps_out = 15.0
        size_out = None
        n_frames = 0
        t_start = time.perf_counter()

        try:
            for item in self.iter_process_video(source_p, max_frames=max_frames):
                ann = item['annotated_bgr']
                h, w = ann.shape[:2]
                if writer is None:
                    fps_out = float(item['fps'] or 15.0)
                    size_out = (w, h)
                    writer = _AsyncBundleWriter(video_p, jsonl_p, fps_out, size_out, queue_size=8)
                n_frames += 1
                seen.update(item['counts'])
                lane_total += len(item['lanes_2d'])
                hood_dropped_total += int(item.get('ego_hood_dropped', 0))
                cipv_obj = item.get('cipv') or {}
                if cipv_obj.get('has_cipv'):
                    cipv_frames += 1
                    if cipv_obj.get('risk_level') == 'caution':
                        caution_frames += 1
                    elif cipv_obj.get('risk_level') == 'warning':
                        warning_frames += 1
                max_active_tracks = max(max_active_tracks, int(item.get('active_tracks', 0)))
                max_cipv_history = max(max_cipv_history, int(item.get('cipv_history_size', 0)))
                max_lane_tracks = max(max_lane_tracks, int(item.get('lane_tracks_active', 0)))
                lanes_coasted_total += int(item.get('lanes_coasted', 0))
                line_str = json.dumps({
                    'frame_index': item['frame_index'],
                    'timestamp_s': item['timestamp_s'],
                    'frame_ms': item['frame_ms'],
                    'route': item['route'],
                    'depth_active': item['depth_active'],
                    'ego_hood_dropped': item.get('ego_hood_dropped', 0),
                    'lighting': item['lighting'],
                    'objects_2d': item['objects_2d'],
                    'objects_3d': item['objects_3d'],
                    'lanes_2d': item['lanes_2d'],
                    'lanes_3d': item['lanes_3d'],
                    'ego_path': item['ego_path'],
                    'cipv': cipv_obj,
                }, ensure_ascii=False) + '\n'
                writer.write(ann, line_str)
                frame_entry = {
                    'id': f"{item['frame_index']:06d}",
                    'raw': item['frame_index'],
                    'objects': item['objects_3d'],
                    'lanes': item['lanes_3d'],
                    'ego_path': item['ego_path'],
                    'cipv': cipv_obj,
                    'lighting': item['lighting'],
                    'route': item['route'],
                    'depth_active': item['depth_active'],
                    'counts': item['counts'],
                    'image': item['annotated_jpeg_b64'],
                }
                if item.get('env_depth_b64'):
                    frame_entry['env_depth_b64'] = item['env_depth_b64']
                    frame_entry['env_rgb_b64'] = item.get('env_rgb_b64', '')
                    frame_entry['env_grid'] = item.get('env_grid', [128, 72])
                    frame_entry['z_range'] = item.get('z_range', [2.8, 85.0])
                replay_frames.append(frame_entry)
                if progress_cb is not None:
                    progress_cb(item, dict(seen), lane_total)
        finally:
            if writer is not None:
                writer.close()

        duration = max(1e-6, time.perf_counter() - t_start)
        summary = {
            'mode': self.mode,
            'frames': n_frames,
            'input_file': source_p.name,
            'output_size': list(size_out) if size_out else None,
            'playback_fps': round(fps_out, 3),
            'processing_fps': round(n_frames / duration, 2),
            'elapsed_s': round(duration, 3),
            'peak_vram_mb': self.last_peak_vram_mb,
            'temporal_filter': self.enable_temporal_filter,
            'coast_frames': self.coast_frames if self.enable_temporal_filter else 0,
            'lane_temporal_fusion': self.enable_lane_temporal_fusion,
            'lane_coast_frames': self.lane_coast_frames if self.enable_lane_temporal_fusion else 0,
            'lane_interval': self.lane_interval,
            'enable_env_cloud': self.enable_env_cloud,
            'lanes_coasted_total': int(lanes_coasted_total),
            'max_lane_tracks': int(max_lane_tracks),
            'ego_hood_filter': self.filter_ego_hood,
            'ego_hood_filtered': int(hood_dropped_total),
            'cipv_frames': int(cipv_frames),
            'caution_frames': int(caution_frames),
            'warning_frames': int(warning_frames),
            'max_active_tracks': int(max_active_tracks),
            'max_cipv_history': int(max_cipv_history),
            'class_counts': {c: int(seen.get(c, 0)) for c in CLASSES},
            'lane_segments': int(lane_total),
            'model_info': self.model_info(),
            'files': {
                'annotated_mp4': 'annotated.mp4',
                'reality_view_html': 'reality_view.html',
                'frames_jsonl': 'frames.jsonl',
                'summary_json': 'summary.json',
            },
        }
        summary_p.write_text(json.dumps(summary, ensure_ascii=False, indent=2) + '\n', encoding='utf-8')

        if REALITY_TEMPLATE.is_file():
            polish_replay_frames(replay_frames)
            aspect = round(size_out[0] / max(1, size_out[1]), 4) if size_out else round(16.0 / 9.0, 4)
            packet = {
                'drive': source_p.stem,
                'source': 'monocular_video',
                'mode': self.mode,
                'model_info': summary['model_info'],
                'fps': round(fps_out, 2),
                'env_cam': {'fov_deg': 62.0, 'cam_h': 1.45, 'horizon': 0.44, 'aspect': aspect},
                'frames': replay_frames,
            }
            html_p.write_text(render_reality_view_html(packet), encoding='utf-8')
        return summary


def backfill_oncoming_headings(replay_frames: list[dict]) -> int:
    """Retroactively align warmup & full-trajectory headings of confirmed oncoming car tracks."""
    oncoming_tids: set[int] = set()
    track_obs: dict[int, list[tuple[int, float, float]]] = {}
    for fi, fr in enumerate(replay_frames):
        for row in fr.get('objects', ()):
            if len(row) >= 8 and int(row[0]) == 0:
                tid = int(row[7])
                if abs(float(row[6])) > 2.2:
                    oncoming_tids.add(tid)
                track_obs.setdefault(tid, []).append((fi, float(row[1]), float(row[2])))
    # Also detect left-divider fast-closing cars that disappeared before hitting tracker warmup
    for tid, seq in track_obs.items():
        if len(seq) >= 3:
            f_span = max(1, seq[-1][0] - seq[0][0])
            x_avg = sum(s[1] for s in seq) / len(seq)
            dz_rate = (seq[-1][2] - seq[0][2]) / f_span
            if x_avg < -2.4 and dz_rate < -0.30:
                oncoming_tids.add(tid)
    if not oncoming_tids:
        return 0
    patched = 0
    for fr in replay_frames:
        for row in fr.get('objects', ()):
            if len(row) >= 8 and int(row[0]) == 0 and int(row[7]) in oncoming_tids and abs(float(row[6])) <= 1.2:
                road_align = max(-0.35, min(0.35, float(row[6])))
                row[6] = round(math.pi + road_align, 3)
                patched += 1
    return patched


def polish_replay_frames(replay_frames: list[dict]) -> dict:
    """Apply offline zero-VRAM polish: drop 1-frame blips, align oncoming headings, smooth depth spikes."""
    # 1. Remove single-frame low/mid-confidence vehicle blips
    tid_counts: Counter = Counter()
    tid_refs: dict[int, list[tuple[int, list]]] = {}
    for fi, fr in enumerate(replay_frames):
        for row in fr.get('objects', ()):
            if len(row) >= 8:
                tid = int(row[7])
                tid_counts[tid] += 1
                tid_refs.setdefault(tid, []).append((fi, row))

    blip_tids = {
        tid for tid, cnt in tid_counts.items()
        if cnt == 1 and len(tid_refs[tid][0][1]) >= 9 and float(tid_refs[tid][0][1][8]) < 0.78
    }
    blips_dropped = 0
    if blip_tids:
        for fr in replay_frames:
            objs = fr.get('objects', [])
            kept = [r for r in objs if not (len(r) >= 8 and int(r[7]) in blip_tids)]
            blips_dropped += len(objs) - len(kept)
            fr['objects'] = kept

    # 2. Align all frames of confirmed/trajectory-inferred oncoming left-side cars to face ego
    headings_patched = backfill_oncoming_headings(replay_frames)

    # 3. Zero-phase 3-tap median spike rejection + light (0.2, 0.6, 0.2) smoothing on consecutive frames
    smoothed_pts = 0
    for tid, seq in tid_refs.items():
        if tid in blip_tids or len(seq) < 3:
            continue
        orig_x = [float(r[1]) for _, r in seq]
        orig_z = [float(r[2]) for _, r in seq]
        new_x = list(orig_x)
        new_z = list(orig_z)
        for k in range(1, len(seq) - 1):
            if seq[k][0] == seq[k - 1][0] + 1 and seq[k + 1][0] == seq[k][0] + 1:
                mx = sorted((orig_x[k - 1], orig_x[k], orig_x[k + 1]))[1]
                mz = sorted((orig_z[k - 1], orig_z[k], orig_z[k + 1]))[1]
                use_x = mx if abs(orig_x[k] - mx) > 2.2 else orig_x[k]
                use_z = mz if abs(orig_z[k] - mz) > 3.2 else orig_z[k]
                sx = 0.2 * orig_x[k - 1] + 0.6 * use_x + 0.2 * orig_x[k + 1]
                sz = 0.2 * orig_z[k - 1] + 0.6 * use_z + 0.2 * orig_z[k + 1]
                new_x[k] = round(sx, 3)
                new_z[k] = round(sz, 3)
                smoothed_pts += 1
        # Second pass clamps any residual > 3.8 m jump between adjacent frames on endpoints/steps
        for k in range(1, len(seq)):
            if seq[k][0] == seq[k - 1][0] + 1:
                dz = new_z[k] - new_z[k - 1]
                if abs(dz) > 3.8:
                    new_z[k] = round(new_z[k - 1] + math.copysign(3.8, dz), 3)
                dx = new_x[k] - new_x[k - 1]
                if abs(dx) > 2.5:
                    new_x[k] = round(new_x[k - 1] + math.copysign(2.5, dx), 3)
        for (_, row), nx, nz in zip(seq, new_x, new_z):
            row[1] = nx
            row[2] = nz

    return {
        'blips_dropped': blips_dropped,
        'headings_patched': headings_patched,
        'smoothed_pts': smoothed_pts,
    }
