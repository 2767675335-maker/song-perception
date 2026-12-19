"""Production lane detector wrapping CLRerNet DLA-34 (road_focus) + vehicle mask + paint trim."""
from __future__ import annotations

import hashlib
import os
from pathlib import Path
import sys

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[2]
WORKING_SIZE = (960, 540)
ROAD_FOCUS_CROP = 0.35


def _sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open('rb') as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b''):
            h.update(chunk)
    return h.hexdigest()


def _light_profiles(points: np.ndarray, lightness: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    tangent = np.gradient(points, axis=0)
    normal = tangent[:, ::-1] * np.array([-1.0, 1.0], np.float32)
    normal /= np.linalg.norm(normal, axis=1, keepdims=True).clip(min=0.01)
    offsets = np.arange(-11, 12, dtype=np.float32)
    x, y = (points[:, None, :] + normal[:, None, :] * offsets[None, :, None]).transpose(2, 0, 1)
    return normal, cv2.remap(lightness, x, y, cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)


def _paint_support(fragment: dict, lightness: np.ndarray, contrast: int = 8) -> float:
    _, profiles = _light_profiles(np.asarray(fragment['points'], np.float32), lightness)
    center = profiles[:, 9:14].max(axis=1)
    left = profiles[:, 1:6].mean(axis=1)
    right = profiles[:, 17:22].mean(axis=1)
    return float(np.mean(center - np.maximum(left, right) >= contrast))


def _snap_to_paint(fragment: dict, lightness: np.ndarray, contrast: int = 8) -> dict:
    line = np.asarray(fragment['points'], dtype=np.float32)
    normal, profiles = _light_profiles(line, lightness)
    offsets = np.arange(-5, 6)
    support = np.stack(
        [profiles[:, 11 + s] - np.maximum(profiles[:, 5 + s], profiles[:, 17 + s]) for s in offsets],
        axis=1,
    )
    best = np.argmax(support - 1.5 * np.abs(offsets), axis=1)
    shifts = np.where(support[np.arange(len(line)), best] >= contrast, offsets[best], 0).astype(np.float32)
    shifts = cv2.blur(shifts[None, :], (9, 1)).ravel()
    adjusted = line + normal * shifts[:, None]
    bounds = np.asarray(lightness.shape[::-1]) - 1
    return {**fragment, 'points': adjusted.clip(0, bounds).tolist()}


def rescale_lines(lines: list[dict], src_size: tuple[int, int], dst_size: tuple[int, int]) -> list[dict]:
    """Rescale polyline coordinates from src_size (W, H) to dst_size (W, H)."""
    src_w, src_h = src_size
    dst_w, dst_h = dst_size
    if src_w <= 0 or src_h <= 0 or dst_w <= 0 or dst_h <= 0:
        raise ValueError(f'Invalid image sizes: src={src_size}, dst={dst_size}')
    if (src_w, src_h) == (dst_w, dst_h):
        return [{**item, 'points': [list(pt) for pt in item['points']]} for item in lines]
    sx = dst_w / float(src_w)
    sy = dst_h / float(src_h)
    scaled = []
    for item in lines:
        pts = [[round(float(x) * sx, 2), round(float(y) * sy, 2)] for x, y in item['points']]
        scaled.append({**item, 'points': pts})
    return scaled


class ClrernetLaneDetector:
    """CLRerNet DLA-34 road_focus + YOLOv8s-seg vehicle occlusion mask + paint-support trim."""

    def __init__(
        self,
        contrast: int = 8,
        min_support: float = 0.60,
        max_gap: int = 8,
        weights: str | Path | None = None,
    ):
        tools_dir = str(ROOT / 'tools')
        if tools_dir not in sys.path:
            sys.path.insert(0, tools_dir)
        os.environ.setdefault('YOLO_CONFIG_DIR', str(ROOT / 'outputs/video_perception/.ultralytics'))

        from ultralytics import YOLO
        from evaluate_clrernet_paint_trim import supported_fragments
        from evaluate_clrernet_vehicle_mask import VEHICLES, mask_vehicles, remove_occluded
        from prepare_pointpainting_labels import DEFAULT_SEG_WEIGHTS
        from run_clrernet_cpu import WEIGHTS as CLR_WEIGHTS, load_model, predict

        weights_path = Path(weights) if weights is not None else CLR_WEIGHTS
        self.contrast = int(contrast)
        self.min_support = float(min_support)
        self.max_gap = int(max_gap)
        self.clrernet_weights = weights_path
        self.vehicle_weights = DEFAULT_SEG_WEIGHTS
        self.clrernet_weights_sha256 = _sha256(weights_path)
        self.vehicle_weights_sha256 = _sha256(DEFAULT_SEG_WEIGHTS)

        self.lane_model, _ = load_model(weights=weights_path)
        self.vehicle_model = YOLO(str(DEFAULT_SEG_WEIGHTS))
        self.vehicle_classes = [i for i, name in self.vehicle_model.names.items() if name in VEHICLES]
        self._mask_vehicles = mask_vehicles
        self._remove_occluded = remove_occluded
        self._supported_fragments = supported_fragments
        self._predict_clrernet = predict

    def _road_focus_lines(self, image: np.ndarray) -> list[dict]:
        config = self.lane_model.bbox_head.test_cfg
        original_crop = config.cut_height
        try:
            config.cut_height = round(ROAD_FOCUS_CROP * config.ori_img_h)
            return self._predict_clrernet(self.lane_model, image, with_confidence=True)
        finally:
            config.cut_height = original_crop

    def detect(self, image: np.ndarray) -> dict:
        """Detect visible lane-marking polylines in native image coordinates."""
        if image is None or image.ndim != 3:
            raise ValueError('Expected BGR HxWx3 image')
        native_h, native_w = image.shape[:2]
        work_w, work_h = WORKING_SIZE
        resized = image if (native_w, native_h) == WORKING_SIZE else cv2.resize(
            image, WORKING_SIZE, interpolation=cv2.INTER_AREA
        )
        mask, _ = self._mask_vehicles(self.vehicle_model, resized, self.vehicle_classes)
        lanes = self._road_focus_lines(resized)
        evidence = cv2.cvtColor(resized, cv2.COLOR_BGR2HLS)[:, :, 1].astype(np.float32)
        pieces = [
            _snap_to_paint(part, evidence, self.contrast)
            for line in lanes
            for part in self._supported_fragments(line, evidence, self.contrast, self.max_gap)
        ]
        trimmed = [
            line
            for line in self._remove_occluded(pieces, mask)
            if _paint_support(line, evidence, self.contrast) >= self.min_support
        ]
        lines = rescale_lines(trimmed, WORKING_SIZE, (native_w, native_h))
        return {
            'lines': lines,
            'method': 'clrernet_road_focus_paint_trim',
            'working_size': [work_w, work_h],
            'clrernet_weights_sha256': self.clrernet_weights_sha256,
            'vehicle_weights_sha256': self.vehicle_weights_sha256,
        }
