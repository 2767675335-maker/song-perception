"""Lighting-adaptive dual-mode lane detector combining Mapillary Mask2Former (day) and CLRerNet (night)."""
from __future__ import annotations

import cv2
import numpy as np


def classify_lighting(
    bgr_img: np.ndarray,
    *,
    dark_road_thr: float = 52.0,
    dim_sky_thr: float = 72.0,
    dim_road_thr: float = 72.0,
) -> dict:
    """Classify frame lighting using YCrCb luma of upper (sky) and lower (road) regions.

    Thresholds were verified on 43 KITTI daytime frames (road_luma min=55.7) and
    60 CULane night frames (sky_luma max=69.0, road_luma max=67.0).
    """
    y = cv2.cvtColor(bgr_img, cv2.COLOR_BGR2YCrCb)[:, :, 0].astype(np.float32)
    h = y.shape[0]
    sky_luma = float(y[: max(1, int(h * 0.35)), :].mean())
    road_luma = float(y[int(h * 0.45) :, :].mean())
    is_night = (road_luma < dark_road_thr) or (sky_luma < dim_sky_thr and road_luma < dim_road_thr)
    return {
        'is_night': bool(is_night),
        'sky_luma': round(sky_luma, 2),
        'road_luma': round(road_luma, 2),
        'route': 'clrernet' if is_night else 'mapillary',
    }


class AdaptiveLaneDetector:
    """Single-entrypoint lane detector: Mapillary Semantic+Panoptic by day, CLRerNet at night."""

    def __init__(
        self,
        *,
        semantic_dir=None,
        panoptic_dir=None,
        clrernet_weights=None,
        device: str | None = None,
        dark_road_thr: float = 52.0,
        dim_sky_thr: float = 72.0,
        dim_road_thr: float = 72.0,
        day_detector=None,
        night_detector=None,
    ):
        self.semantic_dir = semantic_dir
        self.panoptic_dir = panoptic_dir
        self.clrernet_weights = clrernet_weights
        self.device = device
        self.dark_road_thr = float(dark_road_thr)
        self.dim_sky_thr = float(dim_sky_thr)
        self.dim_road_thr = float(dim_road_thr)
        self._day_detector = day_detector
        self._night_detector = night_detector

    def _get_day_detector(self):
        if self._day_detector is None:
            from src.models.lane_mapillary import MapillaryEnsembleLaneDetector

            self._day_detector = MapillaryEnsembleLaneDetector(
                semantic_dir=self.semantic_dir,
                panoptic_dir=self.panoptic_dir,
                device=self.device,
            )
        return self._day_detector

    def _get_night_detector(self):
        if self._night_detector is None:
            from tools.run_clrernet_cpu import WEIGHTS, load_model, predict as predict_clrernet

            model, _ = load_model(self.clrernet_weights or WEIGHTS)
            model.eval()
            self._night_detector = (model, predict_clrernet)
        return self._night_detector

    def detect(self, bgr_img: np.ndarray) -> dict:
        lighting = classify_lighting(
            bgr_img,
            dark_road_thr=self.dark_road_thr,
            dim_sky_thr=self.dim_sky_thr,
            dim_road_thr=self.dim_road_thr,
        )
        if lighting['is_night']:
            night = self._get_night_detector()
            if callable(night):
                res = night(bgr_img)
                lines = res['lines'] if isinstance(res, dict) else res
            else:
                model, predict_fn = night
                orig_h, orig_w = bgr_img.shape[:2]
                work_size = (960, 540)
                if (orig_w, orig_h) != work_size:
                    work_img = cv2.resize(bgr_img, work_size, interpolation=cv2.INTER_AREA)
                    sx, sy = orig_w / float(work_size[0]), orig_h / float(work_size[1])
                else:
                    work_img = bgr_img
                    sx, sy = 1.0, 1.0
                raw_pts = predict_fn(model, work_img)
                lines = []
                for pts in raw_pts:
                    if sx != 1.0 or sy != 1.0:
                        pts = [[round(float(x) * sx, 2), round(float(y) * sy, 2)] for x, y in pts]
                    lines.append({'points': pts, 'score': 1.0, 'source': 'clrernet_night'})
            return {
                'lines': lines,
                'backend': 'adaptive_lane',
                'route': 'clrernet',
                'lighting': lighting,
                'method': 'AdaptiveLaneDetector -> CLRerNet DLA-34 (night/low-light route)',
                'working_size': [960, 540],
            }

        day_res = self._get_day_detector().detect(bgr_img)
        return {
            'lines': day_res['lines'],
            'backend': 'adaptive_lane',
            'route': 'mapillary',
            'lighting': lighting,
            'method': f"AdaptiveLaneDetector -> {day_res.get('method', 'Mapillary Semantic+Panoptic')}",
            'working_size': day_res.get('working_size', [960, 540]),
        }
