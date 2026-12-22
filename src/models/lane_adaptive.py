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
        segformer_weights=None,
        segformer_config_dir=None,
        use_segformer_veto: bool = True,
        veto_thr: float = 0.20,
        split_thr: float = 0.25,
        split_max_gap: int = 16,
        segformer_b4_weights=None,
        segformer_b4_config_dir=None,
        segformer_b5_weights=None,
        segformer_b5_config_dir=None,
        use_b4_rescue: bool = True,
        b4_mask_thr: float = 0.55,
        b4_rescue_score: float = 0.85,
        device: str | None = None,
        dark_road_thr: float = 52.0,
        dim_sky_thr: float = 72.0,
        dim_road_thr: float = 72.0,
        day_detector=None,
        night_detector=None,
        veto_detector=None,
        rescue_detector=None,
        rescue_b5_detector=None,
    ):
        self.semantic_dir = semantic_dir
        self.panoptic_dir = panoptic_dir
        self.clrernet_weights = clrernet_weights
        self.segformer_weights = segformer_weights
        self.segformer_config_dir = segformer_config_dir
        self.use_segformer_veto = bool(use_segformer_veto)
        self.veto_thr = float(veto_thr)
        self.split_thr = float(split_thr)
        self.split_max_gap = int(split_max_gap)
        self.segformer_b4_weights = segformer_b4_weights
        self.segformer_b4_config_dir = segformer_b4_config_dir
        self.segformer_b5_weights = segformer_b5_weights
        self.segformer_b5_config_dir = segformer_b5_config_dir
        self.use_b4_rescue = bool(use_b4_rescue)
        self.b4_mask_thr = float(b4_mask_thr)
        self.b4_rescue_score = float(b4_rescue_score)
        self.device = device
        self.dark_road_thr = float(dark_road_thr)
        self.dim_sky_thr = float(dim_sky_thr)
        self.dim_road_thr = float(dim_road_thr)
        self._day_detector = day_detector
        self._custom_day_detector = day_detector is not None
        self._night_detector = night_detector
        self._veto_detector = veto_detector
        self._veto_checked = veto_detector is not None
        self._rescue_detector = rescue_detector
        self._rescue_checked = rescue_detector is not None
        self._rescue_b5_detector = rescue_b5_detector
        self._rescue_b5_checked = rescue_b5_detector is not None

    def _get_rescue_b5_detector(self):
        if not self.use_b4_rescue:
            return None
        if self._rescue_b5_detector is not None:
            return self._rescue_b5_detector
        if self._rescue_b5_checked:
            return None
        self._rescue_b5_checked = True
        from src.models.lane_segformer import (
            SegFormerLaneDetector,
            resolve_default_b5_config_dir,
            resolve_default_b5_weights_path,
        )

        cfg_dir = resolve_default_b5_config_dir(self.segformer_b5_config_dir)
        w_path = resolve_default_b5_weights_path(self.segformer_b5_weights)
        if (cfg_dir / 'config.json').is_file() and w_path.is_file():
            self._rescue_b5_detector = SegFormerLaneDetector(
                weights_path=w_path,
                config_dir=cfg_dir,
                device=self.device,
            )
            return self._rescue_b5_detector
        return None

    def _get_rescue_detector(self):
        if not self.use_b4_rescue:
            return None
        if self._rescue_detector is not None:
            return self._rescue_detector
        if self._rescue_checked:
            return None
        self._rescue_checked = True
        from src.models.lane_segformer import (
            SegFormerLaneDetector,
            resolve_default_b4_config_dir,
            resolve_default_b4_weights_path,
        )

        cfg_dir = resolve_default_b4_config_dir(self.segformer_b4_config_dir)
        w_path = resolve_default_b4_weights_path(self.segformer_b4_weights)
        if (cfg_dir / 'config.json').is_file() and w_path.is_file():
            self._rescue_detector = SegFormerLaneDetector(
                weights_path=w_path,
                config_dir=cfg_dir,
                device=self.device,
            )
            return self._rescue_detector
        return None

    def _get_veto_detector(self):
        if not self.use_segformer_veto:
            return None
        if self._veto_detector is not None:
            return self._veto_detector
        if self._veto_checked:
            return None
        self._veto_checked = True
        from src.models.lane_segformer import (
            SegFormerLaneDetector,
            resolve_default_config_dir,
            resolve_default_weights_path,
        )

        cfg_dir = resolve_default_config_dir(self.segformer_config_dir)
        w_path = resolve_default_weights_path(self.segformer_weights)
        if (cfg_dir / 'config.json').is_file() and w_path.is_file():
            self._veto_detector = SegFormerLaneDetector(
                weights_path=w_path,
                config_dir=cfg_dir,
                device=self.device,
            )
            return self._veto_detector
        return None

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

        veto_det = self._get_veto_detector()
        rescue_det = self._get_rescue_detector()
        day_det = self._get_day_detector()
        if rescue_det is not None and not self._custom_day_detector:
            day_res = day_det.detect(bgr_img, return_argmax=True)
        else:
            day_res = day_det.detect(bgr_img)
        argmax_map = day_res.get('argmax_map')
        if veto_det is not None:
            from src.models.lane_segformer import split_and_veto_lines_with_prob_map

            seg_prob = veto_det.infer_prob(bgr_img, out_size=(960, 540))
            lines = split_and_veto_lines_with_prob_map(
                day_res['lines'],
                seg_prob,
                split_thr=self.split_thr,
                max_gap=self.split_max_gap,
                veto_thr=self.veto_thr,
                ksize=7,
                img_size=(bgr_img.shape[1], bgr_img.shape[0]),
            )
            method = (
                f"AdaptiveLaneDetector -> {day_res.get('method', 'Mapillary Semantic+Panoptic')} "
                f"+ SegFormer-B2 valley-split/veto (s={self.split_thr:.2f}, g={self.split_max_gap}, t={self.veto_thr:.2f})"
            )
        else:
            lines = day_res['lines']
            method = f"AdaptiveLaneDetector -> {day_res.get('method', 'Mapillary Semantic+Panoptic')}"

        if rescue_det is not None and argmax_map is not None:
            from src.models.lane_mapillary import decode_lane_segments
            from src.models.lane_segformer import merge_non_overlapping_rescue_lines

            orig_h, orig_w = bgr_img.shape[:2]
            work_size = (960, 540)
            if (orig_w, orig_h) != work_size:
                work_img = cv2.resize(bgr_img, work_size, interpolation=cv2.INTER_AREA)
                sx, sy = orig_w / float(work_size[0]), orig_h / float(work_size[1])
            else:
                work_img = bgr_img
                sx, sy = 1.0, 1.0
            rescue_prob = rescue_det.infer_prob(work_img, out_size=work_size)
            rescue_b5_det = self._get_rescue_b5_detector()
            if rescue_b5_det is not None:
                rescue_prob = 0.5 * (rescue_prob + rescue_b5_det.infer_prob(work_img, out_size=work_size))
                rescue_label = 'SegFormer-B4+B5 rescue'
            else:
                rescue_label = 'SegFormer-B4 rescue'
            b4_lines = decode_lane_segments(
                rescue_prob >= self.b4_mask_thr,
                rescue_prob,
                argmax_map,
                work_img,
                semantic_guard=True,
                max_side_edge_thr=0.15,
                return_meta=True,
            )
            if sx != 1.0 or sy != 1.0:
                base_work = [
                    {**it, 'points': [[p[0] / sx, p[1] / sy] for p in it['points']]}
                    for it in lines
                ]
                merged_work = merge_non_overlapping_rescue_lines(
                    base_work, b4_lines,
                    min_score=self.b4_rescue_score, max_overlap=0.30, tol_px=10.0, img_size=work_size,
                )
                lines = [
                    {**it, 'points': [[round(p[0] * sx, 2), round(p[1] * sy, 2)] for p in it['points']]}
                    for it in merged_work
                ]
            else:
                lines = merge_non_overlapping_rescue_lines(
                    lines, b4_lines,
                    min_score=self.b4_rescue_score, max_overlap=0.30, tol_px=10.0, img_size=work_size,
                )
            method += f' + {rescue_label} (m={self.b4_mask_thr:.2f}, s={self.b4_rescue_score:.2f})'

        return {
            'lines': lines,
            'backend': 'adaptive_lane',
            'route': 'mapillary',
            'lighting': lighting,
            'method': method,
            'working_size': day_res.get('working_size', [960, 540]),
        }
