"""Mask2Former (Mapillary Vistas) semantic lane-marking detector for Song."""
from __future__ import annotations

import os
from pathlib import Path
from typing import Iterable

import cv2
import numpy as np

# Exact Mapillary Vistas 65-class semantic IDs (verified from config.json)
CLASS_CURB = 2
CLASS_BIKE_LANE = 7
CLASS_CROSSWALK_PLAIN = 8
CLASS_CURB_CUT = 9
CLASS_PARKING = 10
CLASS_PEDESTRIAN_AREA = 11
CLASS_RAIL_TRACK = 12
CLASS_ROAD = 13
CLASS_SERVICE_LANE = 14
CLASS_SIDEWALK = 15
CLASS_LANE_CROSSWALK = 23
CLASS_LANE_GENERAL = 24
CLASS_TERRAIN = 29

ROAD_CONTEXT_IDS = (CLASS_ROAD, CLASS_BIKE_LANE, CLASS_SERVICE_LANE, CLASS_LANE_GENERAL)
# Keep CLASS_TERRAIN (grass shoulder) out of NON_ROAD_EDGE_IDS so real painted highway edge lines are preserved.
NON_ROAD_EDGE_IDS = (CLASS_CURB, CLASS_CURB_CUT, CLASS_SIDEWALK, CLASS_PEDESTRIAN_AREA)
CROSSWALK_IDS = (CLASS_CROSSWALK_PLAIN, CLASS_LANE_CROSSWALK)

DEFAULT_MODEL_CANDIDATES = (
    Path('/mnt/c/Users/27676/AI/hf_cache/mask2former-swin-large-mapillary-vistas-semantic'),
    Path(r'C:\Users\27676\AI\hf_cache\mask2former-swin-large-mapillary-vistas-semantic'),
)
DEFAULT_PANOPTIC_CANDIDATES = (
    Path('/mnt/c/Users/27676/AI/hf_cache/mask2former-swin-large-mapillary-vistas-panoptic'),
    Path(r'C:\Users\27676\AI\hf_cache\mask2former-swin-large-mapillary-vistas-panoptic'),
)


def resolve_default_panoptic_dir(model_dir: str | Path | None = None) -> Path | None:
    if model_dir is not None:
        p = Path(model_dir)
        return p if p.is_dir() else None
    env = os.environ.get('MAPILLARY_PANOPTIC_DIR')
    if env:
        p = Path(env)
        return p if p.is_dir() else None
    for cand in DEFAULT_PANOPTIC_CANDIDATES:
        if cand.is_dir():
            return cand
    return None


def resolve_default_model_dir(model_dir: str | Path | None = None) -> Path:
    if model_dir is not None:
        return Path(model_dir)
    env = os.environ.get('MAPILLARY_MODEL_DIR')
    if env:
        return Path(env)
    for cand in DEFAULT_MODEL_CANDIDATES:
        if cand.is_dir():
            return cand
    return DEFAULT_MODEL_CANDIDATES[0]


def _polyline_length(pts: np.ndarray) -> float:
    if len(pts) < 2:
        return 0.0
    return float(np.linalg.norm(np.diff(pts, axis=0), axis=1).sum())


def _smooth_and_subsample(pts: np.ndarray, w: int, h: int, step: int = 3) -> np.ndarray:
    arr = pts.astype(np.float64).copy()
    if len(arr) >= 5:
        # Mild 3-tap smoothing on x only to reduce 1-px centroid quantization jitter
        xs = arr[:, 0].copy()
        arr[1:-1, 0] = 0.25 * xs[:-2] + 0.50 * xs[1:-1] + 0.25 * xs[2:]
    if len(arr) > 2:
        idx = list(range(0, len(arr), step))
        if idx[-1] != len(arr) - 1:
            idx.append(len(arr) - 1)
        arr = arr[idx]
    arr[:, 0] = np.clip(arr[:, 0], 0.0, float(w - 1))
    arr[:, 1] = np.clip(arr[:, 1], 0.0, float(h - 1))
    return arr


def _segment_side_ratios(
    pts: np.ndarray,
    argmax_map: np.ndarray,
    offsets: Iterable[int] = (6, 10, 14),
) -> dict[str, float]:
    """Sample Mapillary semantic classes along and beside a candidate polyline."""
    h, w = argmax_map.shape[:2]
    if len(pts) < 2:
        return {'road_side': 0.0, 'edge_touch': 0.0, 'rail_near': 0.0, 'crosswalk_near': 0.0, 'min_side_road': 0.0}

    dirs = np.gradient(pts, axis=0)
    norms = np.maximum(np.linalg.norm(dirs, axis=1, keepdims=True), 1e-5)
    normals = np.column_stack([-dirs[:, 1], dirs[:, 0]]) / norms

    road_set = set(ROAD_CONTEXT_IDS)
    edge_set = set(NON_ROAD_EDGE_IDS)
    cw_set = set(CROSSWALK_IDS)

    left_road = 0
    right_road = 0
    left_edge = 0
    right_edge = 0
    total_side = 0
    rail_hits = 0
    cw_hits = 0
    center_hits = 0

    for i in range(len(pts)):
        px, py = pts[i]
        nx, ny = normals[i]
        cx = int(np.clip(round(px), 0, w - 1))
        cy = int(np.clip(round(py), 0, h - 1))
        cls_c = int(argmax_map[cy, cx])
        center_hits += 1
        if cls_c == CLASS_RAIL_TRACK:
            rail_hits += 1
        if cls_c in cw_set:
            cw_hits += 1
        for off in offsets:
            lx = int(np.clip(round(px + nx * off), 0, w - 1))
            ly = int(np.clip(round(py + ny * off), 0, h - 1))
            rx = int(np.clip(round(px - nx * off), 0, w - 1))
            ry = int(np.clip(round(py - ny * off), 0, h - 1))
            lc = int(argmax_map[ly, lx])
            rc = int(argmax_map[ry, rx])
            total_side += 1
            if lc in road_set:
                left_road += 1
            if rc in road_set:
                right_road += 1
            if lc in edge_set:
                left_edge += 1
            if rc in edge_set:
                right_edge += 1
            if lc == CLASS_RAIL_TRACK or rc == CLASS_RAIL_TRACK:
                rail_hits += 1
            if lc in cw_set or rc in cw_set:
                cw_hits += 1

    denom = float(max(1, total_side))
    l_road_r = left_road / denom
    r_road_r = right_road / denom
    l_edge_r = left_edge / denom
    r_edge_r = right_edge / denom
    return {
        'left_road': l_road_r,
        'right_road': r_road_r,
        'min_side_road': min(l_road_r, r_road_r),
        'max_side_edge': max(l_edge_r, r_edge_r),
        'edge_touch': (left_edge + right_edge) / (2.0 * denom),
        'rail_near': rail_hits / float(max(1, center_hits + total_side)),
        'crosswalk_near': cw_hits / float(max(1, center_hits + total_side)),
    }


def _paint_crest_ratio(pts: np.ndarray, lightness: np.ndarray, contrast_thr: float = 6.0) -> float:
    """Measure fraction of polyline samples sitting on a bright ridge vs adjacent road."""
    if len(pts) < 2:
        return 0.0
    h, w = lightness.shape[:2]
    dirs = np.gradient(pts, axis=0)
    norms = np.maximum(np.linalg.norm(dirs, axis=1, keepdims=True), 1e-5)
    normals = np.column_stack([-dirs[:, 1], dirs[:, 0]]) / norms
    offs = np.arange(-12, 13, dtype=np.float32)
    coords = pts[:, None, :] + normals[:, None, :] * offs[None, :, None]
    mx = coords[:, :, 0].astype(np.float32)
    my = coords[:, :, 1].astype(np.float32)
    prof = cv2.remap(lightness, mx, my, cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)
    ridge = prof[:, 10:15].max(axis=1)
    left = np.median(prof[:, 2:7], axis=1)
    right = np.median(prof[:, 18:23], axis=1)
    contrast = ridge - np.maximum(left, right)
    return float(np.mean(contrast >= contrast_thr))


def _supported_paint_fragments(pts: np.ndarray, lightness: np.ndarray, threshold: float, maximum_gap: int) -> list[np.ndarray]:
    """Split/trim a predicted polyline by local bright-ridge paint contrast (matches evaluate_clrernet_paint_trim)."""
    distance = np.r_[0.0, np.linalg.norm(np.diff(pts, axis=0), axis=1).cumsum()]
    if distance[-1] < 16.0:
        return []
    offsets = np.arange(0.0, distance[-1] + 0.01, 2.0)
    points = np.column_stack([np.interp(offsets, distance, axis) for axis in pts.T])
    direction = np.gradient(points, axis=0)
    normal = direction[:, ::-1] * np.array([-1.0, 1.0])
    normal /= np.maximum(np.linalg.norm(normal, axis=1, keepdims=True), 0.01)
    coordinates = points[:, None] + normal[:, None] * np.arange(-12, 13)[None, :, None]
    x, y = coordinates.transpose(2, 0, 1).astype(np.float32)
    profile = cv2.remap(lightness, x, y, cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)
    contrasts = []
    for centre in (9, 12, 15):
        ridge = profile[:, centre - 1:centre + 2].max(axis=1)
        left = np.median(profile[:, centre - 8:centre - 4], axis=1)
        right = np.median(profile[:, centre + 5:centre + 9], axis=1)
        contrasts.append(ridge - np.maximum(left, right))
    hits = np.flatnonzero(np.max(contrasts, axis=0) >= threshold)
    if len(hits) == 0:
        return []
    runs = np.split(hits, np.flatnonzero(np.diff(hits) > maximum_gap) + 1)
    return [
        points[run[0]:run[-1] + 1]
        for run in runs
        if len(run) >= 5 and run[-1] - run[0] >= 8 and len(run) / (run[-1] - run[0] + 1) >= 0.33
    ]


def decode_lane_segments(
    mask: np.ndarray,
    lane_prob: np.ndarray | None = None,
    argmax_map: np.ndarray | None = None,
    image_bgr: np.ndarray | None = None,
    *,
    min_area: int = 24,
    min_length: float = 16.0,
    min_angle_deg: float = 10.0,
    max_row_jump: float = 16.0,
    max_row_width: int = 85,
    morph_open_ksize: int = 0,
    min_mean_prob: float = 0.0,
    semantic_guard: bool = False,
    max_side_edge_thr: float = 0.35,
    max_rail_near_thr: float = 0.12,
    max_crosswalk_near_thr: float = 0.45,
    high_conf_edge_override: float = 0.0,
    valley_split_prob: float = 0.0,
    paint_trim_contrast: float = 0.0,
    paint_trim_max_gap: int = 16,
    min_paint_crest_ratio: float = 0.0,
    paint_contrast_thr: float = 6.0,
    return_meta: bool = False,
) -> list:
    """Decode binary lane-marking mask into Song visible painted polyline segments."""
    h, w = mask.shape[:2]
    work = mask.astype(np.uint8)
    if morph_open_ksize and morph_open_ksize >= 2:
        k = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (morph_open_ksize, morph_open_ksize))
        work = cv2.morphologyEx(work, cv2.MORPH_OPEN, k)

    lightness = None
    if (min_paint_crest_ratio > 0.0 or paint_trim_contrast > 0.0) and image_bgr is not None:
        lightness = cv2.cvtColor(image_bgr, cv2.COLOR_BGR2HLS)[:, :, 1].astype(np.float32)

    num_labels, labels, stats, _ = cv2.connectedComponentsWithStats(work, connectivity=8)
    results = []
    for cid in range(1, num_labels):
        area = int(stats[cid, cv2.CC_STAT_AREA])
        if area < min_area:
            continue
        x0 = int(stats[cid, cv2.CC_STAT_LEFT])
        y0 = int(stats[cid, cv2.CC_STAT_TOP])
        bw = int(stats[cid, cv2.CC_STAT_WIDTH])
        bh = int(stats[cid, cv2.CC_STAT_HEIGHT])
        if bh < 4 and bw < 16:
            continue

        comp_mask = labels[y0:y0 + bh, x0:x0 + bw] == cid
        ys_local, xs_local = np.nonzero(comp_mask)
        ys_all = ys_local + y0
        xs_all = xs_local + x0
        if len(ys_all) < min_area:
            continue

        comp_mean_prob = 1.0
        if lane_prob is not None:
            comp_mean_prob = float(lane_prob[y0:y0 + bh, x0:x0 + bw][comp_mask].mean())
            if min_mean_prob > 0.0 and comp_mean_prob < min_mean_prob:
                continue

        pts_raw = np.column_stack([xs_all.astype(np.float64), ys_all.astype(np.float64)])
        centered = pts_raw - pts_raw.mean(axis=0, keepdims=True)
        cov = np.cov(centered.T)
        eigvals, eigvecs = np.linalg.eigh(cov)
        major_vec = eigvecs[:, 1]
        minor_std = float(np.sqrt(max(eigvals[0], 1e-6)))
        major_std = float(np.sqrt(max(eigvals[1], 1e-6)))
        angle_from_horiz = float(np.degrees(np.arctan2(abs(major_vec[1]), abs(major_vec[0]))))
        if angle_from_horiz < min_angle_deg and bh < 18:
            continue
        if major_std / minor_std < 1.8 and area > 200:
            continue

        # Trace row-wise centerline pieces
        raw_pieces: list[np.ndarray] = []
        unique_ys = np.unique(ys_all)
        if len(unique_ys) >= 4:
            sub_pts: list[list[float]] = []
            prev_x = None
            prev_y = None
            for y in unique_ys:
                row_xs = xs_all[ys_all == y]
                if len(row_xs) == 0 or (row_xs.max() - row_xs.min()) > max_row_width:
                    if len(sub_pts) >= 2:
                        raw_pieces.append(np.asarray(sub_pts, dtype=np.float64))
                    sub_pts = []
                    prev_x, prev_y = None, None
                    continue
                cx = float(row_xs.mean())
                if valley_split_prob > 0.0 and lane_prob is not None:
                    px_i = int(np.clip(round(cx), 0, w - 1))
                    if float(lane_prob[int(y), px_i]) < valley_split_prob:
                        if len(sub_pts) >= 2:
                            raw_pieces.append(np.asarray(sub_pts, dtype=np.float64))
                        sub_pts = []
                        prev_x, prev_y = None, None
                        continue
                if prev_x is not None and (abs(cx - prev_x) > max_row_jump or (y - prev_y) > 4):
                    if len(sub_pts) >= 2:
                        raw_pieces.append(np.asarray(sub_pts, dtype=np.float64))
                    sub_pts = []
                sub_pts.append([cx, float(y)])
                prev_x, prev_y = cx, int(y)
            if len(sub_pts) >= 2:
                raw_pieces.append(np.asarray(sub_pts, dtype=np.float64))
        else:
            proj = centered @ major_vec
            p_min = pts_raw.mean(axis=0) + proj.min() * major_vec
            p_max = pts_raw.mean(axis=0) + proj.max() * major_vec
            raw_pieces.append(np.vstack([p_min, p_max]))

        for piece in raw_pieces:
            arr = _smooth_and_subsample(piece, w, h, step=3 if len(piece) > 3 else 1)
            if _polyline_length(arr) < min_length:
                continue

            if semantic_guard and argmax_map is not None:
                ratios = _segment_side_ratios(arr, argmax_map)
                if ratios['rail_near'] >= max_rail_near_thr:
                    continue
                # Curb / sidewalk edge FP: one side is heavily curb/sidewalk/pedestrian area
                # Allow high-confidence painted road-edge lines when one side is clearly Road.
                if ratios['max_side_edge'] >= max_side_edge_thr:
                    max_road = max(ratios['left_road'], ratios['right_road'])
                    if not (high_conf_edge_override > 0.0 and comp_mean_prob >= high_conf_edge_override and max_road >= 0.40):
                        continue
                # Crosswalk contamination on shallow/short markings
                if ratios['crosswalk_near'] >= max_crosswalk_near_thr and angle_from_horiz < 28.0:
                    continue

            if lightness is not None and min_paint_crest_ratio > 0.0:
                if _paint_crest_ratio(arr, lightness, paint_contrast_thr) < min_paint_crest_ratio:
                    continue

            pieces_out = (
                _supported_paint_fragments(arr, lightness, paint_trim_contrast, paint_trim_max_gap)
                if (lightness is not None and paint_trim_contrast > 0.0)
                else [arr]
            )
            for final_arr in pieces_out:
                if _polyline_length(final_arr) < min_length:
                    continue
                if return_meta:
                    results.append({'points': final_arr.tolist(), 'score': round(comp_mean_prob, 4), 'source': 'mapillary_mask2former'})
                else:
                    results.append(final_arr.tolist())
    return results


class MapillaryLaneDetector:
    """Offline Mask2Former-Swin-Large (Mapillary Vistas) lane-marking detector."""

    def __init__(
        self,
        model_dir: str | Path | None = None,
        device: str | None = None,
        road_top_frac: float = 0.36,
        multiscale: bool = True,
    ):
        import torch
        from transformers import AutoImageProcessor, Mask2FormerForUniversalSegmentation

        self.model_dir = resolve_default_model_dir(model_dir)
        if device is None:
            device = 'cuda' if torch.cuda.is_available() else 'cpu'
        self.device = torch.device(device)
        self.dtype = torch.float16 if self.device.type == 'cuda' else torch.float32
        self.road_top_frac = float(road_top_frac)
        self.multiscale = bool(multiscale)

        self.processor = AutoImageProcessor.from_pretrained(str(self.model_dir), local_files_only=True)
        self.model = Mask2FormerForUniversalSegmentation.from_pretrained(
            str(self.model_dir),
            local_files_only=True,
            torch_dtype=self.dtype,
        ).to(self.device)
        self.model.eval()
        assert self.model.config.id2label[CLASS_LANE_GENERAL] == 'Lane Marking - General'

    def infer_sem_tensor(self, bgr_img: np.ndarray) -> 'torch.Tensor':
        """Return multi-scale 65-class semantic probability tensor [C, H, W] float16 on CPU."""
        import torch
        import torch.nn.functional as F

        def _single(crop_bgr: np.ndarray) -> torch.Tensor:
            rgb = cv2.cvtColor(crop_bgr, cv2.COLOR_BGR2RGB)
            ch, cw = crop_bgr.shape[:2]
            inputs = self.processor(images=rgb, return_tensors='pt')
            pv = inputs['pixel_values'].to(device=self.device, dtype=self.dtype)
            pm = inputs.get('pixel_mask')
            if pm is not None:
                pm = pm.to(device=self.device)
            with torch.no_grad():
                outputs = self.model(pixel_values=pv, pixel_mask=pm)
                mask_cls = F.softmax(outputs.class_queries_logits.float(), dim=-1)[..., :-1]
                mask_pred = outputs.masks_queries_logits.float().sigmoid()
                sem = torch.einsum('bqc,bqhw->bchw', mask_cls, mask_pred)
                sem = F.interpolate(sem, size=(ch, cw), mode='bilinear', align_corners=False)[0]
            return sem

        full_sem = _single(bgr_img)
        if not self.multiscale:
            return full_sem.half().cpu()
        h = bgr_img.shape[0]
        y0 = int(round(h * self.road_top_frac))
        crop_sem = _single(bgr_img[y0:, :, :])
        full_sem[:, y0:, :] = 0.5 * (full_sem[:, y0:, :] + crop_sem)
        full_sem[CLASS_LANE_GENERAL, y0:, :] = torch.maximum(
            full_sem[CLASS_LANE_GENERAL, y0:, :], crop_sem[CLASS_LANE_GENERAL]
        )
        return full_sem.half().cpu()

    def infer_maps(self, bgr_img: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        import torch
        import torch.nn.functional as F

        def _single(crop_bgr: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
            rgb = cv2.cvtColor(crop_bgr, cv2.COLOR_BGR2RGB)
            ch, cw = crop_bgr.shape[:2]
            inputs = self.processor(images=rgb, return_tensors='pt')
            pv = inputs['pixel_values'].to(device=self.device, dtype=self.dtype)
            pm = inputs.get('pixel_mask')
            if pm is not None:
                pm = pm.to(device=self.device)
            with torch.no_grad():
                outputs = self.model(pixel_values=pv, pixel_mask=pm)
                mask_cls = F.softmax(outputs.class_queries_logits.float(), dim=-1)[..., :-1]
                mask_pred = outputs.masks_queries_logits.float().sigmoid()
                sem = torch.einsum('bqc,bqhw->bchw', mask_cls, mask_pred)
                sem = F.interpolate(sem, size=(ch, cw), mode='bilinear', align_corners=False)[0]
                lane_prob = sem[CLASS_LANE_GENERAL].clamp(0.0, 1.0).cpu().numpy()
                argmax_map = sem.argmax(dim=0).cpu().numpy().astype(np.int32)
            return lane_prob, argmax_map

        full_prob, full_argmax = _single(bgr_img)
        if not self.multiscale:
            return full_prob, full_argmax

        h = bgr_img.shape[0]
        y0 = int(round(h * self.road_top_frac))
        crop_prob, crop_argmax = _single(bgr_img[y0:, :, :])
        merged_prob = full_prob.copy()
        merged_prob[y0:, :] = np.maximum(merged_prob[y0:, :], crop_prob)
        merged_argmax = full_argmax.copy()
        promote = crop_argmax == CLASS_LANE_GENERAL
        merged_argmax[y0:, :][promote] = CLASS_LANE_GENERAL
        return merged_prob, merged_argmax

    WORKING_SIZE = (960, 540)
    DEFAULT_DECODE_KWARGS = {
        'semantic_guard': True,
        'max_side_edge_thr': 0.15,
        'max_rail_near_thr': 0.12,
        'max_crosswalk_near_thr': 0.45,
        'min_mean_prob': 0.65,
        'high_conf_edge_override': 0.0,
        'valley_split_prob': 0.0,
        'paint_trim_contrast': 8.0,
        'paint_trim_max_gap': 16,
    }

    def detect(self, bgr_img: np.ndarray, return_argmax: bool = False, **decode_kwargs) -> dict:
        orig_h, orig_w = bgr_img.shape[:2]
        if (orig_w, orig_h) != self.WORKING_SIZE:
            work_img = cv2.resize(bgr_img, self.WORKING_SIZE, interpolation=cv2.INTER_AREA)
            sx = orig_w / float(self.WORKING_SIZE[0])
            sy = orig_h / float(self.WORKING_SIZE[1])
        else:
            work_img = bgr_img
            sx, sy = 1.0, 1.0
        lane_prob, argmax_map = self.infer_maps(work_img)
        kwargs = {**self.DEFAULT_DECODE_KWARGS, **decode_kwargs}
        lines = decode_lane_segments(
            argmax_map == CLASS_LANE_GENERAL,
            lane_prob=lane_prob,
            argmax_map=argmax_map,
            image_bgr=work_img,
            return_meta=True,
            **kwargs,
        )
        if sx != 1.0 or sy != 1.0:
            for item in lines:
                item['points'] = [[round(x * sx, 2), round(y * sy, 2)] for x, y in item['points']]
        return {
            'lines': lines,
            'backend': 'mapillary_mask2former',
            'method': 'Mask2Former-Swin-Large (Mapillary Vistas ID 24 + semantic anti-curb/rail guard)',
            'working_size': list(self.WORKING_SIZE),
            'model_dir': str(self.model_dir),
        }


class MapillaryEnsembleLaneDetector:
    """Dual-model Mask2Former-Swin-Large (Semantic + Panoptic) lane detector."""

    WORKING_SIZE = (960, 540)
    DEFAULT_DECODE_KWARGS = {
        'semantic_guard': True,
        'max_side_edge_thr': 0.15,
        'max_rail_near_thr': 0.12,
        'max_crosswalk_near_thr': 0.45,
        'min_mean_prob': 0.65,
        'high_conf_edge_override': 0.0,
        'valley_split_prob': 0.0,
        'paint_trim_contrast': 0.0,
        'paint_trim_max_gap': 16,
    }

    def __init__(
        self,
        semantic_dir: str | Path | None = None,
        panoptic_dir: str | Path | None = None,
        device: str | None = None,
        road_top_frac: float = 0.36,
        multiscale: bool = True,
    ):
        self.semantic = MapillaryLaneDetector(
            model_dir=semantic_dir, device=device, road_top_frac=road_top_frac, multiscale=multiscale
        )
        pan_dir = resolve_default_panoptic_dir(panoptic_dir)
        self.panoptic = (
            MapillaryLaneDetector(
                model_dir=pan_dir, device=device, road_top_frac=road_top_frac, multiscale=multiscale
            )
            if pan_dir is not None
            else None
        )

    def detect(self, bgr_img: np.ndarray, return_argmax: bool = False, **decode_kwargs) -> dict:
        orig_h, orig_w = bgr_img.shape[:2]
        if (orig_w, orig_h) != self.WORKING_SIZE:
            work_img = cv2.resize(bgr_img, self.WORKING_SIZE, interpolation=cv2.INTER_AREA)
            sx = orig_w / float(self.WORKING_SIZE[0])
            sy = orig_h / float(self.WORKING_SIZE[1])
        else:
            work_img = bgr_img
            sx, sy = 1.0, 1.0

        sem = self.semantic.infer_sem_tensor(work_img).float()
        if self.panoptic is not None:
            pan = self.panoptic.infer_sem_tensor(work_img).float()
            merged = 0.5 * (sem + pan)
        else:
            merged = sem
        lp = merged[CLASS_LANE_GENERAL].clamp(0.0, 1.0).numpy()
        am = merged.argmax(dim=0).numpy().astype(np.int32)

        kwargs = {**self.DEFAULT_DECODE_KWARGS, **decode_kwargs}
        lines = decode_lane_segments(
            am == CLASS_LANE_GENERAL,
            lane_prob=lp,
            argmax_map=am,
            image_bgr=work_img,
            return_meta=True,
            **kwargs,
        )
        if sx != 1.0 or sy != 1.0:
            for item in lines:
                item['points'] = [[round(x * sx, 2), round(y * sy, 2)] for x, y in item['points']]
        used_pan = self.panoptic is not None
        out = {
            'lines': lines,
            'backend': 'mapillary_mask2former_ensemble' if used_pan else 'mapillary_mask2former',
            'method': (
                'Mask2Former-Swin-Large Semantic+Panoptic Ensemble (Mapillary Vistas ID 24)'
                if used_pan
                else 'Mask2Former-Swin-Large (Mapillary Vistas ID 24 + semantic anti-curb/rail guard)'
            ),
            'working_size': list(self.WORKING_SIZE),
        }
        if return_argmax:
            out['argmax_map'] = am
        return out
