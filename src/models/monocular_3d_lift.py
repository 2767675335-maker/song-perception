"""Monocular 3D lifting (metric depth + IPM fusion), ByteTrack BEV tracking, and ego path estimation."""
from __future__ import annotations

import math

import numpy as np
from scipy.optimize import linear_sum_assignment

from src.models.coco_road_adapter import bbox_iou
from src.models.metric_depth import sample_box_depth, sample_point_depth

CLASSES = ('Car', 'Pedestrian', 'Cyclist')
CANONICAL_SIZES = {
    'Car': (1.85, 4.45, 1.55),
    'Pedestrian': (0.65, 0.65, 1.70),
    'Cyclist': (0.75, 1.85, 1.65),
}
VEHICLE_KIND_SIZES = {
    'car': (1.85, 4.45, 1.55),
    'bus': (2.55, 10.5, 3.10),
    'truck': (2.45, 7.60, 2.95),
    'pedestrian': (0.65, 0.65, 1.70),
    'cyclist': (0.75, 1.85, 1.65),
}


class MonocularGroundProjector:
    """Metric-depth-aware pinhole projector with flat-ground IPM fallback."""

    def __init__(
        self,
        img_w: int,
        img_h: int,
        *,
        fov_deg: float = 62.0,
        camera_height_m: float = 1.45,
        horizon_ratio: float = 0.44,
    ):
        self.img_w = int(img_w)
        self.img_h = int(img_h)
        self.fov_deg = float(fov_deg)
        self.camera_height_m = float(camera_height_m)
        self.horizon_ratio = float(horizon_ratio)
        self.f = 0.5 * self.img_w / math.tan(math.radians(self.fov_deg * 0.5))
        self.cx = 0.5 * self.img_w
        self.cy = self.horizon_ratio * self.img_h

    def project_point(self, u: float, v: float, *, depth_map: np.ndarray | None = None) -> tuple[float, float] | None:
        if v <= self.cy + 4.0:
            return None
        z_ipm = (self.f * self.camera_height_m) / (v - self.cy)
        z_ipm_valid = 2.0 <= z_ipm <= 70.0
        if depth_map is not None:
            z_metric = sample_point_depth(depth_map, u, v)
            if z_metric is not None and z_ipm_valid:
                z = 0.70 * z_metric + 0.30 * z_ipm
            elif z_metric is not None:
                z = z_metric
            elif z_ipm_valid:
                z = z_ipm
            else:
                return None
        else:
            if not z_ipm_valid:
                return None
            z = z_ipm
        if not (2.0 <= z <= 70.0):
            return None
        x = ((u - self.cx) / self.f) * z
        if abs(x) > 22.0:
            return None
        return float(x), float(z)

    def project_lane(self, points, *, depth_map: np.ndarray | None = None) -> list[list[list[float]]]:
        segments: list[list[list[float]]] = []
        current: list[tuple[float, float]] = []
        for pt in points:
            proj = self.project_point(float(pt[0]), float(pt[1]), depth_map=depth_map)
            if proj is not None:
                current.append((float(proj[0]), float(proj[1])))
            else:
                if len(current) >= 2:
                    segments.append(self._smooth_lane_segment(current))
                current = []
        if len(current) >= 2:
            segments.append(self._smooth_lane_segment(current))
        return segments

    @staticmethod
    def _smooth_lane_segment(raw_pts: list[tuple[float, float]]) -> list[list[float]]:
        """Sort monotonically in z and fit a smooth quadratic/linear curve to suppress depth jitter."""
        ordered = sorted(raw_pts, key=lambda p: p[1])
        dedup: list[tuple[float, float]] = []
        for x, z in ordered:
            if not dedup or (z - dedup[-1][1]) >= 0.25:
                dedup.append((x, z))
        if len(dedup) < 3:
            return [[round(max(-20.0, min(20.0, x)), 3), round(z, 3)] for x, z in dedup]
        xs = np.array([p[0] for p in dedup], dtype=np.float64)
        zs = np.array([p[1] for p in dedup], dtype=np.float64)
        z_min, z_max = float(zs[0]), float(zs[-1])
        z_span = z_max - z_min
        if z_span < 0.5:
            return [[round(max(-20.0, min(20.0, x)), 3), round(z, 3)] for x, z in dedup]
        deg = 2 if (len(dedup) >= 4 and z_span >= 6.0) else 1
        try:
            coeffs = np.polyfit(zs, xs, deg=deg)
        except Exception:
            coeffs = np.polyfit(zs, xs, deg=1)
        n_out = min(14, max(4, int(z_span / 3.0) + 1))
        z_grid = np.linspace(z_min, z_max, n_out)
        x_grid = np.clip(np.polyval(coeffs, z_grid), -20.0, 20.0)
        return [[round(float(x), 3), round(float(z), 3)] for x, z in zip(x_grid, z_grid)]

    def lift_box_2d(
        self,
        cls_name: str,
        bbox_xyxy: list[float] | tuple[float, float, float, float],
        *,
        depth_map: np.ndarray | None = None,
        vehicle_kind: str | None = None,
    ) -> tuple[float, float, float, float, float] | None:
        if cls_name not in CANONICAL_SIZES:
            return None
        x1, y1, x2, y2 = (float(v) for v in bbox_xyxy)
        breadth, length, height = VEHICLE_KIND_SIZES.get(vehicle_kind, CANONICAL_SIZES[cls_name]) if vehicle_kind else CANONICAL_SIZES[cls_name]
        u_mid = 0.5 * (x1 + x2)
        box_h = max(y2 - y1, 8.0)
        z_prior = (self.f * height) / box_h

        z_metric = sample_box_depth(depth_map, bbox_xyxy) if depth_map is not None else None
        if z_metric is not None:
            z = 0.85 * z_metric + 0.15 * z_prior
        else:
            z_ground = None
            if y2 > self.cy + 4.0:
                z_ground = (self.f * self.camera_height_m) / (y2 - self.cy)
                if not (2.0 <= z_ground <= 85.0):
                    z_ground = None
            z = (0.65 * z_ground + 0.35 * z_prior) if z_ground is not None else z_prior

        z = max(2.5, min(72.0, z))
        x = ((u_mid - self.cx) / self.f) * z
        x = max(-22.0, min(22.0, x))
        return float(x), float(z), float(breadth), float(length), float(height)


class SimpleBEVTracker:
    """ByteTrack-style two-stage class-aware Hungarian BEV tracker with EMA smoothing."""

    def __init__(
        self,
        *,
        max_dist_m: float = 4.5,
        max_age: int = 3,
        alpha: float = 0.45,
        high_conf_thr: float = 0.40,
        low_conf_thr: float = 0.15,
    ):
        self.max_dist_m = float(max_dist_m)
        self.max_age = int(max_age)
        self.alpha = float(alpha)
        self.high_conf_thr = float(high_conf_thr)
        self.low_conf_thr = float(low_conf_thr)
        self._next_id = 1
        self._tracks: dict[int, dict] = {}

    def reset(self) -> None:
        self._next_id = 1
        self._tracks.clear()

    def _match_stage(self, track_ids: list[int], dets: list[dict]) -> tuple[list[tuple[int, int]], set[int], set[int]]:
        if not track_ids or not dets:
            return [], set(), set()
        big_cost = 1e6
        cost = np.full((len(track_ids), len(dets)), big_cost, dtype=np.float64)
        for ti, tid in enumerate(track_ids):
            tr = self._tracks[tid]
            for di, d in enumerate(dets):
                if tr['cat'] != d['cat']:
                    continue
                dist = math.hypot(tr['x'] - d['x'], tr['z'] - d['z'])
                if dist <= self.max_dist_m:
                    iou = bbox_iou(tr['bbox'], d['bbox'])
                    cost[ti, di] = dist + 2.5 * (1.0 - iou)
        row_ind, col_ind = linear_sum_assignment(cost)
        matches = []
        matched_t, matched_d = set(), set()
        for r, c in zip(row_ind, col_ind):
            if cost[r, c] < big_cost * 0.5:
                tid = track_ids[r]
                matches.append((tid, int(c)))
                matched_t.add(tid)
                matched_d.add(int(c))
        return matches, matched_t, matched_d

    def _apply_match(self, tid: int, d: dict) -> None:
        tr = self._tracks[tid]
        dx, dz = d['x'] - tr['x'], d['z'] - tr['z']
        disp = math.hypot(dx, dz)
        tr['hits'] = tr.get('hits', 1) + 1
        if tr['hits'] >= 3 and 0.35 <= disp <= 3.0:
            yaw_obs = max(-0.45, min(0.45, math.atan2(dx, dz)))
            tr['yaw'] = max(-0.45, min(0.45, (1.0 - self.alpha) * tr['yaw'] + self.alpha * yaw_obs))
        else:
            tr['yaw'] *= 0.85
        tr['x'] = (1.0 - self.alpha) * tr['x'] + self.alpha * d['x']
        tr['z'] = (1.0 - self.alpha) * tr['z'] + self.alpha * d['z']
        tr['breadth'] = (1.0 - self.alpha) * tr['breadth'] + self.alpha * d['breadth']
        tr['length'] = (1.0 - self.alpha) * tr['length'] + self.alpha * d['length']
        tr['height'] = (1.0 - self.alpha) * tr['height'] + self.alpha * d['height']
        tr['bbox'] = d['bbox']
        tr['conf'] = d['conf']
        tr['age'] = 0
        d['det']['track_id'] = tid

    def update(
        self,
        detections: list[dict],
        projector: MonocularGroundProjector,
        *,
        depth_map: np.ndarray | None = None,
    ) -> list[list[float]]:
        """Two-stage ByteTrack association returning reality-view 3D object tuples.

        Each returned row: [cat_idx, x, z, breadth, length, height, yaw, track_id, conf]
        """
        high_dets, low_dets = [], []
        for det in detections:
            conf = float(det.get('confidence', 0.0))
            if conf < self.low_conf_thr:
                continue
            cls_name = det['class']
            vkind = det.get('vehicle_kind')
            lifted = projector.lift_box_2d(cls_name, det['bbox_xyxy'], depth_map=depth_map, vehicle_kind=vkind)
            if lifted is None:
                continue
            x, z, breadth, length, height = lifted
            item = {
                'cat': CLASSES.index(cls_name),
                'x': x,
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
        # Stage 1: match high-confidence detections against all active tracks
        m1, mt1, md1 = self._match_stage(all_track_ids, high_dets)
        for tid, di in m1:
            self._apply_match(tid, high_dets[di])

        # Stage 2: rescue occluded active tracks using low-confidence detections
        rem_tracks = [tid for tid in all_track_ids if tid not in mt1 and self._tracks[tid]['age'] <= 2]
        m2, mt2, _ = self._match_stage(rem_tracks, low_dets)
        for tid, di in m2:
            self._apply_match(tid, low_dets[di])

        matched_track_ids = mt1 | mt2

        # Spawn new tracks ONLY from unmatched high-confidence detections
        for di, d in enumerate(high_dets):
            if di in md1:
                continue
            tid = self._next_id
            self._next_id += 1
            self._tracks[tid] = {
                'cat': d['cat'],
                'x': d['x'],
                'z': d['z'],
                'breadth': d['breadth'],
                'length': d['length'],
                'height': d['height'],
                'bbox': d['bbox'],
                'yaw': 0.0,
                'hits': 1,
                'conf': d['conf'],
                'age': 0,
            }
            matched_track_ids.add(tid)
            d['det']['track_id'] = tid

        stale = []
        for tid, tr in self._tracks.items():
            if tid not in matched_track_ids:
                tr['age'] += 1
                if tr['age'] > self.max_age:
                    stale.append(tid)
        for tid in stale:
            self._tracks.pop(tid, None)

        out = []
        for tid, tr in self._tracks.items():
            if tr['age'] <= 1:
                out.append([
                    int(tr['cat']),
                    round(float(tr['x']), 3),
                    round(float(tr['z']), 3),
                    round(float(tr['breadth']), 3),
                    round(float(tr['length']), 3),
                    round(float(tr['height']), 3),
                    round(float(tr['yaw']), 3),
                    int(tid),
                    round(float(tr['conf']), 2),
                ])
        return out


def _interp_x_at_z(lanes_3d: list[list[list[float]]], z_val: float) -> list[float]:
    xs: list[float] = []
    for seg in lanes_3d:
        for i in range(len(seg) - 1):
            x0, z0 = float(seg[i][0]), float(seg[i][1])
            x1, z1 = float(seg[i + 1][0]), float(seg[i + 1][1])
            lo, hi = (z0, z1) if z0 <= z1 else (z1, z0)
            if lo <= z_val <= hi and abs(z1 - z0) > 1e-4:
                t = (z_val - z0) / (z1 - z0)
                xs.append(x0 + t * (x1 - x0))
    return xs


def estimate_ego_path(
    lanes_3d: list[list[list[float]]],
    prev_path: list[list[float]] | None = None,
    *,
    alpha: float = 0.35,
) -> list[list[float]]:
    """Estimate smoothed ego-lane centerline ahead of the vehicle for FSD-style blue ribbon."""
    z_grid = [4.0, 8.0, 12.0, 16.0, 20.0, 26.0, 32.0, 40.0]
    path: list[list[float]] = []
    for idx, z in enumerate(z_grid):
        xs = _interp_x_at_z(lanes_3d, z)
        lefts = [x for x in xs if x < 0.0]
        rights = [x for x in xs if x > 0.0]
        xl = max(lefts) if lefts else None
        xr = min(rights) if rights else None
        if xl is not None and xr is not None and 2.0 <= (xr - xl) <= 6.5:
            xc = 0.5 * (xl + xr)
        elif xl is not None and -3.5 <= xl < -0.5:
            xc = xl + 1.8
        elif xr is not None and 0.5 < xr <= 3.5:
            xc = xr - 1.8
        else:
            xc = 0.0
        xc = max(-3.0, min(3.0, xc))
        if prev_path is not None and idx < len(prev_path):
            xc = (1.0 - alpha) * float(prev_path[idx][0]) + alpha * xc
        path.append([round(float(xc), 3), float(z)])
    return path
