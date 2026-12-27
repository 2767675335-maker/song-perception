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

    def project_ground_to_image(self, x: float, z: float) -> list[float] | None:
        """Inverse flat-ground pinhole projection (x, z) -> [u, v] for 2D overlay of coasted lanes."""
        if z <= 1.5 or z > 75.0:
            return None
        u = self.cx + (float(x) / float(z)) * self.f
        v = self.cy + (self.f * self.camera_height_m) / float(z)
        if not (0.0 <= u < self.img_w and self.cy < v < self.img_h):
            return None
        return [round(float(u), 2), round(float(v), 2)]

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
        if z_metric is not None and (0.35 * z_prior <= z_metric <= 2.8 * z_prior):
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


class _ConstantVelocityAxis:
    """Scalar constant-velocity Kalman filter tracking (pos, vel) with 2x2 covariance."""

    __slots__ = ('pos', 'vel', 'p00', 'p01', 'p11')

    def __init__(self, init_pos: float, init_p_pos: float = 1.0, init_p_vel: float = 4.0):
        self.pos = float(init_pos)
        self.vel = 0.0
        self.p00 = float(init_p_pos)
        self.p01 = 0.0
        self.p11 = float(init_p_vel)

    def predict(self, *, dt: float = 1.0, q_pos: float = 0.04, q_vel: float = 0.08, vel_damping: float = 1.0) -> float:
        self.vel *= float(vel_damping)
        self.pos += self.vel * float(dt)
        p00, p01, p11 = self.p00, self.p01, self.p11
        self.p00 = p00 + 2.0 * p01 * dt + p11 * (dt * dt) + q_pos
        self.p01 = p01 + p11 * dt
        self.p11 = p11 + q_vel
        return self.pos

    def update(self, meas: float, r_meas: float, *, max_abs_vel: float = 2.5) -> float:
        s = max(1e-6, self.p00 + float(r_meas))
        k0 = self.p00 / s
        k1 = self.p01 / s
        innov = float(meas) - self.pos
        self.pos += k0 * innov
        self.vel = max(-max_abs_vel, min(max_abs_vel, self.vel + k1 * innov))
        new_p00 = max(1e-4, (1.0 - k0) * self.p00)
        new_p01 = (1.0 - k0) * self.p01
        new_p11 = max(1e-4, self.p11 - k1 * self.p01)
        self.p00, self.p01, self.p11 = new_p00, new_p01, new_p11
        return self.pos


class SimpleBEVTracker:
    """ByteTrack-style two-stage class-aware Hungarian BEV tracker with optional CV-Kalman & coasting."""

    def __init__(
        self,
        *,
        max_dist_m: float = 4.5,
        max_age: int = 3,
        alpha: float = 0.45,
        high_conf_thr: float = 0.40,
        low_conf_thr: float = 0.15,
        enable_temporal_filter: bool = True,
        coast_frames: int = 3,
        max_active_tracks: int = 128,
    ):
        self.max_dist_m = float(max_dist_m)
        self.max_age = int(max_age)
        self.alpha = float(alpha)
        self.high_conf_thr = float(high_conf_thr)
        self.low_conf_thr = float(low_conf_thr)
        self.enable_temporal_filter = bool(enable_temporal_filter)
        self.coast_frames = max(0, int(coast_frames))
        self.max_active_tracks = max(8, int(max_active_tracks))
        self._next_id = 1
        self._tracks: dict[int, dict] = {}
        self.last_active_track_ids: set[int] = set()
        self.last_coasted_track_ids: set[int] = set()

    def reset(self) -> None:
        self._next_id = 1
        self._tracks.clear()
        self.last_active_track_ids.clear()
        self.last_coasted_track_ids.clear()

    def _predict_tracks(self) -> None:
        if not self.enable_temporal_filter:
            return
        for tr in self._tracks.values():
            damping = 0.85 if tr['age'] > 0 else 0.94
            tr['prev_x'] = tr['x']
            tr['prev_z'] = tr['z']
            px = tr['kf_x'].predict(q_pos=0.010, q_vel=0.012, vel_damping=damping)
            py = tr['kf_y'].predict(q_pos=0.005, q_vel=0.005, vel_damping=0.80)
            pz = tr['kf_z'].predict(q_pos=0.012, q_vel=0.018, vel_damping=damping)
            tr['x'] = max(-22.0, min(22.0, px))
            tr['y'] = max(-3.0, min(3.0, py))
            tr['z'] = max(2.5, min(72.0, pz))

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
                iou = bbox_iou(tr['bbox'], d['bbox'])
                if dist <= self.max_dist_m:
                    cost[ti, di] = dist + 2.5 * (1.0 - iou)
                elif iou >= 0.25:
                    cost[ti, di] = self.max_dist_m + 3.0 * (1.0 - iou)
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
        tr['hits'] = tr.get('hits', 1) + 1
        if self.enable_temporal_filter:
            prev_x, prev_z = tr.get('prev_x', tr['x']), tr.get('prev_z', tr['z'])
            z_ref = max(2.5, min(72.0, float(d['z'])))
            # Monocular depth uncertainty grows with range; suppress longitudinal "breathing" jitter.
            r_x = (0.30 + 0.030 * z_ref) ** 2
            r_y = 0.12
            r_z = (0.45 + 0.065 * z_ref) ** 2
            if abs(float(d['z']) - float(tr['z'])) > 5.0:
                r_z *= 9.0
            if abs(float(d['x']) - float(tr['x'])) > 3.0:
                r_x *= 4.0
            nx = tr['kf_x'].update(d['x'], r_x, max_abs_vel=1.2)
            ny = tr['kf_y'].update(d.get('y', 0.0), r_y, max_abs_vel=0.5)
            nz = tr['kf_z'].update(d['z'], r_z, max_abs_vel=2.5)
            nx = max(-22.0, min(22.0, nx))
            ny = max(-3.0, min(3.0, ny))
            nz = max(2.5, min(72.0, nz))
            tr['kf_x'].pos, tr['kf_y'].pos, tr['kf_z'].pos = nx, ny, nz
            dx, dz = nx - prev_x, nz - prev_z
            disp = math.hypot(dx, dz)
            if tr['hits'] >= 3 and 0.35 <= disp <= 3.0 and abs(dz) >= 0.15:
                dx_eff, dz_eff = (dx, dz) if dz >= 0.0 else (-dx, -dz)
                yaw_obs = max(-0.35, min(0.35, math.atan2(dx_eff, dz_eff)))
                tr['yaw'] = max(-0.35, min(0.35, 0.72 * tr['yaw'] + 0.28 * yaw_obs))
            else:
                tr['yaw'] *= 0.88
            tr['x'], tr['y'], tr['z'] = nx, ny, nz
            if tr['cat'] == 0 and tr['hits'] >= 3 and tr['x'] < -2.2 and tr['kf_z'].vel < -0.45:
                tr['is_oncoming'] = True
            size_alpha = 0.25
            tr['breadth'] = (1.0 - size_alpha) * tr['breadth'] + size_alpha * d['breadth']
            tr['length'] = (1.0 - size_alpha) * tr['length'] + size_alpha * d['length']
            tr['height'] = (1.0 - size_alpha) * tr['height'] + size_alpha * d['height']
        else:
            dx, dz = d['x'] - tr['x'], d['z'] - tr['z']
            disp = math.hypot(dx, dz)
            if tr['hits'] >= 3 and 0.35 <= disp <= 3.0 and abs(dz) >= 0.15:
                dx_eff, dz_eff = (dx, dz) if dz >= 0.0 else (-dx, -dz)
                yaw_obs = max(-0.35, min(0.35, math.atan2(dx_eff, dz_eff)))
                tr['yaw'] = max(-0.35, min(0.35, (1.0 - self.alpha) * tr['yaw'] + self.alpha * yaw_obs))
            else:
                tr['yaw'] *= 0.85
            tr['x'] = (1.0 - self.alpha) * tr['x'] + self.alpha * d['x']
            tr['y'] = (1.0 - self.alpha) * tr.get('y', 0.0) + self.alpha * d.get('y', 0.0)
            tr['z'] = (1.0 - self.alpha) * tr['z'] + self.alpha * d['z']
            tr['breadth'] = (1.0 - self.alpha) * tr['breadth'] + self.alpha * d['breadth']
            tr['length'] = (1.0 - self.alpha) * tr['length'] + self.alpha * d['length']
            tr['height'] = (1.0 - self.alpha) * tr['height'] + self.alpha * d['height']
        tr['bbox'] = d['bbox']
        tr['conf'] = d['conf']
        tr['age'] = 0
        tr['coasted'] = False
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
        # Predict active tracks forward before matching when CV-Kalman temporal filtering is enabled.
        self._predict_tracks()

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
        # Stage 1: match high-confidence detections against all active tracks
        m1, mt1, md1 = self._match_stage(all_track_ids, high_dets)
        for tid, di in m1:
            self._apply_match(tid, high_dets[di])

        # Stage 2: rescue occluded active tracks using low-confidence detections
        rescue_age = max(2, self.coast_frames) if self.enable_temporal_filter else 2
        rem_tracks = [tid for tid in all_track_ids if tid not in mt1 and self._tracks[tid]['age'] <= rescue_age]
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
                'is_oncoming': False,
            }
            matched_track_ids.add(tid)
            d['det']['track_id'] = tid

        effective_max_age = max(self.max_age, self.coast_frames) if self.enable_temporal_filter else self.max_age
        stale = []
        for tid, tr in self._tracks.items():
            if tid not in matched_track_ids:
                tr['age'] += 1
                tr['coasted'] = True
                if self.enable_temporal_filter:
                    tr['yaw'] *= 0.96
                    tr['conf'] = max(0.05, float(tr['conf']) * 0.90)
                if tr['age'] > effective_max_age:
                    stale.append(tid)
        for tid in stale:
            self._tracks.pop(tid, None)

        # Hard memory cap for ultra-long videos: evict stalest / lowest-confidence tracks first.
        if len(self._tracks) > self.max_active_tracks:
            excess = len(self._tracks) - self.max_active_tracks
            victims = sorted(
                self._tracks.items(),
                key=lambda kv: (-kv[1]['age'], kv[1]['hits'], kv[1]['conf']),
            )[:excess]
            for tid, _ in victims:
                self._tracks.pop(tid, None)

        out = []
        active_ids: set[int] = set()
        coasted_ids: set[int] = set()
        for tid, tr in self._tracks.items():
            if self.enable_temporal_filter:
                # Emit matched tracks immediately; coast established tracks for 1..coast_frames missed frames.
                emit = tr['age'] == 0 or (
                    tr['age'] <= self.coast_frames and (tr['hits'] >= 2 or tr['conf'] >= 0.45)
                )
            else:
                emit = tr['age'] <= 1
            if emit:
                if tr['age'] == 0:
                    active_ids.add(int(tid))
                else:
                    coasted_ids.add(int(tid))
                emit_yaw = (math.pi + float(tr['yaw'])) if tr.get('is_oncoming') else float(tr['yaw'])
                out.append([
                    int(tr['cat']),
                    round(float(tr['x']), 3),
                    round(float(tr['z']), 3),
                    round(float(tr['breadth']), 3),
                    round(float(tr['length']), 3),
                    round(float(tr['height']), 3),
                    round(emit_yaw, 3),
                    int(tid),
                    round(float(tr['conf']), 2),
                ])
        self.last_active_track_ids = active_ids
        self.last_coasted_track_ids = coasted_ids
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
    observed: list[tuple[float, float]] = []
    raw_xs: list[float | None] = []
    for z in z_grid:
        xs = _interp_x_at_z(lanes_3d, z)
        lefts = [x for x in xs if x < 0.0]
        rights = [x for x in xs if x > 0.0]
        xl = max(lefts) if lefts else None
        xr = min(rights) if rights else None
        if xl is not None and xr is not None and 2.0 <= (xr - xl) <= 6.5:
            xc = max(-3.0, min(3.0, 0.5 * (xl + xr)))
            raw_xs.append(xc)
            observed.append((z, xc))
        elif xl is not None and -3.5 <= xl < -0.5:
            xc = max(-3.0, min(3.0, xl + 1.8))
            raw_xs.append(xc)
            observed.append((z, xc))
        elif xr is not None and 0.5 < xr <= 3.5:
            xc = max(-3.0, min(3.0, xr - 1.8))
            raw_xs.append(xc)
            observed.append((z, xc))
        else:
            raw_xs.append(None)

    slope = 0.0
    if len(observed) >= 2:
        z_last, x_last = observed[-1]
        z_prev, x_prev = observed[-2]
        if abs(z_last - z_prev) > 1e-4:
            slope = max(-0.08, min(0.08, (x_last - x_prev) / (z_last - z_prev)))

    filled_xs: list[float] = []
    for idx, z in enumerate(z_grid):
        val = raw_xs[idx]
        if val is not None:
            xc = val
        elif observed:
            if z > observed[-1][0]:
                xc = max(-3.5, min(3.5, observed[-1][1] + slope * (z - observed[-1][0])))
            else:
                # Blend from ego center (0.0 at z=0) toward the first observed far lane offset
                z0, x0 = observed[0]
                xc = x0 * (z / max(1e-4, z0))
                if z <= 4.0:
                    xc = max(-0.5, min(0.5, xc))
        else:
            xc = 0.0
        filled_xs.append(float(xc))

    if observed:
        zs_arr = np.array(z_grid, dtype=np.float64)
        xs_arr = np.array(filled_xs, dtype=np.float64)
        try:
            coeffs = np.polyfit(zs_arr, xs_arr, deg=2)
            a2 = float(np.clip(coeffs[0], -0.0025, 0.0025))
            a1 = float(np.clip(coeffs[1], -0.12, 0.12))
            a0 = float(coeffs[2])
            # Re-anchor smoothly if clipping changed the mean level
            raw_poly = a2 * zs_arr * zs_arr + a1 * zs_arr + a0
            mean_shift = float(np.mean(xs_arr - raw_poly))
            filled_xs = [float(max(-3.5, min(3.5, v + mean_shift))) for v in raw_poly]
        except Exception:
            pass

    path: list[list[float]] = []
    for idx, z in enumerate(z_grid):
        xc = filled_xs[idx]
        if prev_path is not None and idx < len(prev_path):
            xc = (1.0 - alpha) * float(prev_path[idx][0]) + alpha * xc
        path.append([round(float(xc), 3), float(z)])
    return path


def _extrapolate_left_lane_x(lanes_3d: list[list[list[float]]] | None, z_val: float) -> float | None:
    """Return interpolated or linearly extrapolated x of the closest ego-left lane at z_val."""
    if not lanes_3d:
        return None
    best_near_x: float | None = None
    best_seg: list[tuple[float, float]] | None = None
    for seg in lanes_3d:
        if not seg or len(seg) < 2:
            continue
        pts = sorted(((float(p[0]), float(p[1])) for p in seg), key=lambda kv: kv[1])
        x0, z0 = pts[0]
        if z0 <= 22.0 and x0 < -0.3:
            if best_near_x is None or x0 > best_near_x:
                best_near_x = x0
                best_seg = pts
    if best_seg is None:
        return None
    if z_val <= best_seg[0][1]:
        return best_seg[0][0]
    for i in range(len(best_seg) - 1):
        x0, z0 = best_seg[i]
        x1, z1 = best_seg[i + 1]
        if z0 <= z_val <= z1 and abs(z1 - z0) > 1e-4:
            return x0 + ((z_val - z0) / (z1 - z0)) * (x1 - x0)
    # Extrapolate past furthest point of the left lane with clamped slope
    x_prev, z_prev = best_seg[-2]
    x_last, z_last = best_seg[-1]
    slope = 0.0
    if abs(z_last - z_prev) > 1e-4:
        slope = max(-0.12, min(0.12, (x_last - x_prev) / (z_last - z_prev)))
    return max(-12.0, min(4.0, x_last + slope * (z_val - z_last)))


def _interp_path_center_x(ego_path: list[list[float]] | None, z_val: float) -> float:
    if not ego_path:
        return 0.0
    if z_val <= float(ego_path[0][1]):
        return float(ego_path[0][0])
    if z_val >= float(ego_path[-1][1]):
        return float(ego_path[-1][0])
    for i in range(len(ego_path) - 1):
        x0, z0 = float(ego_path[i][0]), float(ego_path[i][1])
        x1, z1 = float(ego_path[i + 1][0]), float(ego_path[i + 1][1])
        if z0 <= z_val <= z1 and abs(z1 - z0) > 1e-6:
            t = (z_val - z0) / (z1 - z0)
            return x0 + t * (x1 - x0)
    return 0.0


def compute_ttc_and_risk(
    distance_m: float,
    rel_speed_mps: float | None,
    *,
    closing_eps_mps: float = 0.25,
    caution_ttc_s: float = 4.0,
    warning_ttc_s: float = 2.2,
    caution_dist_m: float = 16.0,
    warning_dist_m: float = 8.0,
) -> tuple[float | None, str]:
    """Compute safe finite TTC (seconds) and FCW risk level from range & closing speed.

    rel_speed_mps convention: negative means target is getting closer (closing).
    """
    dist = max(0.0, float(distance_m))
    ttc_s: float | None = None
    if rel_speed_mps is not None and math.isfinite(rel_speed_mps) and rel_speed_mps < -abs(closing_eps_mps):
        raw_ttc = dist / max(1e-4, -float(rel_speed_mps))
        if math.isfinite(raw_ttc) and raw_ttc <= 99.9:
            ttc_s = round(raw_ttc, 2)

    if (ttc_s is not None and ttc_s <= warning_ttc_s) or dist < warning_dist_m:
        return ttc_s, 'warning'
    if (ttc_s is not None and ttc_s <= caution_ttc_s) or dist < caution_dist_m:
        return ttc_s, 'caution'
    return ttc_s, 'safe'


class CIPVRiskEstimator:
    """Zero-VRAM longitudinal CIPV selector & TTC risk estimator with bounded track history."""

    def __init__(
        self,
        *,
        fps: float = 10.0,
        lane_half_width_m: float = 1.85,
        max_cipv_dist_m: float = 60.0,
        max_history_tracks: int = 128,
        max_stale_frames: int = 15,
        speed_ema_alpha: float = 0.45,
        vel_window_s: float = 0.0,
        min_vel_span_s: float = 0.0,
        max_abs_rel_speed_mps: float = 40.0,
        warning_debounce_frames: int = 1,
        max_warning_dist_m: float | None = None,
    ):
        self.fps = float(fps) if (math.isfinite(fps) and fps > 0.1) else 10.0
        self.lane_half_width_m = float(lane_half_width_m)
        self.max_cipv_dist_m = float(max_cipv_dist_m)
        self.max_history_tracks = max(8, int(max_history_tracks))
        self.max_stale_frames = max(2, int(max_stale_frames))
        self.speed_ema_alpha = float(speed_ema_alpha)
        self.vel_window_s = max(0.0, float(vel_window_s))
        self.min_vel_span_s = max(0.0, float(min_vel_span_s))
        self.max_abs_rel_speed_mps = max(1.0, float(max_abs_rel_speed_mps))
        self.warning_debounce_frames = max(1, int(warning_debounce_frames))
        self.max_warning_dist_m = float(max_warning_dist_m) if max_warning_dist_m is not None else None
        self._history: dict[int, dict] = {}

    def reset(self) -> None:
        self._history.clear()

    def update(
        self,
        frame_index: int,
        objects_3d: list[list[float]],
        ego_path: list[list[float]] | None = None,
        *,
        active_track_ids: set[int] | None = None,
        lanes_3d: list[list[list[float]]] | None = None,
    ) -> tuple[dict, dict[int, dict]]:
        """Update track speed estimates and return (cipv_summary, per_track_metrics)."""
        fi = int(frame_index)
        per_track: dict[int, dict] = {}
        cipv_candidate: tuple[float, dict] | None = None

        for row in objects_3d:
            if len(row) < 8:
                continue
            cat_idx = int(row[0])
            x_m, z_m = float(row[1]), float(row[2])
            breadth_m = float(row[3])
            tid = int(row[7])
            dist_m = round(max(0.0, z_m), 2)

            prev = self._history.get(tid)
            rel_speed: float | None = None
            vx_rel: float | None = None
            max_samples = max(3, int(round(self.vel_window_s * self.fps)) + 1) if self.vel_window_s > 0.0 else 0
            samples: list[tuple[int, float, float]] = []
            if prev is not None and self.vel_window_s > 0.0:
                samples = [s for s in prev.get('samples', ()) if s[0] < fi]
                samples.append((fi, x_m, z_m))
                if len(samples) > max_samples:
                    samples = samples[-max_samples:]
                span_s = (fi - samples[0][0]) / self.fps if len(samples) >= 2 else 0.0
                if len(samples) >= 3 and span_s >= self.min_vel_span_s:
                    f0 = samples[0][0]
                    ts = np.array([(s[0] - f0) / self.fps for s in samples], dtype=np.float64)
                    t_mean = float(ts.mean())
                    dt = ts - t_mean
                    denom = float(np.dot(dt, dt))
                    if denom > 1e-6:
                        zs_arr = np.array([s[2] for s in samples], dtype=np.float64)
                        xs_arr = np.array([s[1] for s in samples], dtype=np.float64)
                        v_raw = float(np.dot(dt, zs_arr - float(zs_arr.mean())) / denom)
                        vx_raw = float(np.dot(dt, xs_arr - float(xs_arr.mean())) / denom)
                        v_lim = self.max_abs_rel_speed_mps
                        v_inst = max(-v_lim, min(v_lim, v_raw))
                        vx_inst = max(-25.0, min(25.0, vx_raw))
                        prev_v = prev.get('v_rel')
                        prev_vx = prev.get('vx_rel')
                        rel_speed = (
                            (1.0 - self.speed_ema_alpha) * float(prev_v) + self.speed_ema_alpha * v_inst
                            if prev_v is not None
                            else v_inst
                        )
                        vx_rel = (
                            (1.0 - self.speed_ema_alpha) * float(prev_vx) + self.speed_ema_alpha * vx_inst
                            if prev_vx is not None
                            else vx_inst
                        )
                        rel_speed = round(float(rel_speed), 2)
                        vx_rel = round(float(vx_rel), 2)
                    else:
                        rel_speed = prev.get('v_rel')
                        vx_rel = prev.get('vx_rel')
                elif fi == int(prev['frame_index']):
                    samples = list(prev.get('samples', ()))
                    rel_speed = prev.get('v_rel')
                    vx_rel = prev.get('vx_rel')
            elif prev is not None:
                df = fi - int(prev['frame_index'])
                dt_s = df / self.fps if df > 0 else 0.0
                if dt_s >= 1e-3:
                    v_lim = self.max_abs_rel_speed_mps
                    v_inst = max(-v_lim, min(v_lim, (z_m - float(prev['z'])) / dt_s))
                    vx_inst = max(-25.0, min(25.0, (x_m - float(prev.get('x', x_m))) / dt_s))
                    prev_v = prev.get('v_rel')
                    prev_vx = prev.get('vx_rel')
                    rel_speed = (
                        (1.0 - self.speed_ema_alpha) * float(prev_v) + self.speed_ema_alpha * v_inst
                        if prev_v is not None
                        else v_inst
                    )
                    vx_rel = (
                        (1.0 - self.speed_ema_alpha) * float(prev_vx) + self.speed_ema_alpha * vx_inst
                        if prev_vx is not None
                        else vx_inst
                    )
                    rel_speed = round(float(rel_speed), 2)
                    vx_rel = round(float(vx_rel), 2)
                else:
                    rel_speed = prev.get('v_rel')
                    vx_rel = prev.get('vx_rel')
            elif self.vel_window_s > 0.0:
                samples = [(fi, x_m, z_m)]

            yaw = float(row[6]) if len(row) >= 7 else 0.0
            lane_cx = _interp_path_center_x(ego_path, z_m)
            lat_off = abs(x_m - lane_cx)
            # Classify motion: oncoming vs same-direction vs roadside parked
            motion_state = 'unknown'
            if rel_speed is not None:
                if abs(yaw) > 2.15 and rel_speed < -6.0:
                    motion_state = 'oncoming'
                elif rel_speed > -3.5:
                    motion_state = 'same_dir'
                elif lat_off > 1.15 and (vx_rel is None or abs(vx_rel) < 0.65):
                    motion_state = 'parked'
                else:
                    motion_state = 'moving'

            ttc_s, raw_risk = compute_ttc_and_risk(dist_m, rel_speed)
            if self.max_warning_dist_m is not None and dist_m > self.max_warning_dist_m and raw_risk == 'warning':
                raw_risk = 'caution'
            if self.warning_debounce_frames > 1:
                prev_warn = int(prev.get('warn_streak', 0)) if prev is not None else 0
                prev_caut = int(prev.get('caut_streak', 0)) if prev is not None else 0
                if prev is not None and fi == int(prev['frame_index']):
                    warn_streak = prev_warn
                    caut_streak = prev_caut
                else:
                    warn_streak = (prev_warn + 1) if raw_risk == 'warning' else 0
                    caut_streak = (prev_caut + 1) if raw_risk in ('caution', 'warning') else 0
                if dist_m < 8.0 or warn_streak >= self.warning_debounce_frames:
                    risk = 'warning'
                elif dist_m < 16.0 or caut_streak >= self.warning_debounce_frames:
                    risk = 'caution'
                else:
                    risk = 'safe'
            else:
                warn_streak = 1 if raw_risk == 'warning' else 0
                caut_streak = 1 if raw_risk in ('caution', 'warning') else 0
                risk = raw_risk

            self._history[tid] = {
                'frame_index': fi,
                'x': x_m,
                'z': z_m,
                'v_rel': rel_speed,
                'vx_rel': vx_rel,
                'samples': samples,
                'warn_streak': warn_streak,
                'caut_streak': caut_streak,
            }
            cls_name = CLASSES[cat_idx] if 0 <= cat_idx < len(CLASSES) else 'Car'
            info = {
                'is_cipv': False,
                'track_id': tid,
                'class': cls_name,
                'x_m': round(x_m, 2),
                'z_m': round(z_m, 2),
                'distance_m': dist_m,
                'rel_speed_mps': rel_speed,
                'vx_rel_mps': vx_rel,
                'motion_state': motion_state,
                'ttc_s': ttc_s,
                'risk_level': risk,
            }
            per_track[tid] = info

            half_corridor = self.lane_half_width_m + 0.35 * max(0.5, breadth_m)
            # Suppress false CAUTION from narrow-street curbside parked cars on the outer corridor fringe
            is_roadside_parked = (motion_state == 'parked' and lat_off > 1.15)
            is_coasted = (active_track_ids is not None and tid not in active_track_ids)
            left_lane_x = _extrapolate_left_lane_x(lanes_3d, z_m)
            outside_left_divider = (left_lane_x is not None and x_m < left_lane_x - 0.30)
            is_diverging_oncoming = (
                rel_speed is not None
                and rel_speed < -10.0
                and vx_rel is not None
                and abs(vx_rel) >= 2.0
                and lat_off > 1.0
            )
            if (
                (not is_roadside_parked)
                and (not is_coasted)
                and (not outside_left_divider)
                and (not is_diverging_oncoming)
                and 2.0 <= z_m <= self.max_cipv_dist_m
                and lat_off <= half_corridor
            ):
                if cipv_candidate is None or z_m < cipv_candidate[0]:
                    cipv_candidate = (z_m, info)

        # Evict stale tracks and cap dict size so long videos cannot leak memory.
        stale = [tid for tid, st in self._history.items() if (fi - int(st['frame_index'])) > self.max_stale_frames]
        for tid in stale:
            self._history.pop(tid, None)
        if len(self._history) > self.max_history_tracks:
            excess = len(self._history) - self.max_history_tracks
            oldest = sorted(self._history.items(), key=lambda kv: int(kv[1]['frame_index']))[:excess]
            for tid, _ in oldest:
                self._history.pop(tid, None)

        if cipv_candidate is not None:
            cipv = dict(cipv_candidate[1])
            cipv['is_cipv'] = True
            per_track[cipv['track_id']]['is_cipv'] = True
            cipv['has_cipv'] = True
            return cipv, per_track

        return {
            'has_cipv': False,
            'is_cipv': False,
            'track_id': None,
            'class': None,
            'x_m': None,
            'z_m': None,
            'distance_m': None,
            'rel_speed_mps': None,
            'ttc_s': None,
            'risk_level': 'safe',
        }, per_track


class LaneTemporalSmoother:
    """Zero-VRAM cross-frame centered-quadratic lane EMA smoother with bounded short-term coasting."""

    Z_REF_M = 15.0

    def __init__(
        self,
        *,
        enabled: bool = True,
        ema_alpha: float = 0.35,
        coast_frames: int = 3,
        coast_decay: float = 0.72,
        max_match_dist_m: float = 1.25,
        max_tracks: int = 32,
        min_coast_hits: int = 2,
        max_coast_abs_x_m: float = 5.5,
        coast_dedup_dist_m: float = 1.15,
    ):
        self.enabled = bool(enabled)
        self.ema_alpha = max(0.05, min(1.0, float(ema_alpha)))
        self.coast_frames = max(0, int(coast_frames))
        self.coast_decay = max(0.1, min(0.99, float(coast_decay)))
        self.max_match_dist_m = max(0.25, float(max_match_dist_m))
        self.max_tracks = max(4, int(max_tracks))
        self.min_coast_hits = max(1, int(min_coast_hits))
        self.max_coast_abs_x_m = max(1.0, float(max_coast_abs_x_m))
        self.coast_dedup_dist_m = max(0.3, float(coast_dedup_dist_m))
        self._next_id = 1
        self._tracks: dict[int, dict] = {}
        self.last_matched_count = 0
        self.last_coasted_count = 0
        self.last_coasted_lanes: list[list[list[float]]] = []
        self.last_coasted_lanes_2d: list[list[list[float]]] = []

    def reset(self) -> None:
        self._next_id = 1
        self._tracks.clear()
        self.last_matched_count = 0
        self.last_coasted_count = 0
        self.last_coasted_lanes = []
        self.last_coasted_lanes_2d = []

    @classmethod
    def _eval_centered(cls, coeffs: np.ndarray, z: np.ndarray | float) -> np.ndarray | float:
        u = np.asarray(z, dtype=np.float64) - cls.Z_REF_M
        return coeffs[0] * (u * u) + coeffs[1] * u + coeffs[2]

    @classmethod
    def _fit_curve(cls, seg: list[list[float]]) -> dict | None:
        if not seg or len(seg) < 2:
            return None
        pts = sorted(((float(p[0]), float(p[1])) for p in seg), key=lambda kv: kv[1])
        xs = np.array([p[0] for p in pts], dtype=np.float64)
        zs = np.array([p[1] for p in pts], dtype=np.float64)
        z_min, z_max = float(zs[0]), float(zs[-1])
        z_span = z_max - z_min
        us = zs - cls.Z_REF_M
        if z_span < 0.5:
            coeffs = np.array([0.0, 0.0, float(xs.mean())], dtype=np.float64)
        elif len(pts) >= 4 and z_span >= 8.0:
            try:
                c2 = np.polyfit(us, xs, deg=2)
                coeffs = np.array([float(np.clip(c2[0], -0.005, 0.005)), float(np.clip(c2[1], -0.35, 0.35)), float(c2[2])], dtype=np.float64)
            except Exception:
                c1 = np.polyfit(us, xs, deg=1)
                coeffs = np.array([0.0, float(np.clip(c1[0], -0.35, 0.35)), float(c1[1])], dtype=np.float64)
        else:
            try:
                c1 = np.polyfit(us, xs, deg=1)
                coeffs = np.array([0.0, float(np.clip(c1[0], -0.35, 0.35)), float(c1[1])], dtype=np.float64)
            except Exception:
                coeffs = np.array([0.0, 0.0, float(xs.mean())], dtype=np.float64)
        z_anchor = min(z_max, max(z_min, 12.0))
        x_anchor = float(cls._eval_centered(coeffs, z_anchor))
        return {
            'coeffs': coeffs,
            'z_min': z_min,
            'z_max': z_max,
            'z_span': z_span,
            'x_anchor': x_anchor,
            'raw': seg,
        }

    @classmethod
    def _curve_distance(cls, tr: dict, obs: dict) -> float:
        lo = max(tr['z_min'], obs['z_min'])
        hi = min(tr['z_max'], obs['z_max'])
        if hi - lo >= 1.0:
            z_grid = np.linspace(lo, hi, 5)
            gap_pen = 0.0
        else:
            z_mid = 0.5 * (max(tr['z_min'], obs['z_min']) + min(tr['z_max'], obs['z_max']))
            z_gap = max(0.0, lo - hi)
            if z_gap > 14.0:
                return 1e6
            z_grid = np.array([z_mid], dtype=np.float64)
            gap_pen = 0.04 * z_gap
        xt = cls._eval_centered(tr['coeffs'], z_grid)
        xo = cls._eval_centered(obs['coeffs'], z_grid)
        # Disallow cross-side swaps across the ego centerline when both curves are well-separated.
        if (xt[0] * xo[0] < 0.0) and abs(float(xt[0] - xo[0])) > 0.9:
            return 1e6
        return float(np.mean(np.abs(xt - xo))) + gap_pen

    @classmethod
    def _sample_track(cls, tr: dict) -> list[list[float]]:
        z_min, z_max = float(tr['z_min']), float(tr['z_max'])
        z_span = max(0.0, z_max - z_min)
        if z_span < 0.5:
            x0 = float(np.clip(cls._eval_centered(tr['coeffs'], z_min), -20.0, 20.0))
            return [[round(x0, 3), round(z_min, 3)], [round(x0, 3), round(z_max, 3)]]
        n_out = min(14, max(4, int(z_span / 3.0) + 1))
        z_grid = np.linspace(z_min, z_max, n_out)
        x_grid = np.clip(cls._eval_centered(tr['coeffs'], z_grid), -20.0, 20.0)
        return [[round(float(x), 3), round(float(z), 3)] for x, z in zip(x_grid, z_grid)]

    @classmethod
    def _min_abs_distance(cls, tr_a: dict, tr_b: dict) -> float:
        lo = max(tr_a['z_min'], tr_b['z_min'])
        hi = min(tr_a['z_max'], tr_b['z_max'])
        if hi - lo < 0.5:
            z_mid = 0.5 * (lo + hi)
            return abs(float(cls._eval_centered(tr_a['coeffs'], z_mid)) - float(cls._eval_centered(tr_b['coeffs'], z_mid)))
        z_grid = np.linspace(lo, hi, 7)
        diff = cls._eval_centered(tr_a['coeffs'], z_grid) - cls._eval_centered(tr_b['coeffs'], z_grid)
        # If sign flips along z, the two curves physically cross each other!
        if float(np.min(diff)) * float(np.max(diff)) <= 0.0:
            return 0.0
        return float(np.min(np.abs(diff)))

    def update(
        self,
        lanes_3d: list[list[list[float]]],
        *,
        lanes_2d: list[list[list[float]]] | None = None,
    ) -> list[list[list[float]]]:
        """Match, EMA-smooth centered quadratic coefficients, and coast briefly missed ego lanes."""
        if not self.enabled:
            self.last_matched_count = len(lanes_3d)
            self.last_coasted_count = 0
            self.last_coasted_lanes = []
            self.last_coasted_lanes_2d = []
            return lanes_3d

        obs_list = []
        for idx, seg in enumerate(lanes_3d):
            fit = self._fit_curve(seg)
            if fit is not None:
                fit['pts_2d'] = lanes_2d[idx] if (lanes_2d is not None and idx < len(lanes_2d)) else None
                obs_list.append(fit)

        # Reject diagonal cross-lane slashes that disagree strongly with the dominant lane slope
        ref_slopes = [
            float(o['coeffs'][1]) for o in obs_list if float(o['z_span']) >= 12.0
        ] + [
            float(tr['coeffs'][1]) for tr in self._tracks.values() if tr['hits'] >= 3 and float(tr['z_span']) >= 12.0
        ]
        if ref_slopes:
            ref_slope = float(np.median(ref_slopes))
            obs_list = [o for o in obs_list if abs(float(o['coeffs'][1]) - ref_slope) <= 0.14]

        track_ids = list(self._tracks.keys())
        matched_t: set[int] = set()
        matched_o: set[int] = set()

        if track_ids and obs_list:
            big_cost = 1e6
            cost = np.full((len(track_ids), len(obs_list)), big_cost, dtype=np.float64)
            for ti, tid in enumerate(track_ids):
                tr = self._tracks[tid]
                for oi, obs in enumerate(obs_list):
                    d = self._curve_distance(tr, obs)
                    if d <= self.max_match_dist_m:
                        cost[ti, oi] = d + 0.08 * tr['age']
            rows, cols = linear_sum_assignment(cost)
            for r, c in zip(rows, cols):
                if cost[r, c] < big_cost * 0.5:
                    tid = track_ids[r]
                    obs = obs_list[c]
                    tr = self._tracks[tid]
                    a = self.ema_alpha
                    # Centered coordinates decouple curvature/slope/offset for jitter-free EMA
                    a_vec = np.array([min(a, 0.25), a, a], dtype=np.float64)
                    tr['coeffs'] = (1.0 - a_vec) * tr['coeffs'] + a_vec * obs['coeffs']
                    tr['coeffs'][0] = float(np.clip(tr['coeffs'][0], -0.005, 0.005))
                    tr['coeffs'][1] = float(np.clip(tr['coeffs'][1], -0.35, 0.35))
                    az = min(0.65, a + 0.20)
                    tr['z_min'] = (1.0 - az) * tr['z_min'] + az * obs['z_min']
                    tr['z_max'] = (1.0 - az) * tr['z_max'] + az * obs['z_max']
                    tr['z_span'] = max(0.0, tr['z_max'] - tr['z_min'])
                    z_anc = min(tr['z_max'], max(tr['z_min'], 12.0))
                    tr['x_anchor'] = float(self._eval_centered(tr['coeffs'], z_anc))
                    tr['pts_2d'] = obs.get('pts_2d')
                    tr['age'] = 0
                    tr['hits'] += 1
                    tr['weight'] = 1.0
                    matched_t.add(tid)
                    matched_o.add(int(c))

        # Spawn new tracks for unmatched observations (ignore tiny far-field noise stubs)
        for oi, obs in enumerate(obs_list):
            if oi in matched_o:
                continue
            if float(obs['z_span']) < 3.0 and float(obs['z_min']) > 16.0:
                continue
            tid = self._next_id
            self._next_id += 1
            self._tracks[tid] = {
                'coeffs': obs['coeffs'].copy(),
                'z_min': obs['z_min'],
                'z_max': obs['z_max'],
                'z_span': obs['z_span'],
                'x_anchor': obs['x_anchor'],
                'pts_2d': obs.get('pts_2d'),
                'age': 0,
                'hits': 1,
                'weight': 1.0,
            }
            matched_t.add(tid)

        # Age unmatched tracks with decaying weight and expire beyond coast_frames
        stale = []
        for tid, tr in self._tracks.items():
            if tid not in matched_t:
                tr['age'] += 1
                tr['weight'] *= self.coast_decay
                tr['coeffs'][0] *= 0.90
                if tr['age'] > self.coast_frames:
                    stale.append(tid)
        for tid in stale:
            self._tracks.pop(tid, None)

        # Bounded cache enforcement for long video stability
        if len(self._tracks) > self.max_tracks:
            excess = len(self._tracks) - self.max_tracks
            victims = sorted(
                self._tracks.items(),
                key=lambda kv: (-kv[1]['age'], kv[1]['hits'], kv[1]['weight']),
            )[:excess]
            for tid, _ in victims:
                self._tracks.pop(tid, None)

        out_lanes: list[list[list[float]]] = []
        active_tracks: list[dict] = []
        cand_active = sorted(
            (tr for tr in self._tracks.values() if tr['age'] == 0),
            key=lambda tr: (-float(tr['z_span']), -int(tr['hits']), abs(float(tr['x_anchor']))),
        )
        for tr in cand_active:
            # Suppress shorter active segments that physically cross a longer established lane
            if any(self._min_abs_distance(tr, ref) == 0.0 for ref in active_tracks):
                continue
            out_lanes.append(self._sample_track(tr))
            active_tracks.append(tr)

        coasted_lanes: list[list[list[float]]] = []
        coasted_lanes_2d: list[list[list[float]]] = []
        coasted_tracks: list[dict] = []
        # Emit established ego-relevant missed tracks without double-line ghosts or X-crossings
        cand_coasted = sorted(
            (tr for tr in self._tracks.values() if 0 < tr['age'] <= self.coast_frames),
            key=lambda tr: (tr['age'], -tr['hits'], abs(tr['x_anchor'])),
        )
        for tr in cand_coasted:
            if tr['hits'] < self.min_coast_hits:
                continue
            if abs(float(tr['x_anchor'])) > self.max_coast_abs_x_m:
                continue
            refs = active_tracks + coasted_tracks
            if any(
                self._curve_distance(tr, ref) < self.coast_dedup_dist_m
                or self._min_abs_distance(tr, ref) < 0.85
                for ref in refs
            ):
                continue
            seg = self._sample_track(tr)
            out_lanes.append(seg)
            coasted_lanes.append(seg)
            if tr.get('pts_2d') is not None and len(tr['pts_2d']) >= 2:
                coasted_lanes_2d.append(tr['pts_2d'])
            coasted_tracks.append(tr)

        self.last_matched_count = len(active_tracks)
        self.last_coasted_count = len(coasted_lanes)
        self.last_coasted_lanes = coasted_lanes
        self.last_coasted_lanes_2d = coasted_lanes_2d
        return out_lanes
