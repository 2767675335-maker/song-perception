"""Monocular ground-plane 3D lifting, BEV tracking, and ego driving-path estimation."""
from __future__ import annotations

import math

CLASSES = ('Car', 'Pedestrian', 'Cyclist')
CANONICAL_SIZES = {
    'Car': (1.85, 4.45, 1.55),
    'Pedestrian': (0.65, 0.65, 1.70),
    'Cyclist': (0.75, 1.85, 1.65),
}


class MonocularGroundProjector:
    """Approximate pinhole ground-plane projector for arbitrary single-camera driving videos."""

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

    def project_point(self, u: float, v: float) -> tuple[float, float] | None:
        if v <= self.cy + 4.0:
            return None
        z = (self.f * self.camera_height_m) / (v - self.cy)
        if not (2.0 <= z <= 70.0):
            return None
        x = ((u - self.cx) / self.f) * z
        if abs(x) > 22.0:
            return None
        return float(x), float(z)

    def project_lane(self, points) -> list[list[list[float]]]:
        segments: list[list[list[float]]] = []
        current: list[list[float]] = []
        for pt in points:
            proj = self.project_point(float(pt[0]), float(pt[1]))
            if proj is not None:
                current.append([round(proj[0], 3), round(proj[1], 3)])
            else:
                if len(current) >= 2:
                    segments.append(current)
                current = []
        if len(current) >= 2:
            segments.append(current)
        return segments

    def lift_box_2d(
        self, cls_name: str, bbox_xyxy: list[float] | tuple[float, float, float, float]
    ) -> tuple[float, float, float, float, float] | None:
        if cls_name not in CANONICAL_SIZES:
            return None
        x1, y1, x2, y2 = (float(v) for v in bbox_xyxy)
        breadth, length, height = CANONICAL_SIZES[cls_name]
        u_mid = 0.5 * (x1 + x2)
        box_h = max(y2 - y1, 8.0)
        z_prior = (self.f * height) / box_h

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
    """Lightweight class-aware BEV nearest-neighbor tracker with EMA position/yaw smoothing."""

    def __init__(self, *, max_dist_m: float = 4.5, max_age: int = 3, alpha: float = 0.45):
        self.max_dist_m = float(max_dist_m)
        self.max_age = int(max_age)
        self.alpha = float(alpha)
        self._next_id = 1
        self._tracks: dict[int, dict] = {}

    def reset(self) -> None:
        self._next_id = 1
        self._tracks.clear()

    def update(self, detections: list[dict], projector: MonocularGroundProjector) -> list[list[float]]:
        """Update tracks from 2D detections and return reality-view 3D object tuples.

        Each returned row: [cat_idx, x, z, breadth, length, height, yaw, track_id, conf]
        """
        parsed = []
        for det in detections:
            cls_name = det['class']
            lifted = projector.lift_box_2d(cls_name, det['bbox_xyxy'])
            if lifted is None:
                continue
            x, z, breadth, length, height = lifted
            parsed.append({
                'cat': CLASSES.index(cls_name),
                'x': x,
                'z': z,
                'breadth': breadth,
                'length': length,
                'height': height,
                'conf': float(det.get('confidence', 0.0)),
                'det': det,
            })

        matched_track_ids: set[int] = set()
        matched_det_idxs: set[int] = set()
        pairs = []
        for tid, tr in self._tracks.items():
            for di, d in enumerate(parsed):
                if tr['cat'] != d['cat']:
                    continue
                dist = math.hypot(tr['x'] - d['x'], tr['z'] - d['z'])
                if dist <= self.max_dist_m:
                    pairs.append((dist, tid, di))
        pairs.sort(key=lambda item: item[0])

        for _, tid, di in pairs:
            if tid in matched_track_ids or di in matched_det_idxs:
                continue
            matched_track_ids.add(tid)
            matched_det_idxs.add(di)
            tr = self._tracks[tid]
            d = parsed[di]
            dx, dz = d['x'] - tr['x'], d['z'] - tr['z']
            disp = math.hypot(dx, dz)
            if disp >= 0.35:
                yaw_obs = math.atan2(dx, dz)
                tr['yaw'] = (1.0 - self.alpha) * tr['yaw'] + self.alpha * yaw_obs
            else:
                tr['yaw'] *= 0.85
            tr['x'] = (1.0 - self.alpha) * tr['x'] + self.alpha * d['x']
            tr['z'] = (1.0 - self.alpha) * tr['z'] + self.alpha * d['z']
            tr['conf'] = d['conf']
            tr['age'] = 0
            d['det']['track_id'] = tid

        for di, d in enumerate(parsed):
            if di in matched_det_idxs:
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
                'yaw': 0.0,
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
