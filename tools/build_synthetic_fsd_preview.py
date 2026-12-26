#!/usr/bin/env python3
"""Build a 60-frame synthetic replay packet for the FSD v15 Reality View.

Runs fully offline without weights, videos or GPU: the packet reproduces the
exact ``reality_view`` frame contract consumed by ``tools/reality_view.html``
(objects / lanes / ego_path / cipv / lighting / route / depth_active / image)
so the upgraded UI can be previewed directly in a browser.

Scenario layout (10 fps, 6 s, ego cruising at 13.5 m/s):
  frames  0-29 : daytime highway, multi-lane traffic, lane change + cyclist
  frames 30-59 : night city, pedestrian crossing, oncoming traffic,
                 lead car (CIPV) closing to caution then warning

The road (lane markings, traffic, weave) is anchored in world coordinates: every
frame expresses it in the ego frame while the world stays put, so the viewer keeps
the road still and only the car moves. Travel is continuous over all 60 frames
(travel = SPEED_MPS * i / FPS), dashed dividers and traffic pass by as in a real
perception replay and oncoming / crossing actors really pass the ego.
"""
from __future__ import annotations

import argparse
import base64
import json
import math
from pathlib import Path

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
TEMPLATE = ROOT / 'tools/reality_view.html'
THREE_ASSET = ROOT / 'tools/assets/three.min.js'
DEFAULT_OUTPUT = ROOT / 'outputs/preview_fsd_v15_synthetic.html'
FPS = 10
N_FRAMES = 60


def placeholder_frame(idx: int, is_night: bool, warning: bool) -> str:
    """Low-cost synthetic camera frame so the PiP panel has live content."""
    w, h = 320, 180
    img = np.zeros((h, w, 3), dtype=np.uint8)
    if is_night:
        img[:] = (24, 18, 14)
    else:
        top = np.linspace(190, 120, h // 2).reshape(-1, 1, 1)
        img[: h // 2, :, 0] = top[:, 0, 0][:, None]
        img[: h // 2, :, 1] = (top[:, 0, 0] * 0.78)[:, None]
        img[: h // 2, :, 2] = (top[:, 0, 0] * 0.55)[:, None]
        img[h // 2:] = (46, 48, 52)
    # Road trapezoid
    poly = np.array([[w * 0.42, h * 0.52], [w * 0.58, h * 0.52], [w * 0.98, h], [w * 0.02, h]], np.int32)
    cv2.fillPoly(img, [poly], (28, 28, 30))
    # Lane dashes moving with frame index
    for lane_x in (-0.28, 0.0, 0.28):
        for d in range(6):
            t = ((d + (idx % 10) / 10.0) / 6.0) ** 1.7
            y = int(h * (0.52 + 0.48 * t))
            x0 = int(w * 0.5 + lane_x * w * (0.16 + 0.82 * t))
            cv2.line(img, (x0, y), (x0, y + max(2, int(10 * t))), (205, 205, 195), max(1, int(2 * t + 1)))
    # Lead vehicle box
    cv2.rectangle(img, (w // 2 - 26, h // 2 + 18), (w // 2 + 26, h // 2 + 58), (60, 130, 190), 2)
    if warning:
        cv2.rectangle(img, (6, 6), (w - 7, h - 7), (40, 40, 230), 3)
    # HUD text
    cv2.putText(img, f'F{idx:02d} {"NIGHT" if is_night else "DAY"}', (10, 22),
                cv2.FONT_HERSHEY_SIMPLEX, 0.5, (235, 240, 245), 1, cv2.LINE_AA)
    ok, jpeg = cv2.imencode('.jpg', img, [cv2.IMWRITE_JPEG_QUALITY, 62])
    if not ok:
        raise RuntimeError('cv2.imencode failed')
    return base64.b64encode(jpeg.tobytes()).decode('ascii')


SPEED_MPS = 13.5           # ego cruise speed (matches the viewer's world-locked travel)
SCENE_FRAMES = 30
LANE_HALF = 1.85           # lane width 3.7 m
WEAVE_AMP = 0.75           # lane-keeping weave of the ego inside its lane (m)
DASH_LEN = 4.0
DASH_PERIOD = 10.0
PATH_STATIONS = (2.0, 5.0, 9.0, 14.0, 20.0, 27.0, 35.0, 44.0)


def ego_weave(t: float, is_night: bool) -> float:
    """Lane-keeping weave of the ego around its lane centre (m), continuous across the day/night switch.

    Global time t (s): day lobe 0 -> +A -> 0 over [0.2, 3.0] s, night lobe 0 -> -A -> 0 over [3.0, 5.8] s.
    Both lobes meet at zero at t = 3.0 s, so the ego's world lateral position never jumps.
    """
    if is_night:
        s = max(0.0, min(1.0, (t - 3.0) / 2.8))
        return -WEAVE_AMP * math.sin(s * math.pi)
    s = max(0.0, min(1.0, (t - 0.2) / 2.8))
    return WEAVE_AMP * math.sin(s * math.pi)


def world_to_ego(x_world: float, z_rel: float, ego_wx: float) -> list[float]:
    """World-anchored point (world lateral x, ego-frame forward distance) -> ego-frame [x, z]."""
    return [round(x_world - ego_wx, 3), round(z_rel, 3)]


def build_lanes(travel: float, ego_wx: float) -> list[list[list[float]]]:
    """World-anchored lane markings expressed in the ego frame: solid edges + dashed dividers.

    The markings stay fixed to the road; the ego frame only sees the stretch around the
    car, so every frame reports the same world lines from a new ego position.
    """
    lanes = []
    stations = (-10.0, -4.0, 2.0, 8.0, 14.0, 20.0, 27.0, 34.0, 42.0, 50.0, 58.0, 65.0)
    for x_off in (-3.0 * LANE_HALF, 3.0 * LANE_HALF):
        lanes.append([world_to_ego(x_off, z, ego_wx) for z in stations])
    z_lo, z_hi = -12.0, 70.0
    k0 = int(math.floor((travel + z_lo) / DASH_PERIOD)) - 1
    k1 = int(math.ceil((travel + z_hi) / DASH_PERIOD)) + 1
    for k in range(k0, k1 + 1):
        w0 = k * DASH_PERIOD
        if w0 + DASH_LEN - travel < z_lo or w0 - travel > z_hi:
            continue
        for x_off in (-LANE_HALF, LANE_HALF):
            lanes.append([world_to_ego(x_off, w0 + DASH_LEN * i / 4.0 - travel, ego_wx)
                          for i in range(5)])
    return lanes


def build_ego_path(travel: float, ego_wx: float) -> list[list[float]]:
    """FSD corridor: starts at the car and eases onto the lane centre ahead."""
    pts = []
    for z in PATH_STATIONS:
        u = max(0.0, min(1.0, (z - 2.0) / 13.0))
        w = u * u * (3.0 - 2.0 * u)
        lane_rel = -ego_wx
        pts.append([round(lane_rel * w, 3), z])
    return pts


def build_frames() -> list[dict]:
    frames = []
    for i in range(N_FRAMES):
        is_night = i >= 30
        k = i - 30 if is_night else i
        # Continuous world travel over all 60 frames (one straight road; the night scenario is the same road later on)
        travel = SPEED_MPS * i / FPS
        ego_wx = ego_weave(i / FPS, is_night)
        ego_path = build_ego_path(travel, ego_wx)

        objects = []
        # Lead vehicle (CIPV track_id 11): steady in day, closing hard at night
        if not is_night:
            lead_z = 24.0 - 0.12 * k
            lead_wob = 0.0
            lead_yaw = 0.0
        else:
            # Picks up exactly where the day ended (24 - 0.12 * 30 = 20.4 m) and closes at 4.4 m/s:
            # 20.4 m -> 7.64 m over 30 frames, caution (k=4..6) -> warning (k=7..29)
            lead_z = 20.4 - 0.44 * k
            lead_wob = 0.12 * math.sin(k / 5.0)
            lead_yaw = 0.03 * math.sin(k / 4.0)
        lead_x, lead_zr = world_to_ego(lead_wob, lead_z, ego_wx)
        objects.append([0, lead_x, lead_zr, 1.85, 4.45, 1.55, round(lead_yaw, 3), 11, 0.92])

        # Multi-lane traffic with stable track IDs, anchored in their world lanes
        lane_specs = [
            (21, -3.7, 0.0, 32.0, -0.10, 1.85, 4.45, 1.55),
            (22, 3.7, 0.55, 27.0, -0.06, 1.85, 4.45, 1.55),
            (23, -3.7, 0.0, 16.0, 0.04, 1.85, 4.45, 1.55),
            (24, 3.7, 0.0, 38.0, -0.14, 2.5, 9.0, 3.0),     # truck
            (25, -3.7, 0.0, 52.0, -0.02, 1.85, 4.45, 1.55),
        ]
        for tid, x_lane, wob, z0, vz, b, ln, hh in lane_specs:
            # World-anchored traffic keeps moving on the global clock: no pops at the day/night switch
            z_rel = z0 + vz * i
            if 4.0 < z_rel < 70.0:
                wob_x, yaw = 0.0, 0.0
                if tid == 22 and wob:
                    # gentle lane-change wobble, heading follows its lateral slope
                    wob_x = wob * math.sin((i - 8) / 9.0)
                    d_sin = math.sin((i - 7.5) / 9.0) - math.sin((i - 8.5) / 9.0)
                    yaw = round(math.atan2(wob * d_sin, (SPEED_MPS + vz * FPS) / FPS), 3)
                xr, zr = world_to_ego(x_lane + wob_x, z_rel, ego_wx)
                objects.append([0, xr, zr, b, ln, hh, yaw, tid, 0.86])

        # Oncoming vehicle at night: closes and passes the ego in the left lane
        if is_night:
            z_on = 52.0 - 1.95 * k
            if z_on > -6.0:
                xr, zr = world_to_ego(-3.7, z_on, ego_wx)
                objects.append([0, xr, zr, 1.85, 4.45, 1.55, round(math.pi, 3), 31, 0.88])

        # Pedestrian crossing at night: walks off the left verge onto the crosswalk as the ego approaches
        if is_night:
            z_ped = 35.1 - (SPEED_MPS / FPS) * k
            if z_ped > -5.0:
                px = -5.5 + (k - 8) * 0.48
                xr, zr = world_to_ego(px, z_ped, ego_wx)
                objects.append([1, xr, zr, 0.72, 0.72, 1.70, 0.0, 41, 0.8])

        # Cyclist on the right shoulder: the ego slowly closes in on it (keeps rolling into the night)
        if i >= 2:
            z_cyc = 26.0 - 0.6 * i
            if z_cyc > -5.0:
                xr, zr = world_to_ego(4.6, z_cyc, ego_wx)
                objects.append([2, xr, zr, 0.8, 1.8, 1.65, 0.0, 51, 0.8])

        lanes = build_lanes(travel, ego_wx)

        # CIPV risk logic mirrors compute_ttc_and_risk thresholds
        has_cipv = True
        cipv_dist = lead_zr - 4.45
        rel_speed = -0.12 * FPS if not is_night else (-0.44 * FPS if i >= 34 else 0.0)
        ttc = cipv_dist / -rel_speed if rel_speed < -0.05 else None
        if not is_night:
            risk = 'safe'
        elif ttc is not None and ttc <= 3.0:
            risk = 'warning'
        elif ttc is not None and ttc <= 4.0:
            risk = 'caution'
        else:
            risk = 'safe'
        cipv = {
            'has_cipv': has_cipv,
            'track_id': 11,
            'distance_m': round(cipv_dist, 2),
            'z_m': round(lead_zr, 2),
            'rel_speed_mps': round(rel_speed, 2),
            'ttc_s': round(ttc, 2) if ttc is not None else None,
            'risk_level': risk,
        }

        frames.append({
            'id': f'{i:06d}',
            'raw': i,
            'objects': objects,
            'lanes': lanes,
            'lane_count': 4,
            'ego_path': ego_path,
            'cipv': cipv,
            'lighting': {'is_night': is_night},
            'route': 'highway' if not is_night else 'city_night',
            'depth_active': True,
            'counts': {
                'Car': sum(1 for o in objects if o[0] == 0),
                'Pedestrian': sum(1 for o in objects if o[0] == 1),
                'Cyclist': sum(1 for o in objects if o[0] == 2),
            },
            'image': placeholder_frame(i, is_night, risk == 'warning'),
        })
    return frames


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path, default=DEFAULT_OUTPUT)
    args = parser.parse_args()

    packet = {
        'drive': 'synthetic_fsd_v15_60fr',
        'source': 'monocular_video',
        'mode': 'realtime',
        'model_info': {'object_model': 'YOLO26s', 'depth_model': 'DA2-Metric-S'},
        'fps': FPS,
        'frames': build_frames(),
    }
    template = TEMPLATE.read_text(encoding='utf-8')
    three_src = THREE_ASSET.read_text(encoding='utf-8') if THREE_ASSET.is_file() else ''
    if '__THREE_JS_INLINE__' not in template or '__REPLAY_DATA__' not in template:
        raise SystemExit('reality_view.html template placeholders missing')
    html = template.replace('__THREE_JS_INLINE__', three_src, 1).replace(
        '__REPLAY_DATA__', json.dumps(packet, separators=(',', ':'), allow_nan=False), 1)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(html, encoding='utf-8')
    warn = sum(1 for f in packet['frames'] if f['cipv']['risk_level'] == 'warning')
    caution = sum(1 for f in packet['frames'] if f['cipv']['risk_level'] == 'caution')
    print(f'{args.output} | {len(packet["frames"])} frames | caution={caution} warning={warn} | '
          f'{args.output.stat().st_size / 1e6:.2f} MB')


if __name__ == '__main__':
    main()
