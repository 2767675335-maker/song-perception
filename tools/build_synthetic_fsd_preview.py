#!/usr/bin/env python3
"""Build a 60-frame synthetic replay packet for the FSD v15 Reality View.

Runs fully offline without weights, videos or GPU: the packet reproduces the
exact ``reality_view`` frame contract consumed by ``tools/reality_view.html``
(objects / lanes / ego_path / cipv / lighting / route / depth_active / image)
so the upgraded UI can be previewed directly in a browser.

Scenario layout (10 fps, 6 s):
  frames  0-29 : daytime highway, multi-lane traffic, lane change + cyclist
  frames 30-59 : night city, pedestrian crossing, oncoming traffic,
                 lead car (CIPV) closing to caution then warning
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
DEFAULT_OUTPUT = ROOT / 'docs/preview_fsd_v15_synthetic.html'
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


def lane_pair(z_max: float, x_offset: float, curve: float):
    zs = [4.0, 9.0, 15.0, 22.0, 30.0, 40.0]
    left, right = [], []
    for z in zs:
        if z > z_max:
            break
        bend = curve * (z / 40.0) ** 2 * 4.0
        left.append([round(x_offset - 1.85 + bend, 3), z])
        right.append([round(x_offset + 1.85 + bend, 3), z])
    return [seg for seg in (left, right) if len(seg) >= 2]


def build_frames() -> list[dict]:
    frames = []
    for i in range(N_FRAMES):
        is_night = i >= 30
        t = i / FPS
        # Scenario-local time
        lt = (i % 30) / FPS
        curve = 0.9 if (6 <= i % 30 <= 14) else 0.0
        ego_x = 0.9 * math.sin(max(0.0, min(1.0, (lt - 1.2) / 2.2)) * math.pi) * (1 if not is_night else -1)
        ego_path = [[round(ego_x + curve * (z / 40.0) ** 2 * 2.0, 3), z] for z in (3, 8, 14, 21, 28, 36, 45)]

        objects = []
        # Lead vehicle (CIPV track_id 11): steady in day, closing hard at night
        if not is_night:
            lead_z = 24.0 - 0.12 * i
            lead_x = ego_x * 0.8
            lead_yaw = 0.0
        else:
            k = i - 30
            # 18 m -> 6.8 m over 30 frames: caution -> warning thresholds handled in cipv block
            lead_z = 18.0 - 0.37 * k
            lead_x = ego_x * 0.85 + 0.12 * math.sin(k / 5.0)
            lead_yaw = 0.03 * math.sin(k / 4.0)
        objects.append([0, round(lead_x, 3), round(lead_z, 3), 1.85, 4.45, 1.55, round(lead_yaw, 3), 11, 0.92])

        # Multi-lane traffic with stable track IDs
        lane_specs = [
            (21, -3.6, 32.0, -0.10, 1.85, 4.45, 1.55),
            (22, 3.7, 27.0, -0.06, 1.85, 4.45, 1.55),
            (23, -3.8, 16.0, 0.04, 1.85, 4.45, 1.55),
            (24, 3.9, 38.0, -0.14, 2.5, 9.0, 3.0),     # truck
            (25, -3.4, 52.0, -0.02, 1.85, 4.45, 1.55),
        ]
        for tid, x0, z0, vz, b, ln, hh in lane_specs:
            z = z0 + vz * (i if not is_night else i - 30)
            if 4.0 < z < 70.0:
                # gentle lane-change wobble for tid 22
                xx = x0 + (0.55 * math.sin((i - 8) / 9.0) if tid == 22 else 0.0)
                objects.append([0, round(xx, 3), round(z, 3), b, ln, hh, 0.0, tid, 0.86])

        # Oncoming vehicle at night (yaw ~ pi, moving toward ego)
        if is_night:
            k = i - 30
            z_on = 52.0 - 0.9 * k
            if z_on > 5.0:
                objects.append([0, -5.4, round(z_on, 3), 1.85, 4.45, 1.55, round(math.pi, 3), 31, 0.88])

        # Pedestrian crossing at night (frames 40-52)
        if is_night:
            k = i - 30
            if 8 <= k <= 24:
                px = -5.5 + (k - 8) * 0.48
                objects.append([1, round(px, 3), 9.5, 0.72, 0.72, 1.70, 0.0, 41, 0.8])

        # Cyclist on the right shoulder during daytime
        if not is_night and 2 <= i <= 26:
            objects.append([2, 4.4, round(14.0 + 0.11 * i, 3), 0.8, 1.8, 1.65, 0.0, 51, 0.8])

        lanes = lane_pair(40.0, 0.0, curve)
        lanes += lane_pair(44.0, -3.7, curve)[:1]
        lanes += lane_pair(44.0, 3.7, curve)[1:]

        # CIPV risk logic mirrors compute_ttc_and_risk thresholds
        has_cipv = True
        cipv_dist = lead_z - 4.45
        rel_speed = -0.12 * FPS if not is_night else (-0.37 * FPS if i >= 34 else 0.0)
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
            'z_m': round(lead_z, 2),
            'rel_speed_mps': round(rel_speed, 2),
            'ttc_s': round(ttc, 2) if ttc is not None else None,
            'risk_level': risk,
        }

        frames.append({
            'id': f'{i:06d}',
            'raw': i,
            'objects': objects,
            'lanes': lanes,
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
