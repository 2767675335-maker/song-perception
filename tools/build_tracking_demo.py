#!/usr/bin/env python3
"""Render a bird's-eye-view tracking demo from existing three-class predictions.

The tracker consumes detections only, so this script never trains anything and
never touches the holdout split.  Frames are chained inside one single KITTI
drive so that consecutive samples belong to one continuous recording, and the
real raw frame index is used to derive the time step between samples.
"""
import argparse
import importlib.util
import json
from collections import defaultdict
from pathlib import Path
import pickle

import cv2
import imageio
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT/'data/processed/kitti_three_class_seed666'
DEFAULT_PREDICTIONS = ROOT/'outputs/three_class/local_pointpillars_batch_pilot/batch2_full_validation/result.pkl'
MAPPING = Path('/home/sti/下载/kitti/training/devkit_object/mapping')
OUTPUT = ROOT/'outputs/three_class/tracking_demo'

FAR, HALF_WIDTH, HEIGHT = 69.12, 39.68, 520
COLORS = {'Car': (230, 140, 40), 'Pedestrian': (60, 60, 220), 'Cyclist': (60, 200, 230)}


def load_module(name, file):
    spec = importlib.util.spec_from_file_location(name, ROOT / file)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


tracker_module = load_module('song_tracker', 'src/tracking/tracker.py')


def drive_index():
    """Map dataset frame id -> (drive name, raw frame index) using the KITTI mapping."""
    numbers = [int(x) for x in (MAPPING/'train_rand.txt').read_text().strip().split(',')]
    rows = [line.split() for line in (MAPPING/'train_mapping.txt').read_text().splitlines()]
    return {index: (rows[value - 1][1], int(rows[value - 1][2])) for index, value in enumerate(numbers)}


def project(points):
    x = (points[:, 1] + HALF_WIDTH) / (2 * HALF_WIDTH) * (HEIGHT - 1)
    y = (FAR - points[:, 0]) / FAR * (HEIGHT - 1)
    return np.stack([x, y], axis=1)


def bev_background(cloud, focal=None):
    points = np.fromfile(cloud, dtype=np.float32).reshape(-1, 4)
    if focal is not None:
        keep = (points[:, 0] >= focal[0]) & (points[:, 0] <= focal[1]) & (np.abs(points[:, 1]) <= focal[2])
        points = points[keep]
    visible = (points[:, 0] >= 0) & (points[:, 0] <= FAR) & (np.abs(points[:, 1]) <= HALF_WIDTH) & (points[:, 2] >= -3) & (points[:, 2] <= 2)
    canvas = np.full((HEIGHT, HEIGHT, 3), (18, 16, 14), np.uint8)
    pixel = project(points[visible]).astype(int)
    canvas[pixel[:, 1], pixel[:, 0]] = (100, 92, 78)
    for distance in range(10, int(FAR), 10):
        row = int((FAR - distance) / FAR * (HEIGHT - 1))
        cv2.line(canvas, (0, row), (HEIGHT - 1, row), (44, 40, 34), 1)
        cv2.putText(canvas, f'{distance} m', (6, row - 4), cv2.FONT_HERSHEY_SIMPLEX, .32, (150, 140, 120), 1, cv2.LINE_AA)
    centre = int(HEIGHT / 2)
    cv2.line(canvas, (centre, 0), (centre, HEIGHT - 1), (44, 40, 34), 1)
    return canvas


def box_polygon(box):
    x, y, _, length, width, _, yaw = box
    local = np.array([[.5, .5], [-.5, .5], [-.5, -.5], [.5, -.5]]) * np.array([length, width])
    rotation = np.array([[np.cos(yaw), -np.sin(yaw)], [np.sin(yaw), np.cos(yaw)]])
    return project(local @ rotation.T + np.array([x, y])).astype(np.int32)


def draw_tracks(canvas, tracks, trail_length=24):
    for order, track in enumerate(sorted(tracks, key=lambda t: -t.box[0])):
        color = COLORS.get(track.cls, (200, 200, 200))
        history = track.history[-trail_length:]
        if len(history) > 1:
            points = np.array([[x, y] for _, x, y in history], dtype=float)
            trail = project(points).astype(np.int32)
            for index in range(len(trail) - 1):
                shade = int(50 + 150 * index / max(1, len(trail) - 1))
                cv2.line(canvas, tuple(trail[index]), tuple(trail[index + 1]),
                         tuple(int(c * shade / 200) for c in color), 1, cv2.LINE_AA)
        cv2.polylines(canvas, [box_polygon(track.box)], True, color, 2, cv2.LINE_AA)
        anchor = project(np.array([[track.box[0], track.box[1]]]))[0].astype(int)
        speed = float(np.hypot(*track.velocity))
        label = f'{track.id} {speed:.0f}'
        (width, height), _ = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, .38, 1)
        top = anchor[1] - 12 - (order % 3) * 13
        left = min(max(anchor[0] - width // 2, 2), HEIGHT - width - 4)
        cv2.rectangle(canvas, (left - 2, top - height - 2), (left + width + 2, top + 2), color, -1)
        cv2.putText(canvas, label, (left, top), cv2.FONT_HERSHEY_SIMPLEX, .38, (12, 10, 8), 1, cv2.LINE_AA)
    return canvas


def hud(canvas, index, total, frame_id, drive, counts):
    cv2.rectangle(canvas, (0, 0), (HEIGHT - 1, 34), (10, 9, 8), -1)
    cv2.putText(canvas, f'frame {index+1}/{total}  KITTI {frame_id}  {drive[:19]}',
                (8, 23), cv2.FONT_HERSHEY_SIMPLEX, .46, (235, 230, 220), 1, cv2.LINE_AA)
    for row, (name, color) in enumerate(COLORS.items()):
        top = 48 + row * 17
        cv2.rectangle(canvas, (10, top), (24, top + 9), color, -1)
        cv2.putText(canvas, f'{name} {counts.get(name, 0)}', (30, top + 9),
                    cv2.FONT_HERSHEY_SIMPLEX, .38, (210, 205, 195), 1, cv2.LINE_AA)
    cv2.putText(canvas, 'id speed m/s', (10, 48 + 3 * 17 + 4),
                cv2.FONT_HERSHEY_SIMPLEX, .34, (150, 145, 135), 1, cv2.LINE_AA)
    return canvas


def summarise(records, frames):
    lengths = [len(record['history']) for record in records]
    lifetimes = [record['last'] - record['first'] + 1 for record in records]
    return {
        'frames': frames,
        'tracks': len(records),
        'tracks_at_least_3_frames': int(sum(1 for length in lengths if length >= 3)),
        'mean_observed_frames': round(float(np.mean(lengths)), 3) if lengths else 0.0,
        'median_observed_frames': float(np.median(lengths)) if lengths else 0.0,
        'longest_track_frames': int(max(lengths)) if lengths else 0,
        'tracks_per_frame': round(len(records) / frames, 3) if frames else 0.0,
        'by_class': {
            cls: int(sum(1 for record in records if record['cls'] == cls))
            for cls in ('Car', 'Pedestrian', 'Cyclist')
        },
        'mean_track_lifetime_frames': round(float(np.mean(lifetimes)), 3) if lifetimes else 0.0,
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--predictions', type=Path, default=DEFAULT_PREDICTIONS)
    parser.add_argument('--drive', default='2011_09_26_drive_0009_sync')
    parser.add_argument('--max-frames', type=int, default=160)
    parser.add_argument('--output', type=Path, default=OUTPUT)
    parser.add_argument('--min-iou', type=float, default=.05)
    parser.add_argument('--max-age', type=int, default=2)
    parser.add_argument('--min-score', type=float, default=.3)
    parser.add_argument('--min-hits', type=int, default=2)
    args = parser.parse_args()

    mapping = drive_index()
    predictions = pickle.load(args.predictions.open('rb'))
    frames = defaultdict(list)
    for entry in predictions:
        drive, raw = mapping[int(entry['frame_id'])]
        frames[drive].append((raw, entry['frame_id']))
    if args.drive not in frames:
        raise SystemExit(f'drive {args.drive} is not present in {args.predictions}')
    sequence = sorted(frames[args.drive])[:args.max_frames]

    tracker = tracker_module.Tracker(scan_period=.1, min_iou=args.min_iou, max_age=args.max_age, min_hits=args.min_hits)
    records = {}
    rendered = []
    seen = set()
    continued = observed = 0
    for index, (raw, frame_id) in enumerate(sequence):
        entry = next(item for item in predictions if item['frame_id'] == frame_id)
        boxes = np.asarray(entry['boxes_lidar'], dtype=float).reshape(-1, 7)
        keep = np.asarray(entry['score']) >= args.min_score
        boxes = boxes[keep]
        classes = [str(name) for name, kept in zip(entry['name'], keep) if kept]
        tracks = tracker.step(boxes, classes, frame_id=raw)
        fresh = {t.id for t in tracks} - seen
        seen |= {t.id for t in tracks}
        continued += len(tracks) - len(fresh)
        observed += len(tracks)
        for track in tracks:
            records.setdefault(track.id, {'cls': track.cls, 'first': raw, 'last': raw, 'history': []})
            records[track.id]['last'] = raw
            records[track.id]['history'].append((raw, *track.history[-1][1:]))
        background = bev_background(DATA/f'training/velodyne/{frame_id}.bin')
        canvas = draw_tracks(background, tracks)
        counts = {cls: sum(1 for t in tracks if t.cls == cls) for cls in COLORS}
        rendered.append(hud(canvas, index, len(sequence), frame_id, args.drive, counts))

    args.output.mkdir(parents=True, exist_ok=True)
    gif = args.output/'val_tracking.gif'
    imageio.mimsave(gif, rendered, duration=1/8, loop=0)
    for name, frame in zip(('first', 'middle', 'last'), (rendered[0], rendered[len(rendered)//2], rendered[-1])):
        cv2.imwrite(str(args.output/f'{name}.png'), frame)
    summary = summarise(records.values(), len(sequence))
    summary['association_rate'] = round(continued / observed, 4) if observed else 0.0
    summary.update({'drive': args.drive, 'predictions': str(args.predictions.relative_to(ROOT)),
                    'min_iou': args.min_iou, 'max_age': args.max_age,
                    'min_score': args.min_score, 'min_hits': args.min_hits})
    (args.output/'summary.json').write_text(json.dumps(summary, indent=2, ensure_ascii=False))
    print(json.dumps(summary, indent=2, ensure_ascii=False))
    print(f'wrote {gif} ({gif.stat().st_size/1e6:.1f} MB)')


if __name__ == '__main__':
    main()
