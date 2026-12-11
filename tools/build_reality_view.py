#!/usr/bin/env python3
"""Export a standalone chase-view replay from saved KITTI predictions."""
import argparse
import base64
import csv
import json
import os
from pathlib import Path
import pickle
import sys

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
DATA = ROOT / 'data/processed/kitti_three_class_seed666'
PREDICTIONS = ROOT / 'outputs/three_class/upgrade_v2/reeval_ped_gap/onehot_ep40_amp.dets.pkl'
MAPPING = ROOT / 'outputs/sequence_audit/current_split/frame_mapping.csv'
DRIVE = '2011_09_26_drive_0009_sync'
GROUND_Z = -1.73
CLASSES = ('Car', 'Pedestrian', 'Cyclist')


def load_lane_detector():
    os.environ.setdefault('YOLO_CONFIG_DIR', str(ROOT / 'outputs/video_perception/.ultralytics'))
    import torch
    from ultralytics import YOLO
    from audit_lane_ceiling import additional_camera_views
    from evaluate_clrernet_vehicle_mask import VEHICLES, mask_vehicles
    from evaluate_lane_ground_motion import lightness, trim
    from prepare_pointpainting_labels import DEFAULT_SEG_WEIGHTS
    from run_clrernet_cpu import load_model

    cv2.setNumThreads(2)
    torch.set_num_threads(4)
    lane_model, _ = load_model()
    vehicle_model = YOLO(str(DEFAULT_SEG_WEIGHTS))
    classes = [index for index, name in vehicle_model.names.items() if name in VEHICLES]

    def detect(image):
        mask, _ = mask_vehicles(vehicle_model, image, classes)
        lanes = additional_camera_views(lane_model, image)['road_focus']
        return trim(lanes, lightness(image), mask, 8, .60, 8)

    return detect


def project_lanes(lines, calibration, scale):
    """Intersect image rays with the approximate LiDAR ground plane."""
    projection = (calibration['P2'] @ calibration['R0_rect'] @ calibration['Tr_velo_to_cam'])[:3]
    ground = projection[:, [0, 1, 3]].copy()
    ground[:, 2] += GROUND_Z * projection[:, 2]
    inverse = np.linalg.inv(ground)
    result = []
    for line in lines:
        pixels = np.asarray(line['points'], dtype=float) * scale
        homogeneous = (inverse @ np.column_stack((pixels, np.ones(len(pixels)))).T).T
        segment = []
        for forward, left, normalizer in homogeneous:
            if normalizer > 1e-6:
                lateral, distance = -left / normalizer, forward / normalizer
                if 2 <= distance <= 65 and abs(lateral) <= 15:
                    segment.append([round(lateral, 3), round(distance, 3)])
                    continue
            if len(segment) >= 2:
                result.append(segment)
            segment = []
        if len(segment) >= 2:
            result.append(segment)
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path, default=ROOT / 'outputs/video_perception/reality_view/index.html')
    args = parser.parse_args()

    with MAPPING.open() as stream:
        mapping = [(int(row['raw_frame']), row['object_id']) for row in csv.DictReader(stream)
                   if row['drive'] == DRIVE]
    predictions = pickle.loads(PREDICTIONS.read_bytes())
    infos = pickle.loads((DATA / 'kitti_infos_val.pkl').read_bytes())
    ids = (DATA / 'ImageSets/val.txt').read_text().split()
    if ids != [row['frame_id'] for row in predictions] or ids != [row['point_cloud']['lidar_idx'] for row in infos]:
        raise ValueError('Saved predictions and validation frames differ')
    by_id = dict(zip(ids, zip(predictions, infos, strict=True), strict=True))
    runs = []
    for raw, frame in sorted(mapping):
        if frame not in by_id:
            continue
        if not runs or raw != runs[-1][-1][0] + 1:
            runs.append([])
        runs[-1].append((raw, frame))
    sequence = max(runs, key=len)
    detect_lanes = load_lane_detector()

    frames = []
    for raw, frame in sequence:
        row, info = by_id[frame]
        image = cv2.imread(str(DATA / 'training/image_2' / f'{frame}.png'))
        if image is None or image.shape[:2] != tuple(info['image']['image_shape']):
            raise ValueError(f'Missing or misaligned camera image for {frame}')
        height, width = image.shape[:2]
        normalized = cv2.resize(image, (960, 540))
        lanes = project_lanes(detect_lanes(normalized), info['calib'],
                              np.array([width / 960, height / 540]))
        objects = []
        for label, score, box in zip(row['name'], row['score'], row['boxes_lidar'], strict=True):
            forward, left, _, length, breadth, tall, yaw = box.tolist()
            if label in CLASSES and score >= .5 and 0 < forward <= 75 and abs(left) <= 24:
                objects.append([CLASSES.index(label), *[round(value, 4) for value in
                                (-left, forward, breadth, length, tall, -yaw)]])
        preview = cv2.resize(image, (480, round(height * 480 / width)), interpolation=cv2.INTER_AREA)
        ok, jpeg = cv2.imencode('.jpg', preview, [cv2.IMWRITE_JPEG_QUALITY, 72])
        if not ok:
            raise ValueError(f'Cannot encode camera image for {frame}')
        frames.append({'id': frame, 'raw': raw, 'objects': objects, 'lanes': lanes,
                       'image': base64.b64encode(jpeg).decode('ascii')})

    template = Path(__file__).with_name('reality_view.html').read_text(encoding='utf-8')
    packet = json.dumps({'drive': DRIVE, 'fps': 10, 'frames': frames}, separators=(',', ':'), allow_nan=False)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(template.replace('__REPLAY_DATA__', packet), encoding='utf-8')
    print(f'{args.output} | {len(frames)} frames | {sum(bool(f["lanes"]) for f in frames)} frames with lane detections')


if __name__ == '__main__':
    main()
