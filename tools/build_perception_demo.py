#!/usr/bin/env python3
"""Build a browser demo from paired KITTI predictions and the lane report."""
import argparse
import hashlib
import json
from pathlib import Path
import pickle
import shutil
from tempfile import TemporaryDirectory

import cv2
import numpy as np

from visualize_predictions import EDGES, ROOT, bev_coordinate, corners, module


DATA = ROOT/'data/processed/kitti_three_class_seed666'
PREDICTED = ROOT/'outputs/three_class/holdout_epoch80/result.pkl'
WEIGHTS = ROOT/'outputs/three_class/yolo/yolov8n_3class_drive_seed666/weights/best.pt'
AUDIT = ROOT/'outputs/three_class/camera_corroboration/audit_final.json'
BALANCE = AUDIT.with_name('balance_v2.json')
CYCLIST_RECALL = AUDIT.with_name('cyclist_recall.json')
REPORTS = ROOT/'outputs/road_training'
TEMPLATE = Path(__file__).with_name('perception_demo.html')
CLASSES = ('Car', 'Pedestrian', 'Cyclist')


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def select_frames(infos):
    focused = [i for i, info in enumerate(infos) if set(CLASSES) <= set(info['annos']['name'])]
    if len(focused) < 4 or len(infos) < 8:
        raise ValueError('Demo requires at least four frames with all three annotated classes')
    scene = [focused[i] for i in np.linspace(0, len(focused)-1, 4, dtype=int)]
    pool = [i for i in range(len(infos)) if i not in scene]
    return scene + [pool[i] for i in np.linspace(0, len(pool)-1, 4, dtype=int)]


def projection(box, calib, width, height):
    points = corners(box)
    segments = []
    for i, j in EDGES:
        a, b = points[i].copy(), points[j].copy()
        if a[2] <= .1 and b[2] <= .1:
            continue
        if a[2] <= .1:
            a += (.1-a[2])/(b[2]-a[2])*(b-a)
        if b[2] <= .1:
            b += (.1-b[2])/(a[2]-b[2])*(a-b)
        uv, _ = calib.rect_to_img(np.stack((a, b)))
        if not np.isfinite(uv).all():
            continue
        endpoints = np.rint(np.clip(uv, -1e6, 1e6)).astype(int)
        visible, first, second = cv2.clipLine((0, 0, width, height), tuple(endpoints[0]), tuple(endpoints[1]))
        if visible:
            segments.append((first, second))
    return segments


def background_bev(path):
    points = np.fromfile(path, dtype=np.float32).reshape(-1, 4)
    mask = ((points[:, 0] >= 0) & (points[:, 0] <= 69.12)
            & (np.abs(points[:, 1]) <= 39.68) & (points[:, 2] >= -3) & (points[:, 2] <= 1))
    canvas = np.full((380, 440, 3), (20, 17, 14), np.uint8)
    px = bev_coordinate(points[mask], 440, 380).astype(int)
    canvas[px[:, 1], px[:, 0]] = (115, 105, 89)
    for distance in (10, 20, 30, 40, 50, 60):
        row = int((69.12-distance)/69.12*379)
        cv2.line(canvas, (0, row), (439, row), (51, 46, 40), 1)
        cv2.putText(canvas, f'{distance} m', (8, row-5), cv2.FONT_HERSHEY_SIMPLEX, .35, (192, 180, 156), 1, cv2.LINE_AA)
    return canvas


def read_detections(prediction, calib, width, height):
    rows = []
    for index, category in enumerate(prediction['name']):
        length, h, w = prediction['dimensions'][index]
        box = {'l': length, 'h': h, 'w': w, 'center': prediction['location'][index], 'ry': prediction['rotation_y'][index]}
        bev = bev_coordinate(calib.rect_to_lidar(corners(box)[:4].astype(np.float32)), 440, 380)
        rows.append({'category': CLASSES.index(category), 'score': float(prediction['score'][index]),
                     'edges': projection(box, calib, width, height), 'bev': np.round(bev, 2).tolist()})
    return rows


def save_image(path, image):
    if image is None or not cv2.imwrite(str(path), image):
        raise OSError(f'Image cannot be written {path}')


def add_camera_filters(rows, prediction, yolo, policies):
    from audit_perception_precision import camera_overlap, keep_detections

    support = camera_overlap(prediction['bbox'], prediction['name'], yolo)
    for category in CLASSES:
        selected = np.flatnonzero(prediction['name'] == category)
        match_iou = policies[category]['camera_required']['camera_iou']
        for index in selected:
            rows[index]['camera_match'] = bool(support[index] >= match_iou)
        for mode in ('camera_supported', 'camera_required'):
            policy = policies[category][mode]
            keep = keep_detections(prediction['score'][selected], support[selected],
                                   (policy['confirmed_threshold'], policy['standalone_threshold'], policy['camera_iou']))
            for index, visible in zip(selected, keep, strict=True):
                rows[index][mode] = bool(visible)


def balanced_detections(prediction, info, yolo, calib, width, height, dimensions, policies):
    from audit_perception_precision import camera_overlap
    from evaluate_camera_lidar_balance import policy_mask
    from evaluate_three_class_holdout import resize_pedestrians

    blend = policies['Pedestrian']['length_blend']
    adjusted = resize_pedestrians(prediction, info, dimensions, (0., 0., blend)) if blend else prediction
    original = read_detections(adjusted, calib, width, height)
    evidence = camera_overlap(prediction['bbox'], prediction['name'], yolo, score_weighted=True)
    rows = []
    for index, row in enumerate(original):
        policy = policies[CLASSES[row['category']]]
        if policy_mask(prediction['score'][index], evidence[index], policy):
            rows.append({**row, 'camera_match': bool(evidence[index] > 0.)})
    return rows


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path, default=REPORTS/'perception_demo')
    args = parser.parse_args()
    output = args.output.resolve()
    if output.parent != REPORTS or output.exists():
        parser.error('Use a new child directory of the local report root')
    raw = PREDICTED.read_bytes()
    predictions = pickle.loads(raw)
    manifest = json.loads(PREDICTED.with_name('inference.json').read_text())
    incoming = json.loads(PREDICTED.with_name('comparison.json').read_text())
    with (DATA/'kitti_infos_holdout.pkl').open('rb') as file:
        infos = pickle.load(file)
    ids = (DATA/'ImageSets/holdout.txt').read_text().split()
    sha = hashlib.sha256(raw).hexdigest()
    if (sha != incoming['predictions_sha256'] or ids != manifest['frame_ids'] or len(set(ids)) != len(ids)
            or ids != [row['frame_id'] for row in predictions]
            or ids != [row['point_cloud']['lidar_idx'] for row in infos]):
        raise ValueError('Stored PointPillars predictions do not match holdout records')
    if not (REPORTS/'lane_detection_current/index.html').is_file():
        raise ValueError('Missing lane report')
    audit = json.loads(AUDIT.read_text()) if AUDIT.is_file() else None
    balance = json.loads(BALANCE.read_text()) if audit and BALANCE.is_file() else None
    cyclist = json.loads(CYCLIST_RECALL.read_text()) if balance and CYCLIST_RECALL.is_file() else None
    if cyclist and not cyclist['accepted_for_demo']:
        cyclist = None
    if audit and audit['holdout_predictions_sha256'] != sha:
        raise ValueError('Camera filter audit uses different PointPillars predictions')
    if balance and balance['holdout_predictions_sha256'] != sha:
        raise ValueError('Combined score audit uses different PointPillars predictions')
    if cyclist and cyclist['holdout_predictions_sha256'] != sha:
        raise ValueError('Cyclist recall audit uses different PointPillars predictions')
    cached = json.loads(AUDIT.with_name('holdout.json').read_text()) if audit else None
    if cached and (cached['weights_sha256'] != digest(WEIGHTS) or list(cached['frames']) != ids):
        raise ValueError('Camera filter audit uses different camera weights or frame IDs')
    if not cached:
        from ultralytics import YOLO

        detector = YOLO(str(WEIGHTS))
        if detector.names != dict(enumerate(CLASSES)):
            raise ValueError('Unexpected YOLO class mapping')
    if balance:
        from analyze_three_class_pedestrians import training_dimensions
        dimensions = training_dimensions(ids)
    records = []
    example_ids = {example['frame'] for example in cyclist['recovered_examples']} if cyclist else set()
    indexes = list(dict.fromkeys(select_frames(infos)+[i for i, frame in enumerate(ids) if frame in example_ids]))
    with TemporaryDirectory(dir=REPORTS, prefix='.perception-') as temporary:
        stage = Path(temporary)/'report'
        stage.mkdir()
        for index in indexes:
            frame = ids[index]
            rgb = DATA/'training/image_2'/f'{frame}.png'
            lidar = DATA/'training/velodyne'/f'{frame}.bin'
            calib = module.Calibration(str(DATA/'training/calib'/f'{frame}.txt'))
            image = cv2.imread(str(rgb))
            if image is None:
                raise OSError(f'Invalid KITTI image {frame}')
            h, w = image.shape[:2]
            if (h, w) != tuple(infos[index]['image']['image_shape']):
                raise ValueError(f'Image dimensions differ from calibrated KITTI frame {frame}')
            if cached:
                yolo = cached['frames'][frame]
            else:
                boxes = detector.predict(source=image, imgsz=768, conf=.10, iou=.7, device='cpu', verbose=False)[0].boxes
                yolo = [{'category': int(label), 'score': float(score), 'bbox': coords}
                        for label, score, coords in zip(boxes.cls.tolist(), boxes.conf.tolist(), boxes.xyxy.tolist(), strict=True)]
            shutil.copyfile(rgb, stage/f'{frame}.png')
            save_image(stage/f'{frame}-bev.png', background_bev(lidar))
            pointpillars = read_detections(predictions[index], calib, w, h)
            if audit:
                add_camera_filters(pointpillars, predictions[index], yolo, audit['policies'])
            records.append({'id': frame, 'width': w, 'height': h, 'image_sha256': digest(rgb),
                            'yolo': yolo, 'pointpillars': pointpillars, 'cyclist_review_example': frame in example_ids})
            if balance:
                records[-1]['balanced'] = balanced_detections(
                    predictions[index], infos[index], yolo, calib, w, h, dimensions, balance['policies'])
            if cyclist:
                records[-1]['cyclist_recall'] = balanced_detections(
                    predictions[index], infos[index], yolo, calib, w, h, dimensions, cyclist['policies'])
            print(f'[demo] KITTI {frame} · {len(yolo)} YOLO · {len(predictions[index]["name"])} PointPillars', flush=True)
        if any({item['category'] for row in records for item in row[name]} != set(range(len(CLASSES)))
               for name in ('yolo', 'pointpillars')):
            raise ValueError('The displayed predictions must cover all three classes in both models')
        packet = {'split': 'KITTI holdout', 'classes': CLASSES, 'models': {
            'yolo': {'weights': str(WEIGHTS.relative_to(ROOT)), 'sha256': digest(WEIGHTS), 'device': 'cpu', 'imgsz': 768},
            'pointpillars': {'predictions_sha256': sha, 'device': manifest['device'], 'epoch': 80},
            }, 'minimum_score': .10, 'camera_filter_available': audit is not None,
            'balanced_available': balance is not None, 'cyclist_recall_available': cyclist is not None,
            'frames': records}
        data = json.dumps(packet, allow_nan=False, separators=(',', ':'))
        (stage/'data.json').write_text(data+'\n', encoding='utf-8')
        page = TEMPLATE.read_text(encoding='utf-8').replace('<!-- DEMO_DATA -->', data)
        if (REPORTS/'perception_miss_review/index.html').is_file():
            page = page.replace('<!-- MISS_REVIEW_LINK -->',
                                '<a href="../perception_miss_review/index.html">查看漏检复核 ↗</a>')
        (stage/'index.html').write_text(page, encoding='utf-8')
        stage.rename(output)
    print(output)


if __name__ == '__main__':
    main()
