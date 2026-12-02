#!/usr/bin/env python3
"""Measure one-to-one camera recall for KITTI Moderate pedestrians on validation."""
import argparse
import json
import pickle
from pathlib import Path

import numpy as np
from scipy.optimize import linear_sum_assignment

from analyze_vehicle_results import functions
from audit_perception_precision import image_box_ious
from build_perception_demo import CLASSES, DATA, ROOT, digest

THRESHOLDS = (.05, .10, .25)
DISTANCES = ('0–<20 m', '20–<40 m', '≥40 m')
PEDESTRIAN = CLASSES.index('Pedestrian')


def measure(frames, infos):
    clean_data = functions()['clean_data']
    targets = np.zeros(len(DISTANCES), dtype=int)
    matches = np.zeros((len(THRESHOLDS), len(DISTANCES)), dtype=int)
    matched_targets = [[] for _ in THRESHOLDS]
    empty = {'name': np.array([]), 'bbox': np.empty((0, 4))}
    for frame, info in zip(frames, infos, strict=True):
        labels = info['annos']
        _, ignored, _, _ = clean_data(labels, empty, PEDESTRIAN, 1)
        target_indices = np.flatnonzero(np.asarray(ignored) == 0)
        if not len(target_indices):
            continue
        boxes = labels['bbox'][target_indices]
        distance = np.digitize(labels['location'][target_indices, 2], (20., 40.))
        targets += np.bincount(distance, minlength=len(DISTANCES))
        predictions = [box for box in frames[frame] if box['category'] == PEDESTRIAN]
        xyxy = np.asarray([box['bbox'] for box in predictions]).reshape(-1, 4)
        scores = np.asarray([box['score'] for box in predictions])
        iou = image_box_ious(xyxy, boxes)
        for index, threshold in enumerate(THRESHOLDS):
            eligible = iou[scores >= threshold]
            valid = eligible >= .50
            # Maximize the number of valid assignments before using IoU to resolve ties.
            weights = valid * (len(target_indices) + 1 + eligible)
            prediction_ids, label_ids = linear_sum_assignment(weights, maximize=True)
            matched = label_ids[valid[prediction_ids, label_ids]]
            matches[index] += np.bincount(distance[matched], minlength=len(DISTANCES))
            matched_targets[index].extend({'frame': frame, 'target_index': int(target_indices[label]),
                                           'distance_bin': DISTANCES[distance[label]]} for label in matched)
    return [
        {'confidence_threshold': threshold,
         'total': recall(int(matched.sum()), int(targets.sum())),
         'by_distance': {name: recall(hit, total) for name, hit, total in zip(DISTANCES, matched, targets, strict=True)},
         'matched_targets': rows}
        for threshold, matched, rows in zip(THRESHOLDS, matches, matched_targets, strict=True)
    ]


def recall(matched, total):
    return {'matched': int(matched), 'eligible': int(total),
            'recall': float(matched / total) if total else None}


def compare(reference, report):
    required = ('split', 'frames', 'difficulty', 'iou_2d', 'matching', 'nms_iou', 'annotations_sha256')
    if any(reference.get(key) != report[key] for key in required):
        raise ValueError('Compare metrics from the same validation annotations and matching setup')
    differences = []
    for before, after in zip(reference['thresholds'], report['thresholds'], strict=True):
        if before['confidence_threshold'] != after['confidence_threshold']:
            raise ValueError('The camera confidence thresholds differ')
        key = lambda row: (row['frame'], row['target_index'], row['distance_bin'])
        old = {key(row) for row in before['matched_targets']}
        new = {key(row) for row in after['matched_targets']}
        recovered, lost = new - old, old - new
        differences.append({'confidence_threshold': after['confidence_threshold'], 'by_distance': {
            name: {'recovered': sum(row[2] == name for row in recovered), 'lost': sum(row[2] == name for row in lost),
                   'net_matches': after['by_distance'][name]['matched'] - before['by_distance'][name]['matched']}
            for name in DISTANCES
        }})
    return {'reference_weights_sha256': reference['weights_sha256'], 'reference_imgsz': reference['imgsz'],
            'thresholds': differences}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--predictions', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--compare-to', type=Path, help='An earlier camera recall report for the same validation set')
    args = parser.parse_args()
    if ROOT not in args.output.resolve().parents or args.output.exists():
        parser.error('Use a new output path under Song')
    packet = json.loads(args.predictions.read_text())
    ids = (DATA/'ImageSets/val.txt').read_text().split()
    annotations = DATA/'kitti_infos_val.pkl'
    with annotations.open('rb') as stream:
        infos = pickle.load(stream)
    if (packet['split'] != 'val' or list(packet['frames']) != ids
            or ids != [info['point_cloud']['lidar_idx'] for info in infos] or len(set(ids)) != 1218):
        raise ValueError('The camera cache must cover the complete ordered validation split')
    if not 0 < packet.get('confidence_floor', 1.) <= min(THRESHOLDS):
        raise ValueError('Re-export camera predictions with confidence floor at or below 0.05')
    report = {'split': 'val', 'frames': len(ids), 'difficulty': 'KITTI Moderate', 'iou_2d': .50,
              'matching': 'One-to-one maximum cardinality over eligible annotations, ties by total IoU.',
              'imgsz': packet['imgsz'], 'nms_iou': packet['nms_iou'],
              'cached_confidence_floor': packet['confidence_floor'],
              'annotations_sha256': digest(annotations),
              'weights_sha256': packet['weights_sha256'], 'predictions_sha256': digest(args.predictions),
              'thresholds': measure(packet['frames'], infos)}
    if args.compare_to:
        report['comparison'] = compare(json.loads(args.compare_to.read_text()), report)
    with args.output.open('x') as stream:
        json.dump(report, stream, ensure_ascii=False, indent=2, allow_nan=False)
        stream.write('\n')
    print(json.dumps([{key: value for key, value in row.items() if key != 'matched_targets'}
                      for row in report['thresholds']], ensure_ascii=False), flush=True)


if __name__ == '__main__':
    main()
