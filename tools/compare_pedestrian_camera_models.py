#!/usr/bin/env python3
"""Compare camera models on the fixed KITTI Val split at equal pedestrian FP budgets."""
import argparse
from collections import defaultdict
import json
from pathlib import Path
import pickle

import numpy as np

from analyze_vehicle_errors import traced_matcher
from evaluate_camera_resolution import camera_matches
from evaluate_pedestrian_camera_recall import DATA, DISTANCES, PEDESTRIAN, ROOT, digest
from analyze_three_class_pedestrians import ap_r40
from src.evaluation.kitti_2d import official_functions


def prepare(packet, infos, evaluator):
    for frame_id, info in infos.items():
        labels = info['annos']
        pedestrians = [box for box in packet['frames'][frame_id] if box['category'] == PEDESTRIAN]
        match, eligible = list(camera_matches(pedestrians, labels, evaluator))[PEDESTRIAN]
        distance_bin = np.digitize(labels['location'][:, 2], (20., 40.))
        yield match, eligible, distance_bin


def count_at(tracer, match, distance_bin, threshold):
    tracer['trace'].clear()
    tp, fp = tracer['compute_statistics_jit'](*match, threshold, True)[:2]
    matched = [target for kind, target, _ in tracer['trace'] if kind == 'TP']
    by_distance = np.bincount(distance_bin[matched], minlength=len(DISTANCES))
    if by_distance.sum() != tp:
        raise ValueError('KITTI trace differs from the true-positive count')
    return np.r_[fp, by_distance]


def camera_tracer(evaluator):
    tracer = traced_matcher()
    tracer['image_box_overlap'] = evaluator['image_box_overlap']
    return tracer


def describe(counts, targets, threshold):
    fp = int(counts[0])
    tp = int(counts[1:].sum())
    total = int(targets.sum())
    return {'confidence': threshold, 'tp': tp, 'fp': fp, 'fn': total-tp,
            'precision': tp/(tp+fp) if tp+fp else None, 'recall': tp/total,
            'by_distance': {name: {'tp': int(hit), 'fn': int(eligible-hit), 'eligible': int(eligible),
                                  'recall': float(hit/eligible) if eligible else None}
                            for name, hit, eligible in zip(DISTANCES, counts[1:], targets, strict=True)}}


def evaluate(packet, infos, budgets, evaluator):
    tracer = camera_tracer(evaluator)
    prepared = list(prepare(packet, infos, evaluator))
    targets = np.zeros(len(DISTANCES), dtype=np.int64)
    changes = defaultdict(lambda: np.zeros(len(DISTANCES)+1, dtype=np.int64))
    for match, _, bins in prepared:
        targets += np.bincount(bins[match[3] == 0], minlength=len(DISTANCES))
        previous = np.zeros(len(DISTANCES)+1, dtype=np.int64)
        # A frame's counts change only when its next distinct score enters.
        for score in np.unique(match[2][match[4] != -1, -1])[::-1]:
            current = count_at(tracer, match, bins, float(score))
            changes[float(score)] += current-previous
            previous = current

    counts = np.zeros(len(DISTANCES)+1, dtype=np.int64)
    best = {budget: (None, counts.copy()) for budget in budgets}
    def priority(row):
        return row[2], row[1:].sum(), -row[0]

    for score, change in sorted(changes.items(), reverse=True):
        counts += change
        for budget, (_, incumbent) in best.items():
            # Prefer 20–40 m recall, then overall recall, then fewer false alarms.
            if counts[0] <= budget and priority(counts) > priority(incumbent):
                best[budget] = (score, counts.copy())

    for threshold, saved in best.values():
        verified = sum((count_at(tracer, match, bins, threshold if threshold is not None else float('inf'))
                        for match, _, bins in prepared), start=np.zeros_like(counts))
        if not np.array_equal(verified, saved):
            raise ValueError('Threshold replay differs from the score sweep')
    return {'ap_r40_percent': ap_r40([match for match, _, _ in prepared], int(targets.sum()), evaluator),
            'operating_points': {str(budget): describe(values, targets, threshold)
                                 for budget, (threshold, values) in best.items()}}


def load(path, ids):
    packet = json.loads(path.read_text())
    if packet['split'] != 'val' or list(packet['frames']) != ids:
        raise ValueError(f'{path} must contain the complete ordered validation split')
    return packet


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--yolo11m', type=Path, required=True)
    parser.add_argument('--rf-detr', type=Path, required=True)
    parser.add_argument('--reference', type=Path, required=True, help='Existing YOLOv8n Val predictions')
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    if ROOT/'outputs' not in args.output.resolve().parents or args.output.exists():
        parser.error('Use a new output path in Song outputs')
    split = DATA/'ImageSets/val.txt'
    annotations = DATA/'kitti_infos_val.pkl'
    ids = split.read_text().split()
    with annotations.open('rb') as stream:
        infos = {info['point_cloud']['lidar_idx']: info for info in pickle.load(stream)}
    if len(ids) != 1218 or ids != list(infos):
        raise ValueError('Unexpected validation split or annotation order')

    evaluator = official_functions()
    reference = load(args.reference, ids)
    if reference['confidence_floor'] > .25:
        raise ValueError('The reference must cover confidence 0.25')
    tracer = camera_tracer(evaluator)
    budget = sum(count_at(tracer, match, bins, .25)[0]
                 for match, _, bins in prepare(reference, infos, evaluator))
    budgets = [int(budget//2), int(budget), int(3*budget//2)]
    paths = {'YOLO11m@1024': args.yolo11m, 'RF-DETR Nano COCO': args.rf_detr}
    packets = {name: load(path, ids) for name, path in paths.items()}
    if any(packet['confidence_floor'] != .01 for packet in packets.values()):
        raise ValueError('Use a common export confidence floor of 0.01')
    models = {}
    for name, packet in packets.items():
        models[name] = {**evaluate(packet, infos, budgets, evaluator),
                        'weights_sha256': packet['weights_sha256'],
                        'predictions_sha256': digest(paths[name]), 'imgsz': packet['imgsz']}
        print(name, models[name], flush=True)
    def selection_key(name):
        model = models[name]
        point = model['operating_points'][str(budget)]
        return point['by_distance'][DISTANCES[1]]['tp'], point['tp'], -point['fp'], model['ap_r40_percent']

    selected = max(models, key=selection_key)
    report = {'split': 'val', 'frames': len(ids), 'split_sha256': digest(split),
              'annotations_sha256': digest(annotations), 'difficulty': 'Moderate', 'iou_2d': .50,
              'matching': 'Official KITTI 2D matcher, including ignored objects and DontCare',
              'false_negatives': 'All eligible ground-truth pedestrians without a counted TP',
              'confidence_floor': .01, 'budget_reference': 'YOLOv8n at confidence 0.25',
              'budget_reference_sha256': digest(args.reference), 'primary_fp_budget': int(budget),
              'selected_for_pedestrian_fusion': selected, 'models': models}
    with args.output.open('x') as stream:
        json.dump(report, stream, ensure_ascii=False, indent=2, allow_nan=False)
        stream.write('\n')


if __name__ == '__main__':
    main()
