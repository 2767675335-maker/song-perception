#!/usr/bin/env python3
"""Test camera-guided pedestrian length selection at the current display thresholds."""
import argparse
from itertools import product
import json
from pathlib import Path

import numba
import numpy as np

from analyze_three_class_pedestrians import PREDICTIONS, camera_boxes, training_dimensions
from analyze_vehicle_results import functions, overlaps
from audit_perception_precision import YOLO_MIN, camera_overlap, summary
from evaluate_camera_lidar_balance import CAMERA, HOLDOUT, policy_mask
from evaluate_three_class_holdout import load_split, resize_pedestrians
from run_three_class_holdout import CLASSES


CATEGORY = 'Pedestrian'
# Minimum IoU with the same camera detection and the required IoU advantage.
RULES = [(support, margin) for support, margin in product((.30, .45, .60, .75), (.005, .015, .03, .06))]


def projection_evidence(original, adjusted, yolo):
    """Anchor the comparison to a single same-class camera box per prediction."""
    detections = [item['bbox'] for item in yolo if item['category'] == CLASSES.index(CATEGORY)
                  and item['score'] >= YOLO_MIN]
    if not detections:
        return np.zeros((len(original), 2))
    camera = np.asarray(detections)

    def iou(boxes):
        start = np.maximum(boxes[:, None, :2], camera[None, :, :2])
        stop = np.minimum(boxes[:, None, 2:], camera[None, :, 2:])
        area = np.maximum(stop-start, 0.).prod(axis=2)
        union = (np.maximum(boxes[:, 2:]-boxes[:, :2], 0.).prod(axis=1)[:, None]
                 + np.maximum(camera[:, 2:]-camera[:, :2], 0.).prod(axis=1)[None, :] - area)
        return np.divide(area, union, where=union > 0., out=np.zeros_like(area))

    before, after = iou(original), iou(adjusted)
    best = np.maximum(before, after).argmax(axis=1)
    return np.column_stack((before[np.arange(len(best)), best], after[np.arange(len(best)), best]))


def evaluate(split, predictions_path, baseline, rules):
    infos, predictions, ids, digest = load_split(split, predictions_path)
    if digest != baseline[f'{split}_predictions_sha256']:
        raise ValueError('Prediction digest differs from the published baseline')
    camera = json.loads((CAMERA/f'{split}.json').read_text())['frames']
    if list(camera) != ids:
        raise ValueError('Camera and LiDAR split order differs')
    dimensions = training_dimensions(ids)
    policies = baseline['policies']
    evaluator = functions()
    clean = evaluator['clean_data']
    stats = evaluator['compute_statistics_jit']
    stats.__globals__['image_box_overlap'] = numba.njit(stats.__globals__['image_box_overlap'])
    stats = numba.njit(stats)
    counts = {rule: np.zeros(3, dtype=np.int64) for rule in (None, *rules)}
    affected = dict.fromkeys(counts, 0)
    for info, prediction in zip(infos, predictions, strict=True):
        gt = camera_boxes(info['annos'])
        original = camera_boxes(prediction)
        adjusted = camera_boxes(resize_pedestrians(prediction, info, dimensions, (0., 0., 1.)))
        ped = original['name'] == CATEGORY
        yolo = camera[prediction['frame_id']]
        evidence = camera_overlap(original['bbox'], original['name'], yolo, score_weighted=True)
        scores = original['score'].astype(np.float64)
        keep = np.zeros(len(scores), dtype=bool)
        for name, policy in policies.items():
            mask = original['name'] == name
            keep[mask] = policy_mask(scores[mask], evidence[mask], policy)
        scores[ped] += policies[CATEGORY]['camera_weight']*evidence[ped]
        det_data = np.column_stack((adjusted['bbox'], adjusted['alpha'], np.where(keep, scores, -1.)))
        gt_data = np.column_stack((gt['bbox'], gt['alpha']))
        _, ignored_gt, ignored_dt, dc = clean(gt, adjusted, 1, 1)
        _, _, unadjusted_flags, _ = clean(gt, original, 1, 1)
        ignored_gt = np.asarray(ignored_gt, dtype=np.int64)
        ignored_dt = np.asarray(ignored_dt, dtype=np.int64)
        unadjusted_flags = np.asarray(unadjusted_flags, dtype=np.int64)
        dont_care = np.asarray(dc, dtype=np.float64).reshape(-1, 4)
        current_iou = overlaps(adjusted, gt)
        original_iou = current_iou.copy()
        original_iou[ped] = overlaps({'name': original['name'][ped], 'boxes': original['boxes'][ped]}, gt)
        support = projection_evidence(original['bbox'][ped], adjusted['bbox'][ped], yolo)
        for rule in counts:
            use_original = np.zeros(len(scores), dtype=bool)
            if rule is not None:
                minimum, margin = rule
                use_original[ped] = (support[:, 0] >= minimum) & (support[:, 0]-support[:, 1] >= margin)
            affected[rule] += int(np.count_nonzero(use_original & keep))
            iou = np.where(use_original[:, None], original_iou, current_iou)
            flags = np.where(use_original, unadjusted_flags, ignored_dt)
            counts[rule] += stats(iou, gt_data, det_data, ignored_gt, flags, dont_care, 2, .50, 0., True)[:3]
    metrics = {}
    for rule, count in counts.items():
        row = summary(count)
        row['f1'] = 2*row['tp']/max(1, 2*row['tp']+row['fp']+row['fn'])
        row['displayed_boxes_using_original_length'] = affected[rule]
        metrics[rule] = row
    return len(ids), metrics


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    if args.output.exists():
        parser.error('Use a new output file')
    baseline = json.loads((CAMERA/'balance_v2.json').read_text())
    val_frames, val = evaluate('val', PREDICTIONS, baseline, RULES)
    chosen = max(RULES, key=lambda rule: (val[rule]['f1'], -val[rule]['fp']))
    holdout_frames, holdout = evaluate('holdout', HOLDOUT, baseline, [chosen])
    reference = baseline['holdout'][CATEGORY]['balanced']
    if any(holdout[None][key] != reference[key] for key in ('tp', 'fp', 'fn')):
        raise ValueError('Could not reproduce the current display mode')
    result = {'val_frames': val_frames, 'holdout_frames': holdout_frames,
              'selected_on_validation': {'minimum_original_projection_iou': chosen[0], 'minimum_iou_gain': chosen[1]},
              'validation': {'current': val[None], 'selected': val[chosen]},
              'holdout': {'current': holdout[None], 'selected': holdout[chosen]},
              'validation_candidates': [{'rule': rule, **val[rule]} for rule in RULES],
              'notes': 'Same scores and display thresholds. Current geometry uses the train median length. '
                       'A trial retains original length when its projection is better against the same YOLO detection. '
                       'The holdout has been reused for earlier development comparisons.'}
    with args.output.open('x', encoding='utf-8') as stream:
        json.dump(result, stream, indent=2, allow_nan=False)
        stream.write('\n')
    print(json.dumps({key: result[key] for key in ('selected_on_validation', 'validation', 'holdout')}, indent=2))


if __name__ == '__main__':
    main()
