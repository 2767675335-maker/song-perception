#!/usr/bin/env python3
"""Fit display filters on KITTI val and measure their trade-offs on holdout."""
import argparse
import json
from pathlib import Path

import numpy as np

from analyze_three_class_pedestrians import PREDICTIONS, camera_boxes
from analyze_vehicle_errors import traced_matcher
from analyze_vehicle_results import functions, overlaps
from evaluate_three_class_holdout import load_split
from run_three_class_holdout import CLASSES, ROOT


BASE = (.30, .30, 0.)
YOLO_MIN = .25
REFERENCE_RECALL_SHARE = .80
CASE_FRAME = '000085'


def image_box_ious(boxes, reference):
    start = np.maximum(boxes[:, None, :2], reference[None, :, :2])
    stop = np.minimum(boxes[:, None, 2:], reference[None, :, 2:])
    intersection = np.maximum(stop-start, 0.).prod(axis=2)
    union = (np.maximum(boxes[:, 2:]-boxes[:, :2], 0.).prod(axis=1)[:, None]
             + np.maximum(reference[:, 2:]-reference[:, :2], 0.).prod(axis=1)[None, :] - intersection)
    return np.divide(intersection, union, out=np.zeros_like(intersection), where=union > 0)


def camera_overlap(boxes, categories, yolo, score_weighted=False):
    selected = [(CLASSES[item['category']], item['bbox'], item['score']) for item in yolo if item['score'] >= YOLO_MIN]
    if not selected or not len(boxes):
        return np.zeros(len(boxes))
    names, camera_boxes, scores = zip(*selected)
    iou = image_box_ious(boxes, np.asarray(camera_boxes))
    if score_weighted:
        iou *= np.asarray(scores)[None, :]
    return np.max(iou*(categories[:, None] == np.asarray(names)[None, :]), axis=1)


def grid():
    thresholds = [.30, .35, .40, .45, .50, .55, .60, .65, .70, .75, .80, .85, .90]
    threshold_only = [(t, t, 0.) for t in thresholds]
    with_camera = [(lo, hi, iou) for lo in (.30, .40, .50, .60, .70)
                   for hi in (.50, .60, .70, .80, .85, .90) if hi > lo for iou in (.15, .30)]
    return threshold_only+with_camera


def summary(count):
    tp, fp, fn = map(int, count)
    precision = tp/(tp+fp) if tp+fp else 0.
    recall = tp/(tp+fn) if tp+fn else 0.
    f05 = 1.25*precision*recall/(.25*precision+recall) if precision+recall else 0.
    return {'tp': tp, 'fp': fp, 'fn': fn, 'precision': precision, 'recall': recall, 'f0_5': f05}


def keep_detections(scores, support, policy):
    low, high, support_iou = policy
    return (scores >= high) | ((scores >= low) & (support >= support_iou))


def evaluate(split, source, camera_file, policies, joint=False):
    infos, predictions, ids, digest = load_split(split, source)
    camera = json.loads(camera_file.read_text())['frames']
    if list(camera) != ids:
        raise ValueError('Camera predictions do not match the ordered LiDAR frames')
    ctx = functions()
    clean, stats = ctx['clean_data'], ctx['compute_statistics_jit']
    matcher = traced_matcher()
    totals = {category: {policy: np.zeros(3, dtype=np.int64) for policy in candidates}
              for category, candidates in policies.items()}
    cases = {}
    for info, prediction in zip(infos, predictions, strict=True):
        gt, dt = camera_boxes(info['annos']), camera_boxes(prediction)
        frame = prediction['frame_id']
        support = camera_overlap(dt['bbox'], dt['name'], camera[frame])
        overlaps3d = overlaps(dt, gt)
        gt_data = np.column_stack((gt['bbox'], gt['alpha']))
        original = dt['score']
        baseline = original >= BASE[0]
        class_masks = {category: (dt['name'] == category) for category in CLASSES}
        joint_masks = {}
        if joint:
            for label in next(iter(policies.values())):
                mask = baseline.copy()
                for category, by_label in policies.items():
                    chosen = class_masks[category]
                    mask[chosen] = keep_detections(original[chosen], support[chosen], by_label[label])
                joint_masks[label] = mask
        for index, category in enumerate(CLASSES):
            _, ig, idt, dc = clean(gt, dt, index, 1)
            iou = .70 if category == 'Car' else .50
            base_args = (np.asarray(ig), np.asarray(idt), np.asarray(dc).reshape(-1, 4), 2, iou, .10, True)
            for policy in policies[category]:
                if joint:
                    survives = joint_masks[policy]
                else:
                    chosen = class_masks[category]
                    survives = np.where(chosen, keep_detections(original, support, policy), baseline)
                dt_data = np.column_stack((dt['bbox'], dt['alpha'], np.where(survives, original, -1.)))
                totals[category][policy] += stats(overlaps3d, gt_data, dt_data, *base_args)[:3]
                if frame == CASE_FRAME:
                    matcher['trace'].clear()
                    matcher['compute_statistics_jit'](overlaps3d, gt_data, dt_data, *base_args)
                    cases.setdefault(category, {})[policy] = [
                        {'status': status, 'prediction_index': j, 'score': float(original[j]), 'camera_iou': float(support[j])}
                        for status, _, j in matcher['trace'] if j >= 0]
    return {category: {policy: summary(count) for policy, count in metrics.items()}
            for category, metrics in totals.items()}, cases, len(ids), digest


def select(metrics, use_camera):
    allowed = [policy for policy, result in metrics.items()
               if bool(policy[2]) == use_camera and result['recall'] >= REFERENCE_RECALL_SHARE*metrics[BASE]['recall']]
    if not allowed:
        raise ValueError('No candidate meets the validation recall constraint')
    return max(allowed, key=lambda policy: (metrics[policy]['f0_5'], metrics[policy]['recall']))


def structured(policy):
    low, high, iou = policy
    return {'confirmed_threshold': low, 'standalone_threshold': high, 'camera_iou': iou}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--camera', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    if args.output.exists():
        parser.error('Specify a new result file')
    candidates = grid()
    grid_scores, _, _, _ = evaluate('val', PREDICTIONS, args.camera/'val.json', dict.fromkeys(CLASSES, candidates))
    choices = {category: {'original': BASE, 'threshold_only': select(grid_scores[category], False),
                          'camera_supported': select(grid_scores[category], True)} for category in CLASSES}
    for modes in choices.values():
        low, _, iou = modes['camera_supported']
        modes['camera_required'] = (low, 2., iou)
    print('[validation] selected', choices, flush=True)
    validation, _, count, val_digest = evaluate('val', PREDICTIONS, args.camera/'val.json', choices, joint=True)
    heldout_preds = ROOT/'outputs/three_class/holdout_epoch80/result.pkl'
    holdout, cases, heldout_count, holdout_digest = evaluate('holdout', heldout_preds, args.camera/'holdout.json', choices, joint=True)
    report = {'val_frames': count, 'holdout_frames': heldout_count, 'yolo_minimum_score': YOLO_MIN,
              'selection': 'Maximize validation F0.5 within each policy family, keeping at least 80% of the recall at 0.30.',
              'val_predictions_sha256': val_digest, 'holdout_predictions_sha256': holdout_digest,
              'policies': {category: {label: structured(policy) for label, policy in rows.items()}
                           for category, rows in choices.items()},
              'validation': validation, 'holdout': holdout, 'case_000085': cases}
    with args.output.open('x') as out:
        json.dump(report, out, indent=2, allow_nan=False)
        out.write('\n')
    print(args.output)


if __name__ == '__main__':
    main()
