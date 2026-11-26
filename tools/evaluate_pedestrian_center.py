#!/usr/bin/env python3
"""Evaluate camera-guided pedestrian centre shifts with LiDAR depth held fixed."""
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
from evaluate_three_class_holdout import DATA, load_split, resize_pedestrians
from run_three_class_holdout import CLASSES


PED = CLASSES.index('Pedestrian')
RULES = tuple(product((.35, .55, .70), ('horizontal', 'vertical', 'both'), (.25, .5, 1.)))
MAX_SHIFT_M = .20


def camera_shift(projected, depths, yolo, calib, image_shape):
    """Use a reciprocal best same-class camera box and an unclipped image edge."""
    image_height, image_width = image_shape
    boxes = np.asarray([box['bbox'] for box in yolo
                        if box['category'] == PED and box['score'] >= YOLO_MIN]).reshape(-1, 4)
    shift = np.zeros((len(projected), 2))
    support = np.zeros(len(projected))
    if not len(boxes) or not len(projected):
        return shift, support
    start = np.maximum(projected[:, None, :2], boxes[None, :, :2])
    stop = np.minimum(projected[:, None, 2:], boxes[None, :, 2:])
    intersection = np.maximum(stop-start, 0.).prod(axis=2)
    union = (np.maximum(projected[:, 2:]-projected[:, :2], 0.).prod(axis=1)[:, None]
             + np.maximum(boxes[:, 2:]-boxes[:, :2], 0.).prod(axis=1)[None, :] - intersection)
    iou = np.divide(intersection, union, out=np.zeros_like(intersection), where=union > 0.)
    chosen = iou.argmax(axis=1)
    index = np.arange(len(chosen))
    reciprocal = iou.argmax(axis=0)[chosen] == index
    support = np.where(reciprocal & (depths > 0), iou[index, chosen], 0.)
    target = boxes[chosen]
    # Projection change at fixed depth: dx = du * z / fx and dy = dv * z / fy.
    lateral = ((target[:, 0]+target[:, 2])-(projected[:, 0]+projected[:, 2]))/2
    vertical = target[:, 3]-projected[:, 3]
    inside_x = (np.minimum(target[:, 0], projected[:, 0]) > 1
                ) & (np.maximum(target[:, 2], projected[:, 2]) < image_width-2)
    inside_y = (np.minimum(target[:, 3], projected[:, 3]) > 1
                ) & (np.maximum(target[:, 3], projected[:, 3]) < image_height-2)
    shift[:, 0] = np.where(inside_x, lateral * depths / calib.fu, 0.)
    shift[:, 1] = np.where(inside_y, vertical * depths / calib.fv, 0.)
    shift *= np.minimum(1., MAX_SHIFT_M/np.maximum(np.linalg.norm(shift, axis=1), 1e-12))[:, None]
    return shift, support


def evaluate(split, path, baseline, rules):
    from pcdet.utils import box_utils, calibration_kitti

    infos, predictions, ids, digest = load_split(split, path)
    camera = json.loads((CAMERA/f'{split}.json').read_text())['frames']
    if digest != baseline[f'{split}_predictions_sha256'] or list(camera) != ids:
        raise ValueError('Stored predictions differ from the published comparison')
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
        frame = prediction['frame_id']
        yolo = camera[frame]
        dt = resize_pedestrians(prediction, info, dimensions, (0., 0., policies['Pedestrian']['length_blend']))
        boxes = camera_boxes(dt)
        ped = boxes['name'] == 'Pedestrian'
        evidence = camera_overlap(prediction['bbox'], prediction['name'], yolo, score_weighted=True)
        scores = prediction['score'].astype(np.float64)
        keep = np.zeros(len(scores), dtype=bool)
        for category, policy in policies.items():
            rows = boxes['name'] == category
            keep[rows] = policy_mask(scores[rows], evidence[rows], policy)
        scores[ped] += policies['Pedestrian']['camera_weight']*evidence[ped]
        visible_peds = np.flatnonzero(ped & keep)
        calib = calibration_kitti.Calibration(str(DATA/'training/calib'/f'{frame}.txt')) if len(visible_peds) else None
        image_shape = info['image']['image_shape']
        if calib is not None:
            shift, support = camera_shift(boxes['bbox'][visible_peds], boxes['location'][visible_peds, 2],
                                          yolo, calib, image_shape)
        matrix = overlaps(boxes, gt)
        gt_data = np.column_stack((gt['bbox'], gt['alpha']))
        _, ig, idt, dc = clean(gt, boxes, PED, 1)
        ig, idt = np.asarray(ig, dtype=np.int64), np.asarray(idt, dtype=np.int64)
        dc = np.asarray(dc, dtype=np.float64).reshape(-1, 4)
        det_data = np.column_stack((boxes['bbox'], boxes['alpha'], np.where(keep, scores, -1.)))
        for rule in counts:
            trial_matrix, trial_data, flags = matrix, det_data, idt
            if rule is not None and calib is not None:
                minimum, axis, scale = rule
                axis_mask = {'horizontal': (1., 0.), 'vertical': (0., 1.), 'both': (1., 1.)}[axis]
                shift_for_rule = shift*axis_mask*scale
                selected = (support >= minimum) & np.any(abs(shift_for_rule) > 1e-6, axis=1)
                if selected.any():
                    rows = visible_peds[selected]
                    moved = boxes['boxes'][rows].copy()
                    moved[:, 3:5] += shift_for_rule[selected]
                    projected = box_utils.boxes3d_kitti_camera_to_imageboxes(
                        moved[:, [3, 4, 5, 2, 0, 1, 6]], calib, image_shape)
                    trial_data = det_data.copy()
                    trial_data[rows, :4] = projected
                    flags = idt.copy()
                    flags[rows] = (np.abs(projected[:, 3]-projected[:, 1]) < 25.).astype(np.int64)
                    trial_matrix = matrix.copy()
                    trial_matrix[rows] = overlaps({'name': boxes['name'][rows], 'boxes': moved}, gt)
                    affected[rule] += len(rows)
            counts[rule] += stats(trial_matrix, gt_data, trial_data, ig, flags, dc, 2, .5, 0., True)[:3]
    reports = {}
    for rule, values in counts.items():
        result = summary(values)
        result['f1'] = 2*result['tp']/max(1, 2*result['tp']+result['fp']+result['fn'])
        result['moved_boxes'] = affected[rule]
        reports[rule] = result
    return len(ids), reports


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    if args.output.exists():
        parser.error('Specify a new output file')
    baseline = json.loads((CAMERA/'balance_v2.json').read_text())
    val_count, validation = evaluate('val', PREDICTIONS, baseline, RULES)
    selected = max(RULES, key=lambda rule: (validation[rule]['f1'], -validation[rule]['fp']))
    hold_count, holdout = evaluate('holdout', HOLDOUT, baseline, (selected,))
    published = baseline['holdout']['Pedestrian']['balanced']
    if any(holdout[None][key] != published[key] for key in ('tp', 'fp', 'fn')):
        raise ValueError('Current fusion operating point could not be reproduced')
    result = {'val_frames': val_count, 'holdout_frames': hold_count, 'maximum_center_shift_m': MAX_SHIFT_M,
              'selected_rule': dict(zip(('minimum_projection_iou', 'axis', 'strength'), selected, strict=True)),
              'validation': {'current': validation[None], 'candidate': validation[selected]},
              'holdout': {'current': holdout[None], 'candidate': holdout[selected]},
              'validation_grid': [{'rule': rule, **validation[rule]} for rule in RULES],
              'protocol': 'Reproject fixed-size boxes after bounded x/y shifts in the rectified camera frame. '
                          'Keep LiDAR depth, dimensions, yaw, fused scores and selected candidates fixed. '
                          'Select by validation F1 and use the previously accessed holdout for comparison.'}
    with args.output.open('x', encoding='utf-8') as stream:
        json.dump(result, stream, indent=2, allow_nan=False)
        stream.write('\n')
    print(json.dumps({key: result[key] for key in ('selected_rule', 'validation', 'holdout')}, indent=2))


if __name__ == '__main__':
    main()
