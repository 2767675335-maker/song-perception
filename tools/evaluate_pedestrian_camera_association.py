#!/usr/bin/env python3
"""Measure whether exclusive YOLO support helps the added PointPillars pedestrians."""
import argparse
from itertools import product
import json
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np

from analyze_vehicle_errors import traced_matcher
from audit_perception_precision import YOLO_MIN, image_box_ious
from evaluate_added_pedestrians import (
    CAMERA, RULE_FIELDS, SOURCE, counts_for, filtered_scores, metrics, prepare_split, select_additions,
    with_additions,
)
from evaluate_three_class_holdout import load_split
from evaluate_three_class_nms import PED, digest, write_report


FILTER_REPORT = SOURCE.parent/'pedestrian_nms_filter/comparison.json'
REFERENCE_MODE = 'best_f1'
OLD_MINIMUM_IOU = .30
REFERENCE_THRESHOLDS = (.75, .25, .75)
MATCHED_THRESHOLDS = 'same_thresholds_without_exclusivity'
RULES = tuple(product((.70, .75, .80, .85, .90), (.25, .35, .45, .55), (.75, .90, None)))


def assign(scores, eligible, occupied):
    """Assign at most one camera box per LiDAR prediction and vice versa."""
    rows, columns = np.nonzero(eligible)
    order = np.argsort(-scores[rows, columns], kind='stable')
    assignments = np.full(scores.shape[0], -1, dtype=int)
    for index in order:
        row, column = rows[index], columns[index]
        if assignments[row] == -1 and not occupied[column]:
            assignments[row] = column
            occupied[column] = True
    return assignments


def camera_pairs(raw, old_boxes, added_boxes, yolo):
    detections = [item for item in yolo if item['category'] == PED and item['score'] >= YOLO_MIN]
    boxes = np.asarray([item['bbox'] for item in detections]).reshape(-1, 4)
    scores = np.asarray([item['score'] for item in detections])
    old_iou = image_box_ious(old_boxes, boxes)
    reserved = np.zeros(len(boxes), dtype=bool)
    assign(old_iou*scores, old_iou >= OLD_MINIMUM_IOU, reserved)
    iou = image_box_ious(added_boxes, boxes)
    return iou, raw[:, None]+iou*scores, reserved


def select_camera_support(raw, allowed, pairs, rule, exclusive=True):
    score, minimum_iou, standalone = rule
    iou, fused, reserved = pairs
    eligible = allowed[:, None] & (iou >= minimum_iou) & (fused >= score)
    assigned = assign(fused, eligible, reserved.copy()) >= 0 if exclusive else eligible.any(axis=1)
    independent = allowed & (raw >= standalone) if standalone is not None else np.zeros(len(raw), dtype=bool)
    return assigned | independent


def compare(split, comparison, previous, scratch, rules):
    policies = comparison['combined_policies']
    prior_rule = tuple(previous['validation']['selected'][REFERENCE_MODE]['rule'][key] for key in RULE_FIELDS)
    ids, frames, data, evaluator = prepare_split(split, comparison, policies, scratch)
    _, predictions, _, _ = load_split(split, scratch/f'{split}.pkl')
    camera = json.loads((CAMERA/f'{split}.json').read_text())['frames']
    matcher = evaluator['compute_statistics_jit']
    tracer = traced_matcher() if split == 'holdout' else None
    modes = ['original', 'independent_camera', MATCHED_THRESHOLDS, *rules]
    totals = {mode: np.zeros(3, dtype=np.int64) for mode in modes}
    boxes = dict.fromkeys(modes, 0)
    targets = {mode: set() for mode in modes}
    ped_frames = data['Pedestrian'][policies['Pedestrian']['length_blend']]
    for frame_id, frame, prediction, (match, *_) in zip(ids, frames, predictions, ped_frames, strict=True):
        end, before, raw, evidence, duplicate = frame
        if len(raw):
            old = before[:end] & (prediction['name'][:end] == 'Pedestrian')
            bbox = prediction['bbox']
            pairs = camera_pairs(raw, bbox[:end][old], bbox[end:], camera[frame_id])
            ious, fused, _ = pairs
            camera_support = (fused-raw[:, None]).max(axis=1, initial=0.)
            np.testing.assert_allclose(camera_support, evidence, atol=1e-10, rtol=0.)
            allowed = duplicate < prior_rule[-1]
            masks = [np.zeros(len(raw), dtype=bool), select_additions(frame, prior_rule),
                     select_camera_support(raw, allowed, pairs, REFERENCE_THRESHOLDS, exclusive=False)]
            masks.extend(select_camera_support(raw, allowed, pairs, rule) for rule in rules)
        else:
            masks = [np.zeros(0, dtype=bool)]*len(modes)
        cached = {}
        for mode, mask in zip(modes, masks, strict=True):
            key = mask.tobytes()
            if key not in cached:
                keep = with_additions(frame, mask)
                count = counts_for(matcher, match, keep)
                matched = set()
                if tracer is not None:
                    tracer['trace'].clear()
                    traced = tracer['compute_statistics_jit'](
                        *match[:2], filtered_scores(match, keep), *match[3:], 0., True)[:3]
                    if tuple(count) != traced:
                        raise ValueError(f'Assignment replay disagrees for {frame_id}')
                    matched = {(frame_id, target) for status, target, _ in tracer['trace'] if status == 'TP'}
                cached[key] = count, matched
            count, matched = cached[key]
            totals[mode] += count
            boxes[mode] += int(mask.sum())
            targets[mode].update(matched)
    results = {mode: {'metrics': metrics(totals[mode]), 'added_boxes': boxes[mode]} for mode in modes}
    if split == 'val':
        original = previous['validation']['baseline']
        independent = previous['validation']['selected'][REFERENCE_MODE]
        prior, added = independent['metrics'], independent['added_boxes_after_filter']
    else:
        original = previous['holdout']['modes']['baseline']['Pedestrian']
        prior = previous['holdout']['modes'][REFERENCE_MODE]['Pedestrian']
        added = previous['holdout']['added_boxes_after_filter'][REFERENCE_MODE]
    if (results['original']['metrics'] != original or results['independent_camera']['metrics'] != prior
            or results['independent_camera']['added_boxes'] != added):
        raise ValueError(f'{split} metrics differ from published results')
    if tracer is not None:
        for mode in rules:
            if len(targets[mode]) != totals[mode][0]:
                raise ValueError('Holdout target counts must agree with KITTI TP')
            for reference in ('original', 'independent_camera'):
                results[mode][f'compared_with_{reference}'] = {
                    'new_matches': sorted(targets[mode]-targets[reference]),
                    'lost_matches': sorted(targets[reference]-targets[mode]),
                }
    return len(ids), results


def describe(rule):
    return dict(zip(('fused_score_min', 'camera_iou_min', 'standalone_lidar_score_min'), rule, strict=True))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    if args.output.exists():
        parser.error('Specify a new output file')
    comparison_path = SOURCE/'comparison.json'
    comparison = json.loads(comparison_path.read_text())
    previous = json.loads(FILTER_REPORT.read_text())
    if previous['source_comparison_sha256'] != digest(comparison_path):
        raise ValueError('Filter and NMS comparison provenance differs')
    if previous['validation']['selected'][REFERENCE_MODE]['rule'] != dict(zip(
            RULE_FIELDS, (.75, 0., 0., .50), strict=True)):
        raise ValueError('Expected the published 0.75 pedestrian filter')
    for split in ('val', 'holdout'):
        if digest(CAMERA/f'{split}.json') != comparison['inputs_sha256'][f'{split}_camera_cache']:
            raise ValueError(f'Camera cache changed for {split}')
    with TemporaryDirectory(prefix='song-pedestrian-association-') as directory:
        scratch = Path(directory)
        val_size, val = compare('val', comparison, previous, scratch, RULES)
        original = val['original']['metrics']
        independent = val['independent_camera']['metrics']
        active = [rule for rule in RULES if val[rule]['added_boxes']]
        no_extra = [rule for rule in active if val[rule]['metrics']['fp'] <= original['fp']
                    and val[rule]['metrics']['fn'] < original['fn']]
        dominates = [rule for rule in active if val[rule]['metrics']['fp'] <= independent['fp']
                     and val[rule]['metrics']['fn'] <= independent['fn']]
        priority = lambda rule: (val[rule]['metrics']['f1'], -val[rule]['metrics']['fp'])
        best = max(dominates or active, key=priority)
        selected = {'fixed_thresholds': REFERENCE_THRESHOLDS, 'best_validation': best}
        if no_extra:
            selected['no_extra_validation_fp'] = max(no_extra, key=priority)
        print('[validation]', val_size, 'selected', selected, flush=True)
        holdout_size, holdout = compare('holdout', comparison, previous, scratch,
                                        tuple(dict.fromkeys(selected.values())))
    reference_names = ('original', 'independent_camera', MATCHED_THRESHOLDS)
    summarize = lambda rows: {**{key: rows[key] for key in reference_names},
                              **{name: {'rule': describe(rule), **rows[rule]} for name, rule in selected.items()}}
    report = {
        'method': 'Use fixed box geometry, fixed old output masks and the prior depth-aware duplicate gate. '
                  'Reserve camera boxes for visible original pedestrians at IoU >= 0.30, by descending weighted '
                  'IoU. Assign remaining camera boxes to at most one added pedestrian by descending fused score. '
                  'Allow strong LiDAR predictions through independently. Select rules on validation and replay '
                  'on the previously explored holdout. The same-threshold ablation disables reservation and '
                  'exclusive assignment. Camera and LiDAR matching uses predictions only.',
        'source_nms_comparison_sha256': digest(comparison_path), 'source_filter_sha256': digest(FILTER_REPORT),
        'validation_frames': val_size, 'holdout_frames': holdout_size,
        'validation_meets_original_fp_budget': bool(no_extra),
        'validation': summarize(val), 'holdout': summarize(holdout),
        'validation_grid': [{'rule': describe(rule), **val[rule]} for rule in RULES],
    }
    write_report(args.output, report)
    print('[holdout]', {name: result['metrics'] for name, result in report['holdout'].items()}, flush=True)


if __name__ == '__main__':
    main()
