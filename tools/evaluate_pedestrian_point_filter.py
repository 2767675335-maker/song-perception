#!/usr/bin/env python3
"""Evaluate LiDAR point support as a filter for added pedestrian boxes."""
import argparse
from itertools import product
import json
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np

from analyze_pedestrian_point_support import box_membership, fov_points
from analyze_three_class_pedestrians import training_dimensions
from analyze_vehicle_errors import traced_matcher
from evaluate_added_pedestrians import (
    CAMERA, SOURCE, counts_for, filtered_scores, metrics, prepare_split, select_additions,
    with_additions,
)
from evaluate_three_class_holdout import load_split
from evaluate_three_class_nms import digest, write_report


FILTER_REPORT = SOURCE.parent/'pedestrian_nms_filter/comparison.json'
RULES = tuple(product((.70, .75, .80, .85), (0, 10, 30, 60, 100), (0., .30, .50)))
REFERENCES = {'best_f1': (.75, 0, 0.), 'low_extra_false_positives': (.80, 0, 0.)}


def point_support(points, boxes):
    counts = np.zeros(len(boxes), dtype=int)
    vertical = np.zeros(len(boxes))
    for index, box in enumerate(boxes):
        heights = points[box_membership(points, box), 2]
        counts[index] = len(heights)
        if len(heights) >= 3:
            low, high = np.quantile(heights, (.10, .90))
            vertical[index] = (high-low)/box[5]
    return counts, vertical


def describe(rule):
    score, points, vertical = rule
    return {'fused_score_min': score, 'box_points_min': points, 'vertical_span_fraction_min': vertical}


def compare(split, comparison, previous, scratch, rules):
    policies = comparison['combined_policies']
    ids, frames, data, evaluator = prepare_split(split, comparison, policies, scratch)
    infos, raw_predictions, _, _ = load_split(split, scratch/f'{split}.pkl')
    prior = float(training_dimensions(ids)[2])
    matcher = evaluator['compute_statistics_jit']
    tracer = traced_matcher() if split == 'holdout' else None
    modes = (None, *rules)
    totals = {mode: np.zeros(3, dtype=np.int64) for mode in modes}
    added_counts = dict.fromkeys(modes, 0)
    targets = {mode: set() for mode in modes}
    measured = 0
    for frame_id, frame, info, prediction, (match, *_) in zip(
            ids, frames, infos, raw_predictions, data['Pedestrian'][1.], strict=True):
        end, _, raw, _, _ = frame
        # All trials preserve the existing depth-aware duplicate threshold.
        pool = select_additions(frame, (.70, 0., 0., .50))
        counts = np.zeros(len(raw), dtype=int)
        vertical = np.zeros(len(raw))
        if pool.any():
            boxes = prediction['boxes_lidar'][end:][pool].copy()
            boxes[:, 3] = prior
            counts[pool], vertical[pool] = point_support(
                fov_points(frame_id, info['image']['image_shape']), boxes)
            measured += int(pool.sum())
        cached = {}
        for mode in modes:
            if mode is None:
                added = np.zeros(len(raw), dtype=bool)
            else:
                score, min_points, min_vertical = mode
                added = select_additions(frame, (score, 0., 0., .50))
                added &= (counts >= min_points) & (vertical >= min_vertical)
            key = added.tobytes()
            if key not in cached:
                keep = with_additions(frame, added)
                values = counts_for(matcher, match, keep)
                matched = set()
                if tracer is not None:
                    tracer['trace'].clear()
                    traced = tracer['compute_statistics_jit'](
                        *match[:2], filtered_scores(match, keep), *match[3:], 0., True)[:3]
                    if traced != tuple(values):
                        raise ValueError(f'Assignment trace differs for {frame_id}')
                    matched = {(frame_id, target) for status, target, _ in tracer['trace'] if status == 'TP'}
                cached[key] = values, matched
            values, matched = cached[key]
            totals[mode] += values
            added_counts[mode] += int(added.sum())
            targets[mode].update(matched)
    results = {mode: {'metrics': metrics(totals[mode]), 'added_boxes': added_counts[mode]} for mode in modes}
    if split == 'val':
        original = previous['validation']['baseline']
        references = {key: previous['validation']['selected'][key]['metrics'] for key in REFERENCES}
    else:
        original = previous['holdout']['modes']['baseline']['Pedestrian']
        references = {key: previous['holdout']['modes'][key]['Pedestrian'] for key in REFERENCES}
    if results[None]['metrics'] != original or any(results[rule]['metrics'] != references[name]
                                                   for name, rule in REFERENCES.items()):
        raise ValueError(f'{split} failed to reproduce reference results')
    if tracer is not None:
        for mode in modes:
            if len(targets[mode]) != totals[mode][0]:
                raise ValueError('Unique holdout matches differ from the KITTI TP count')
            results[mode]['matches_gained_vs_original'] = sorted(targets[mode]-targets[None])
            results[mode]['matches_lost_vs_original'] = sorted(targets[None]-targets[mode])
    return {'frames': len(ids), 'measured_boxes': measured, 'fixed_length_m': prior}, results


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
        raise ValueError('Pedestrian filter and NMS comparison do not agree')
    if comparison['combined_policies']['Pedestrian']['length_blend'] != 1.:
        raise ValueError('Expected the fixed training median length policy')
    for split in ('val', 'holdout'):
        if digest(CAMERA/f'{split}.json') != comparison['inputs_sha256'][f'{split}_camera_cache']:
            raise ValueError(f'Camera cache changed for {split}')

    with TemporaryDirectory(prefix='song-pedestrian-point-filter-') as temp:
        scratch = Path(temp)
        validation, val = compare('val', comparison, previous, scratch, RULES)
        active = [rule for rule in RULES if rule[1:] != (0, 0.) and val[rule]['added_boxes']]
        original = val[None]['metrics']
        tight = [rule for rule in active if val[rule]['metrics']['fp'] <= original['fp']
                 and val[rule]['metrics']['fn'] < original['fn']]
        limited = [rule for rule in active
                   if val[rule]['metrics']['fp'] <= previous['validation']['low_extra_false_positives_limit']
                   and val[rule]['metrics']['fn'] < original['fn']]
        def rank(rule):
            return val[rule]['metrics']['f1'], -val[rule]['metrics']['fp']

        selected = {}
        if active:
            selected['point_support_best_f1'] = max(active, key=rank)
        if tight:
            selected['point_support_no_extra_fp'] = max(tight, key=rank)
        if limited:
            selected['point_support_limited_fp'] = max(limited, key=rank)
        print('[validation]', validation, selected, flush=True)
        rows = {**REFERENCES, **selected}
        for name, (score, _, _) in selected.items():
            control = (score, 0, 0.)
            if control not in REFERENCES.values():
                rows[f'{name}_score_only'] = control
        holdout, held = compare('holdout', comparison, previous, scratch, tuple(dict.fromkeys(rows.values())))
    grid = [{'rule': describe(rule), **val[rule]} for rule in RULES]
    for section, result in ((validation, val), (holdout, held)):
        section['original'] = result[None]
        section['modes'] = {name: {'rule': describe(rule), **result[rule]} for name, rule in rows.items()}
    report = {
        'method': 'Keep the original detections and existing duplicate gate. Take points from the camera field '
                  'of view inside each additional oriented, fixed-length LiDAR box. Use point count and the '
                  '10th-to-90th-percentile vertical span divided by box height. Tune on KITTI validation and '
                  'apply the selected rules to the previously explored holdout. Ground truth is only used '
                  'for evaluating detections and validation selection.',
        'nms_comparison_sha256': digest(comparison_path), 'source_filter_sha256': digest(FILTER_REPORT),
        'validation_meets_original_fp_budget': bool(tight),
        'validation_fp_budget_for_limited_mode': previous['validation']['low_extra_false_positives_limit'],
        'validation': validation, 'holdout': holdout, 'validation_grid': grid,
    }
    write_report(args.output, report)
    print('[holdout]', {name: row['metrics'] for name, row in holdout['modes'].items()}, flush=True)


if __name__ == '__main__':
    main()
