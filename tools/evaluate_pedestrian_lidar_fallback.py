#!/usr/bin/env python3
"""Evaluate recovering pedestrians when the LiDAR box has no camera support."""
import argparse
from itertools import product
import json
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np

from analyze_pedestrian_point_support import box_membership, fov_points
from analyze_three_class_pedestrians import training_dimensions
from analyze_vehicle_errors import traced_matcher
from audit_remaining_pedestrian_misses import MODE, SCORE_REPORT, trace_frame
from evaluate_added_pedestrians import CAMERA, SOURCE, counts_for, metrics, nearby_projection_overlap, prepare_split
from evaluate_pedestrian_cyclist_conflicts import MARGIN_REPORT, cyclist_support
from evaluate_pedestrian_score_margin import RULE_FIELDS, relaxed_candidates, score_gate_inputs
from evaluate_three_class_holdout import load_split
from evaluate_three_class_nms import digest, write_report


CONFLICTS = SCORE_REPORT.with_name('cyclist_conflicts.json')
CONTROL = (.45, 20., 0)
RULES = tuple(product((.45, .50, .55, .60, .65, .70), (15., 20., 30.), (0, 30, 60, 100, 150)))
EXAMPLE_FRAME = '005391'


def describe(rule):
    return dict(zip(('lidar_score_min', 'depth_lt_m', 'min_points'), rule, strict=True))


def evaluate(split, comparison, scores, margin, conflicts, scratch, rules):
    section = 'validation' if split == 'val' else split
    policies = comparison['combined_policies']
    ped = policies['Pedestrian']
    new_threshold = scores[section]['modes'][MODE]['rule']['fused_score_min']
    margin_rule = margin[section]['rules']['no_extra_fp']
    recovery_rule = tuple(margin_rule['rule'][key] for key in RULE_FIELDS)
    ids, frames, data, evaluator = prepare_split(split, comparison, policies, scratch)
    infos, predictions, _, _ = load_split(split, scratch/f'{split}.pkl')
    camera = json.loads((CAMERA/f'{split}.json').read_text())['frames']
    length = float(training_dimensions(ids)[2])
    matcher = evaluator['compute_statistics_jit']
    tracer = traced_matcher() if split == 'holdout' else None
    modes = (None, *rules)
    totals = {rule: np.zeros(3, dtype=np.int64) for rule in modes}
    admissions = dict.fromkeys(modes, 0)
    hits = {rule: set() for rule in modes}
    example = {}
    for frame_id, frame, info, prediction, (match, _, evidence, _, names) in zip(
            ids, frames, infos, predictions, data['Pedestrian'][1.], strict=True):
        raw = match[2][:, -1]
        depth = prediction['location'][:, 2]
        projections = prediction['bbox']
        before, gap, origins, allowed = score_gate_inputs(frame, raw, evidence, names, ped, new_threshold)
        relaxed = relaxed_candidates(gap, depth, evidence, origins, allowed, recovery_rule)
        extra = np.flatnonzero(relaxed)
        veto = cyclist_support(projections[extra], camera[frame_id]) > evidence[extra]
        relaxed[extra[veto]] = False
        baseline = before | relaxed

        pool = np.flatnonzero(~baseline & (names == 'Pedestrian') & (evidence == 0.)
                              & (raw >= .45) & (depth >= 0.) & (depth < 30.))
        reference = baseline & (names == 'Pedestrian')
        duplicate = nearby_projection_overlap(projections[pool], depth[pool], projections[reference], depth[reference])
        pool = pool[(duplicate < .50) & (cyclist_support(projections[pool], camera[frame_id]) == 0.)]
        points = np.zeros(len(pool), dtype=int)
        if len(pool):
            cloud = fov_points(frame_id, info['image']['image_shape'])
            boxes = prediction['boxes_lidar'][pool].copy()
            boxes[:, 3] = length
            points = np.array([box_membership(cloud, box).sum() for box in boxes])
        if frame_id == EXAMPLE_FRAME:
            target = int(np.flatnonzero(info['annos']['name'] == 'Pedestrian')[0])
            target_ious = match[0][:, target]
            camera_free = pool[target_ious[pool] > .50]
            example = {'frame': frame_id, 'target_index': target, 'eligible_candidates': [
                {'prediction_index': int(index), 'lidar_score': float(raw[index]),
                 'depth_m': float(depth[index]), 'iou_3d': float(target_ious[index]), 'points': int(points[row])}
                for row, index in enumerate(pool) if index in camera_free]}
        cache = {}
        for rule in modes:
            if rule is None:
                selected = pool[:0]
            else:
                min_score, max_depth, min_points = rule
                selected = pool[(raw[pool] >= min_score) & (depth[pool] < max_depth) & (points >= min_points)]
            key = selected.tobytes()
            if key not in cache:
                keep = baseline.copy()
                keep[selected] = True
                count = counts_for(matcher, match, keep)
                matched = set()
                if tracer is not None:
                    traced, targets = trace_frame(tracer, match, keep)
                    if tuple(count) != traced:
                        raise ValueError(f'Matching replay differs in {frame_id}')
                    matched = {(frame_id, target) for target, (status, _) in targets.items() if status == 'TP'}
                cache[key] = count, matched
            count, matched = cache[key]
            totals[rule] += count
            admissions[rule] += len(selected)
            hits[rule].update(matched)
    if len(ids) != margin[section]['frames'] or metrics(totals[None]) != conflicts[section]['rules']['no_extra_fp']['after']:
        raise ValueError(f'{split} baseline did not reproduce the near-distance recovery demo')
    results = {rule: {'metrics': metrics(totals[rule]), 'admitted_boxes': admissions[rule]} for rule in modes}
    if tracer is not None:
        for rule, result in results.items():
            if len(hits[rule]) != totals[rule][0]:
                raise ValueError('KITTI TP totals differ from unique matches')
            result.update(new_matches=sorted(hits[rule]-hits[None]), lost_matches=sorted(hits[None]-hits[rule]))
    return len(ids), results, example


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    if args.output.exists():
        parser.error('Specify a new output file')
    path = SOURCE/'comparison.json'
    comparison, scores, margin, conflicts = (json.loads(item.read_text()) for item in (
        path, SCORE_REPORT, MARGIN_REPORT, CONFLICTS))
    if (margin['nms_comparison_sha256'] != digest(path) or margin['point_filter_sha256'] != digest(SCORE_REPORT)
            or conflicts['score_margin_sha256'] != digest(MARGIN_REPORT)
            or comparison['combined_policies']['Pedestrian']['length_blend'] != 1.):
        raise ValueError('The evaluation inputs do not match the published comparison')
    for split in ('val', 'holdout'):
        if digest(CAMERA/f'{split}.json') != comparison['inputs_sha256'][f'{split}_camera_cache']:
            raise ValueError(f'Unexpected change to camera cache for {split}')
    with TemporaryDirectory(prefix='song-lidar-pedestrian-') as temp:
        validation_frames, validation, _ = evaluate('val', comparison, scores, margin, conflicts, Path(temp), RULES)
        baseline = validation[None]['metrics']
        improves = [rule for rule in RULES if validation[rule]['metrics']['fn'] < baseline['fn']]
        strict = [rule for rule in improves if validation[rule]['metrics']['fp'] <= baseline['fp']]
        limited = [rule for rule in improves if validation[rule]['metrics']['fp'] <= baseline['fp'] + 3]

        def rank(rule):
            point = validation[rule]['metrics']
            return point['f1'], -point['fp'], -validation[rule]['admitted_boxes']

        selected = {name: max(pool, key=rank) for name, pool in (
            ('no_extra_fp', strict), ('at_most_three_extra_fp', limited), ('best_f1_among_recall_gains', improves))
                    if pool}
        selected['low_score_control'] = CONTROL
        print('[validation]', {name: (rule, validation[rule]['metrics']) for name, rule in selected.items()}, flush=True)
        holdout_frames, holdout, example = evaluate(
            'holdout', comparison, scores, margin, conflicts, Path(temp), tuple(dict.fromkeys(selected.values())))
    report = {
        'method': 'Use cached PointPillars and YOLO outputs. Preserve the near-distance recovery demo policy and '
                  'its boxes. For pedestrians with zero camera support, compare LiDAR score, camera depth and '
                  'point count in the displayed box. Exclude projected duplicates against already selected '
                  'pedestrians and candidates with overlapping cyclist evidence. Select only on validation and '
                  'replay on the previously reviewed holdout. The low-score control is diagnostic.',
        'inputs_sha256': {item.name if item != path else 'nms_comparison': digest(item)
                          for item in (path, SCORE_REPORT, MARGIN_REPORT, CONFLICTS)},
        'validation': {'frames': validation_frames, 'baseline': validation[None],
                       'no_extra_fp_qualifying_rules': len(strict),
                       'grid': [{'rule': describe(rule), **validation[rule]} for rule in RULES],
                       'selected': {name: {'rule': describe(rule), **validation[rule]} for name, rule in selected.items()}},
        'holdout': {'frames': holdout_frames, 'baseline': holdout[None], 'reviewed_frame': example,
                    'selected': {name: {'rule': describe(rule), **holdout[rule]} for name, rule in selected.items()}},
    }
    write_report(args.output, report)
    print('[holdout]', {name: holdout[rule]['metrics'] for name, rule in selected.items()}, example, flush=True)


if __name__ == '__main__':
    main()
