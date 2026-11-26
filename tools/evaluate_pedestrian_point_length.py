#!/usr/bin/env python3
"""Evaluate LiDAR point-based length estimates for added pedestrian detections."""
import argparse
from itertools import product
import json
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np

from analyze_pedestrian_point_support import box_membership, fov_points
from analyze_three_class_pedestrians import DATA, camera_boxes, training_dimensions
from analyze_vehicle_errors import traced_matcher
from analyze_vehicle_results import overlaps
from evaluate_added_pedestrians import (
    CAMERA, RULE_FIELDS, SOURCE, counts_for, filtered_scores, metrics, prepare_split,
    select_additions, with_additions,
)
from evaluate_three_class_holdout import load_split
from evaluate_three_class_nms import digest, write_report
from visualize_predictions import module


FILTER_REPORT = SOURCE.parent/'pedestrian_nms_filter/comparison.json'
FILTER_MODE = 'best_f1'
RULES = tuple(product((15, 30, 60), (.05, .10), (1., 1.25, 1.50), (.5, 1.)))
MINIMUM_LENGTH = .45


def point_spans(points, boxes):
    counts = np.zeros(len(boxes), dtype=int)
    spans = np.zeros((len(boxes), 2))
    for index, box in enumerate(boxes):
        relative = points[box_membership(points, box), :2]-box[:2]
        counts[index] = len(relative)
        if counts[index] >= 15:
            along = relative @ np.array([np.cos(box[6]), np.sin(box[6])])
            lower, inner_lower, inner_upper, upper = np.quantile(along, [.05, .10, .90, .95])
            spans[index] = (upper-lower, inner_upper-inner_lower)
    return counts, spans


def estimate_length(prior, counts, spans, rule):
    minimum_points, trim, scale, blend = rule
    extent = spans[:, 0 if trim == .05 else 1]
    estimate = np.clip(extent*scale, MINIMUM_LENGTH, prior)
    return np.where(counts >= minimum_points, prior+blend*(estimate-prior), prior)


def replace_lengths(match, indexes, camera, lengths, gt, names, calib, image_shape):
    matrix, gt_data, dt_data, ignored_gt, ignored_dt, dc, metric, threshold = match
    adjusted = camera.copy()
    # Camera coordinates use [h, w, l, x, y, z, yaw] in the IoU helper.
    adjusted[:, 2] = lengths
    from pcdet.utils.box_utils import boxes3d_kitti_camera_to_imageboxes
    projected = boxes3d_kitti_camera_to_imageboxes(adjusted[:, [3, 4, 5, 2, 0, 1, 6]], calib, image_shape)
    matrix = matrix.copy()
    matrix[indexes] = overlaps({'name': names[indexes], 'boxes': adjusted}, gt)
    dt_data = dt_data.copy()
    dt_data[indexes, :4] = projected
    ignored_dt = ignored_dt.copy()
    # All edited rows are pedestrians. KITTI Moderate ignores projections under 25 px.
    ignored_dt[indexes] = np.abs(projected[:, 3]-projected[:, 1]) < 25.
    return matrix, gt_data, dt_data, ignored_gt, ignored_dt, dc, metric, threshold


def matching_targets(tracer, frame_id, match, keep):
    tracer['trace'].clear()
    tracer['compute_statistics_jit'](*match[:2], filtered_scores(match, keep), *match[3:], 0., True)
    return {(frame_id, target) for status, target, _ in tracer['trace'] if status == 'TP'}


def compare(split, comparison, prior_results, scratch, rules):
    policies = comparison['combined_policies']
    if policies['Pedestrian']['length_blend'] != 1.:
        raise ValueError('The reference policy must apply the training median pedestrian length')
    ids, inputs, data, evaluator = prepare_split(split, comparison, policies, scratch)
    infos, raw_predictions, _, _ = load_split(split, scratch/f'{split}.pkl')
    prior = float(training_dimensions(ids)[2])
    rule_data = prior_results['validation']['selected'][FILTER_MODE]['rule']
    filter_rule = tuple(rule_data[key] for key in RULE_FIELDS)
    stats = evaluator['compute_statistics_jit']
    trace = traced_matcher() if split == 'holdout' else None
    fixed_tp, changed_tp = set(), {rule: set() for rule in rules}
    baseline, fixed = np.zeros(3, dtype=np.int64), np.zeros(3, dtype=np.int64)
    delta = {rule: np.zeros(3, dtype=np.int64) for rule in rules}
    selected = 0
    counts_by_rule = dict.fromkeys(rules, 0)
    for frame, inp, info, prediction, entry in zip(
            ids, inputs, infos, raw_predictions, data['Pedestrian'][1.], strict=True):
        match, _, _, _, names = entry
        offset, before, *_ = inp
        additions = select_additions(inp, filter_rule)
        keep = with_additions(inp, additions)
        original = counts_for(stats, match, before)
        baseline += original
        fixed_frame = counts_for(stats, match, keep) if additions.any() else original
        fixed += fixed_frame
        if trace is not None:
            frame_tp = matching_targets(trace, frame, match, keep)
            fixed_tp.update(frame_tp)
        if not additions.any():
            if trace is not None:
                for matched in changed_tp.values():
                    matched.update(frame_tp)
            continue
        indexes = offset+np.flatnonzero(additions)
        selected += len(indexes)
        boxes = prediction['boxes_lidar'][indexes].copy()
        boxes[:, 3] = prior
        image_shape = info['image']['image_shape']
        counts, spans = point_spans(fov_points(frame, image_shape), boxes)
        gt = camera_boxes(info['annos'])
        camera = camera_boxes(prediction)['boxes'][indexes]
        calib = module.Calibration(str(DATA/'training/calib'/f'{frame}.txt'))
        for rule in rules:
            lengths = estimate_length(prior, counts, spans, rule)
            changed = np.abs(lengths-prior) > 1e-6
            counts_by_rule[rule] += int(changed.sum())
            edited = (replace_lengths(match, indexes[changed], camera[changed], lengths[changed],
                                      gt, names, calib, image_shape) if changed.any() else match)
            if changed.any():
                delta[rule] += counts_for(stats, edited, keep)-fixed_frame
            if trace is not None:
                changed_tp[rule].update(matching_targets(trace, frame, edited, keep) if changed.any() else frame_tp)
    report = {'frames': len(ids), 'fixed_length_m': prior, 'selected_additions': selected,
              'original': metrics(baseline), 'fixed': metrics(fixed)}
    expected = prior_results['validation'] if split == 'val' else prior_results['holdout']
    references = (expected['baseline'], expected['selected'][FILTER_MODE]['metrics']) if split == 'val' else (
        expected['modes']['baseline']['Pedestrian'], expected['modes'][FILTER_MODE]['Pedestrian'])
    selected_reference = (expected['selected'][FILTER_MODE]['added_boxes_after_filter'] if split == 'val' else
                          expected['added_boxes_after_filter'][FILTER_MODE])
    if selected != selected_reference or any(report[key] != value for key, value in zip(
            ('original', 'fixed'), references, strict=True)):
        raise ValueError(f'{split} reference selection and metrics must match the published comparison')
    changes = {rule: {'metrics': metrics(fixed+delta[rule]), 'edited_boxes': counts_by_rule[rule]} for rule in rules}
    if trace is not None:
        if len(fixed_tp) != fixed[0]:
            raise ValueError('Fixed-length TP trace disagrees with the KITTI counts')
        for rule, result in changes.items():
            matched = changed_tp[rule]
            if len(matched) != result['metrics']['tp']:
                raise ValueError('Point-length TP trace disagrees with the KITTI counts')
            result['new_matches'] = sorted(matched-fixed_tp)
            result['lost_matches'] = sorted(fixed_tp-matched)
    return report, changes


def describe(rule):
    return dict(zip(('minimum_points', 'trim_each_tail', 'span_multiplier', 'blend'), rule, strict=True))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    if args.output.exists():
        parser.error('Specify a new output file')
    comparison_path = SOURCE/'comparison.json'
    comparison = json.loads(comparison_path.read_text())
    prior_results = json.loads(FILTER_REPORT.read_text())
    if prior_results['source_comparison_sha256'] != digest(comparison_path):
        raise ValueError('The filter and NMS comparison inputs differ')
    for split in ('val', 'holdout'):
        if digest(CAMERA/f'{split}.json') != comparison['inputs_sha256'][f'{split}_camera_cache']:
            raise ValueError(f'Camera cache changed for {split}')
    with TemporaryDirectory(prefix='song-point-length-') as temp:
        scratch = Path(temp)
        validation, trials = compare('val', comparison, prior_results, scratch, RULES)
        fixed = validation['fixed']
        active = {rule: item['metrics'] for rule, item in trials.items() if item['edited_boxes']}
        preferred = [rule for rule, row in active.items() if row['fp'] <= fixed['fp'] and row['fn'] <= fixed['fn']
                     and (row['fp'] < fixed['fp'] or row['fn'] < fixed['fn'])]
        best = max(preferred or list(active),
                   key=lambda rule: (active[rule]['f1'], -active[rule]['fp'], -trials[rule]['edited_boxes']),
                   default=None)
        validation['grid'] = [{'rule': describe(rule), **row} for rule, row in trials.items()]
        selection = describe(best) if best is not None else None
        print('[validation]', len(trials), 'rules, selected', selection, 'improves without trade-off:', bool(preferred),
              flush=True)
        holdout, checks = compare('holdout', comparison, prior_results, scratch, (best,) if best else ())
        holdout['point_length'] = checks.get(best)
    result = {'filter_mode': FILTER_MODE, 'source_nms_comparison_sha256': digest(comparison_path),
              'source_filter_sha256': digest(FILTER_REPORT), 'selected_rule': selection,
              'validation_improved_without_tradeoff': bool(preferred), 'minimum_length_m': MINIMUM_LENGTH,
              'method': 'Keep the published addition mask fixed. Use in-FOV LiDAR points inside the current '
                        'length-prior box, estimate their trimmed span along the predicted length axis, and '
                        'allow shrinkage toward the resulting length. Recalculate projections and KITTI '
                        'Moderate matching. Select on validation with preference for a rule improving one '
                        'error without worsening the other, then rank by F1. Holdout was used in prior development.',
              'validation': validation, 'holdout': holdout}
    write_report(args.output, result)
    print('[holdout]', holdout['fixed'], holdout['point_length'], flush=True)


if __name__ == '__main__':
    main()
