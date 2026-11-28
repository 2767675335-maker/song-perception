#!/usr/bin/env python3
"""Evaluate adding near pedestrians corroborated only by the 1024 camera pass."""
import argparse
from itertools import product
import json
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np

from analyze_vehicle_errors import traced_matcher
from audit_perception_precision import camera_overlap
from audit_remaining_pedestrian_misses import MODE, SCORE_REPORT, trace_frame
from evaluate_added_pedestrians import CAMERA, SOURCE, counts_for, metrics, nearby_projection_overlap, prepare_split
from evaluate_camera_resolution import CONFLICTS, EXAMPLE
from evaluate_pedestrian_cyclist_conflicts import MARGIN_REPORT, cyclist_support
from evaluate_pedestrian_score_margin import RULE_FIELDS, relaxed_candidates, score_gate_inputs
from evaluate_three_class_holdout import load_split
from evaluate_three_class_nms import digest, write_report


RESOLUTION_REPORT = SCORE_REPORT.with_name('camera_resolution.json')
RULES = tuple(product((.65, .675, .70, .725, .75), (.35, .45, .55), (15., 20., 30.), (.15, .20, .25)))


def describe(rule):
    return dict(zip(('fused_score_min', 'lidar_score_min', 'camera_depth_lt_m', 'camera_support_min'),
                    rule, strict=True))


def evaluate(split, rules, comparison, scores, margin, resolution, higher_dir, scratch):
    section = 'validation' if split == 'val' else split
    policies = comparison['combined_policies']
    pedestrian = policies['Pedestrian']
    threshold = scores[section]['modes'][MODE]['rule']['fused_score_min']
    recovery = tuple(margin[section]['rules']['no_extra_fp']['rule'][key] for key in RULE_FIELDS)
    ids, frames, data, evaluator = prepare_split(split, comparison, policies, scratch)
    _, predictions, _, _ = load_split(split, scratch/f'{split}.pkl')
    low_path, high_path = CAMERA/f'{split}.json', higher_dir/f'{split}.json'
    reference = resolution[section]
    cameras, high_cameras = (json.loads(path.read_text())['frames'] for path in (low_path, high_path))
    if ({'768': digest(low_path), '1024': digest(high_path)} != reference['input_sha256']
            or list(cameras) != ids or list(high_cameras) != ids or len(ids) != reference['frames']):
        raise ValueError(f'{split} resolution predictions differ from the preceding experiment')

    matcher = evaluator['compute_statistics_jit']
    tracer = traced_matcher() if split == 'holdout' else None
    modes = (None, *rules)
    totals = {rule: np.zeros(3, dtype=np.int64) for rule in modes}
    admissions = dict.fromkeys(modes, 0)
    matches = {rule: set() for rule in modes}
    example = None
    frames_requiring_high_resolution = 0
    for frame_id, frame, prediction, (match, _, evidence, _, names) in zip(
            ids, frames, predictions, data['Pedestrian'][pedestrian['length_blend']], strict=True):
        raw = match[2][:, -1]
        depth = prediction['location'][:, 2]
        projections = prediction['bbox']
        camera = cameras[frame_id]
        before, gap, origins, allowed = score_gate_inputs(frame, raw, evidence, names, pedestrian, threshold)
        relaxed = np.flatnonzero(relaxed_candidates(gap, depth, evidence, origins, allowed, recovery))
        before[relaxed] = cyclist_support(projections[relaxed], camera) <= evidence[relaxed]

        pool = np.flatnonzero(~before & (names == 'Pedestrian') & (evidence == 0.)
                              & (raw >= .35) & (depth > 0.) & (depth < 30.))
        visible = before & (names == 'Pedestrian')
        duplicate = nearby_projection_overlap(projections[pool], depth[pool], projections[visible], depth[visible])
        pool = pool[(duplicate < .50) & (cyclist_support(projections[pool], camera) == 0.)]
        frames_requiring_high_resolution += bool(len(pool))
        high_camera = high_cameras[frame_id]
        support = camera_overlap(projections[pool], names[pool], high_camera, score_weighted=True)
        cyclist = cyclist_support(projections[pool], high_camera)
        fused = raw[pool]+support
        cache = {}
        for rule in modes:
            selected = pool[:0]
            if rule is not None:
                score_min, lidar_min, depth_max, camera_min = rule
                selected = pool[(fused >= score_min) & (raw[pool] >= lidar_min) & (depth[pool] < depth_max)
                                & (support >= camera_min) & (support >= cyclist)]
            key = selected.tobytes()
            if key not in cache:
                keep = before.copy()
                keep[selected] = True
                count = counts_for(matcher, match, keep)
                hits = set()
                if tracer is not None:
                    traced, targets = trace_frame(tracer, match, keep)
                    if tuple(count) != traced:
                        raise ValueError(f'Matching trace differs on {frame_id}')
                    hits = {(frame_id, target) for target, (status, _) in targets.items() if status == 'TP'}
                cache[key] = count, hits
            count, hits = cache[key]
            totals[rule] += count
            admissions[rule] += len(selected)
            matches[rule].update(hits)
        if frame_id == EXAMPLE[0]:
            iou = match[0][pool, EXAMPLE[1]]
            example = [{'prediction_index': int(pool[i]), 'lidar_score': float(raw[pool[i]]),
                        'depth_m': float(depth[pool[i]]), 'camera_support_1024': float(support[i]),
                        'cyclist_support_1024': float(cyclist[i]), 'fused_score': float(fused[i]),
                        'iou_3d': float(iou[i])} for i in np.flatnonzero((iou > .50) & (match[4][pool] == 0))]

    if metrics(totals[None]) != reference['resolutions']['768']['classes']['Pedestrian']['fused_3d']:
        raise ValueError(f'{split} failed to reproduce the 768 resolution baseline')
    results = {rule: {'metrics': metrics(totals[rule]), 'admitted_boxes': admissions[rule]} for rule in modes}
    if tracer is not None:
        for rule, result in results.items():
            if len(matches[rule]) != totals[rule][0]:
                raise ValueError('KITTI TP counts differ from the distinct matched targets')
            result.update(new_matches=sorted(matches[rule]-matches[None]), lost_matches=sorted(matches[None]-matches[rule]))
    return {'frames': len(ids), 'frames_with_fallback_candidates': frames_requiring_high_resolution,
            'input_sha256': reference['input_sha256'], 'baseline': results[None]}, results, example


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--predictions-1024', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    if args.output.exists():
        parser.error('Specify a new report path')
    sources = {'nms': SOURCE/'comparison.json', 'score': SCORE_REPORT, 'margin': MARGIN_REPORT,
               'conflicts': CONFLICTS, 'resolution': RESOLUTION_REPORT}
    comparison, scores, margin, conflicts, resolution = (
        json.loads(sources[name].read_text()) for name in ('nms', 'score', 'margin', 'conflicts', 'resolution'))
    hashes = {name: digest(path) for name, path in sources.items()}
    if (resolution['nms_comparison_sha256'] != hashes['nms'] or resolution['fusion_rule_sha256'] != hashes['conflicts']
            or conflicts['score_margin_sha256'] != hashes['margin'] or margin['point_filter_sha256'] != hashes['score']
            or margin['nms_comparison_sha256'] != hashes['nms']):
        raise ValueError('Saved fusion and resolution experiment inputs differ')
    for section in ('validation', 'holdout'):
        expected = conflicts[section]['rules']['no_extra_fp']['after']
        if resolution[section]['resolutions']['768']['classes']['Pedestrian']['fused_3d'] != expected:
            raise ValueError(f'{section} saved 768 baseline differs from the fusion experiment')
    with TemporaryDirectory(prefix='song-camera-resolution-fallback-') as directory:
        scratch = Path(directory)
        validation, results, _ = evaluate('val', RULES, comparison, scores, margin, resolution,
                                           args.predictions_1024, scratch)
        baseline = validation['baseline']['metrics']
        improving = [rule for rule in RULES if results[rule]['metrics']['fn'] < baseline['fn']]
        validation['grid'] = [{'rule': describe(rule), **results[rule]} for rule in RULES]
        strict = [rule for rule in improving if results[rule]['metrics']['fp'] <= baseline['fp']]
        limited = [rule for rule in improving if results[rule]['metrics']['fp'] <= baseline['fp']+3]

        def rank(rule):
            point = results[rule]['metrics']
            return point['f1'], -point['fp'], -results[rule]['admitted_boxes']

        selected = {name: max(pool, key=rank) for name, pool in (
            ('no_extra_fp', strict), ('up_to_three_extra_fp', limited),
            ('best_f1_among_recall_gains', improving)) if pool}
        validation['qualifying_rules_with_no_extra_fp'] = len(strict)
        validation['qualifying_rules_with_up_to_three_extra_fp'] = len(limited)
        print('[validation]', {name: (rule, results[rule]['metrics']) for name, rule in selected.items()}, flush=True)
        holdout, held, example = evaluate('holdout', tuple(dict.fromkeys(selected.values())), comparison, scores,
                                          margin, resolution, args.predictions_1024, scratch)
    for block, values in ((validation, results), (holdout, held)):
        block['selected'] = {name: {'rule': describe(rule), **values[rule]} for name, rule in selected.items()}
    holdout['reviewed_target'] = {'frame': EXAMPLE[0], 'target_index': EXAMPLE[1], 'candidates': example}
    write_report(args.output, {
        'method': 'Preserve the existing 768 camera fusion. Consider suppressed pedestrians with zero 768 '
                  'camera support. Exclude projection duplicates at similar depths and 768 cyclist overlap. '
                  'Use 1024 camera support and cyclist conflict scores on the remaining boxes. Select on '
                  'validation and replay the selected rules on the previously reviewed holdout.',
        'inputs_sha256': hashes, 'validation': validation, 'holdout': holdout,
    })
    print('[holdout]', {name: held[rule]['metrics'] for name, rule in selected.items()}, example, flush=True)


if __name__ == '__main__':
    main()
