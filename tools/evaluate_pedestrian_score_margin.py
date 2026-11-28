#!/usr/bin/env python3
"""Evaluate selective score relaxation for near-threshold pedestrian boxes."""
import argparse
from itertools import product
import json
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np

from analyze_vehicle_errors import traced_matcher
from audit_filtered_pedestrian_candidates import DUPLICATE_MAX, RESIDUAL
from audit_remaining_pedestrian_misses import MODE, SCORE_REPORT, trace_frame
from evaluate_added_pedestrians import CAMERA, SOURCE, counts_for, metrics, prepare_split, select_additions, with_additions
from evaluate_three_class_holdout import load_split
from evaluate_three_class_nms import digest, write_report


AUDIT = SCORE_REPORT.with_name('filtered_candidates.json')
DEPTHS = {'all': (0., np.inf), 'near': (0., 20.), 'middle': (20., 40.), 'under_40': (0., 40.)}
RULES = tuple(product((.025, .05), DEPTHS, (0., .10, .20, .30), ('all', 'original', 'added')))


def relaxed_candidates(gap, depth, evidence, origins, allowed, rule):
    margin, band, camera_min, source = rule
    low, high = DEPTHS[band]
    keep = allowed & (gap > 0.) & (gap <= margin) & (depth >= low) & (depth < high) & (evidence >= camera_min)
    if source != 'all':
        keep &= (origins == 'original') if source == 'original' else (origins == 'added')
    return keep


def score_gate_inputs(frame, scores, evidence, names, ped, new_threshold):
    end, _, _, _, duplicate = frame
    baseline = with_additions(frame, select_additions(frame, (new_threshold, 0., 0., DUPLICATE_MAX)))
    original = np.arange(len(names)) < end
    origins = np.where(original, 'original', 'added')
    gap = (np.where(original, ped['threshold'], new_threshold)
           - (scores + np.where(original, ped['camera_weight'], 1.)*evidence))
    allowed = (~baseline & (names == 'Pedestrian')
               & np.concatenate((np.ones(end, dtype=bool), duplicate < DUPLICATE_MAX)))
    return baseline, gap, origins, allowed


def evaluate(split, rules, comparison, scores, audit, scratch):
    section = 'validation' if split == 'val' else split
    reference = scores[section]['modes'][MODE]
    new_threshold = reference['rule']['fused_score_min']
    policies = comparison['combined_policies']
    ped = policies['Pedestrian']
    ids, frames, data, evaluator = prepare_split(split, comparison, policies, scratch)
    _, predictions, _, _ = load_split(split, scratch/f'{split}.pkl')
    match_frames = data['Pedestrian'][ped['length_blend']]
    matcher = evaluator['compute_statistics_jit']
    tracer = traced_matcher() if split == 'holdout' else None
    modes = (None, *rules)
    counts = {rule: np.zeros(3, dtype=np.int64) for rule in modes}
    additions = dict.fromkeys(modes, 0)
    matched = {rule: set() for rule in modes}
    reference_additions = 0
    for frame_id, frame, prediction, (match, _, evidence, _, names) in zip(
            ids, frames, predictions, match_frames, strict=True):
        baseline, gap, origins, allowed = score_gate_inputs(frame, match[2][:, -1], evidence, names, ped, new_threshold)
        reference_additions += int(baseline[frame[0]:].sum())
        depth = prediction['location'][:, 2]
        cache = {}
        for rule in modes:
            extra = (relaxed_candidates(gap, depth, evidence, origins, allowed, rule) if rule is not None
                     else np.zeros(len(names), dtype=bool))
            key = extra.tobytes()
            if key not in cache:
                keep = baseline | extra
                values = counts_for(matcher, match, keep)
                hits = set()
                if tracer is not None:
                    traced, targets = trace_frame(tracer, match, keep)
                    if tuple(values) != traced:
                        raise ValueError(f'Matching trace differs in {frame_id}')
                    hits = {(frame_id, target) for target, (status, _) in targets.items() if status == 'TP'}
                cache[key] = values, hits
            values, hits = cache[key]
            counts[rule] += values
            additions[rule] += int(extra.sum())
            matched[rule].update(hits)
    if (len(ids) != scores[section]['frames'] or reference_additions != reference['added_boxes']
            or metrics(counts[None]) != reference['metrics'] or reference['metrics'] != audit[section]['metrics']['current']):
        raise ValueError(f'{split} did not reproduce the current operating point')
    results = {rule: {'metrics': metrics(counts[rule]), 'admitted_boxes': additions[rule]} for rule in modes}
    if tracer is not None:
        filtered = {(row['frame'], row['target_index']) for row in audit[section]['targets']}
        for rule in modes:
            if len(matched[rule]) != counts[rule][0]:
                raise ValueError('Unique target matches disagree with KITTI TP count')
            gained, lost = matched[rule]-matched[None], matched[None]-matched[rule]
            results[rule].update(new_matches=sorted(gained), lost_matches=sorted(lost),
                                 recovered_from_filtered_audit=len(gained & filtered))
    return len(ids), results


RULE_FIELDS = ('score_margin', 'predicted_depth_band', 'camera_support_min', 'candidate_source')


def describe(rule):
    return dict(zip(RULE_FIELDS, rule, strict=True))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    if args.output.exists():
        parser.error('Specify a new output path')
    comparison_path = SOURCE/'comparison.json'
    comparison, scores, audit = (json.loads(path.read_text()) for path in (comparison_path, SCORE_REPORT, AUDIT))
    source_hashes = {'nms_comparison_sha256': digest(comparison_path), 'point_filter_sha256': digest(SCORE_REPORT),
                     'residual_sha256': digest(RESIDUAL)}
    if audit['mode'] != MODE or any(audit[key] != value for key, value in source_hashes.items()):
        raise ValueError('Prior gate audit and operating point do not agree')
    if 'lidar_threshold' in comparison['combined_policies']['Pedestrian']:
        raise ValueError('Expected an original pedestrian policy with a single score gate')
    with TemporaryDirectory(prefix='song-pedestrian-margin-') as temp:
        for split in ('val', 'holdout'):
            if digest(CAMERA/f'{split}.json') != comparison['inputs_sha256'][f'{split}_camera_cache']:
                raise ValueError(f'Camera cache changed for {split}')
        val_frames, val = evaluate('val', RULES, comparison, scores, audit, Path(temp))
        base = val[None]['metrics']
        improve = [rule for rule in RULES if val[rule]['metrics']['fn'] < base['fn']]
        strict = [rule for rule in improve if val[rule]['metrics']['fp'] <= base['fp']]
        fp_limit = base['fp'] + max(1, base['fp']//100)
        limited = [rule for rule in improve if val[rule]['metrics']['fp'] <= fp_limit]

        def rank(rule):
            score = val[rule]['metrics']
            return score['f1'], -score['fp'], -val[rule]['admitted_boxes']

        selected = {name: max(pool, key=rank) for name, pool in (
            ('no_extra_fp', strict), ('limited_fp', limited), ('best_f1_among_recall_gains', improve)) if pool}
        selected['uniform_half_tenth'] = (.05, 'all', 0., 'all')
        print('[validation]', {name: (describe(rule), val[rule]['metrics']) for name, rule in selected.items()}, flush=True)
        held_frames, held = evaluate('holdout', tuple(dict.fromkeys(selected.values())),
                                     comparison, scores, audit, Path(temp))
    report = {
        **source_hashes, 'gate_audit_sha256': digest(AUDIT), 'mode': MODE,
        'method': 'Relax only the score gate using predicted camera depth, weighted YOLO projection overlap, '
                  'and box source. Keep geometry and existing detections fixed; reuse the original duplicate gate '
                  'on all added boxes. Evaluate every frame using KITTI Moderate, select rules on validation, and '
                  'replay only selected rules and a uniform 0.05 control on the previously explored holdout.',
        'validation_no_extra_fp_qualifying_rules': len(strict), 'validation_limited_fp_cap': fp_limit,
        'validation': {'frames': val_frames, 'current': val[None],
                       'rules': {name: {'rule': describe(rule), **val[rule]} for name, rule in selected.items()}},
        'holdout': {'frames': held_frames, 'current': held[None],
                    'rules': {name: {'rule': describe(rule), **held[rule]} for name, rule in selected.items()}},
        'validation_grid': [{'rule': describe(rule), **val[rule]} for rule in RULES],
    }
    write_report(args.output, report)
    print('[holdout]', {name: held[rule]['metrics'] for name, rule in selected.items()}, flush=True)


if __name__ == '__main__':
    main()
