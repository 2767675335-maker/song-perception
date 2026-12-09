#!/usr/bin/env python3
"""Calibrate a filter for pedestrian boxes added by class-specific NMS."""
import argparse
from collections import Counter
from itertools import product
import json
from pathlib import Path
import pickle
from tempfile import TemporaryDirectory

import numpy as np

from analyze_vehicle_errors import traced_matcher
from audit_perception_precision import summary
from evaluate_camera_lidar_balance import CAMERA, policy_mask, prepare
from evaluate_three_class_holdout import load_split
from evaluate_three_class_nms import BASELINE, CLASSES, digest, write_report
from run_three_class_holdout import ROOT


SOURCE = ROOT/'outputs/three_class/nms_comparison_epoch80'
VALIDATION_FP_ALLOWANCE = .01
RULE_FIELDS = ('fused_score_min', 'lidar_score_min', 'weighted_camera_iou_min',
               'max_projected_iou_at_similar_depth')
RULES = tuple(product(
    (.75, .80, .85, .90, .95, 1., 1.05, 1.10),
    (0., .25, .40, .55, .70),
    (0., .15, .25, .35, .45, .55),
    (None, .30, .50),
))


def row_keys(predictions):
    return [(name, *box, score) for name, box, score in
            zip(predictions['name'], predictions['boxes_lidar'], predictions['score'], strict=True)]


def new_pedestrians(original, candidate):
    original_keys = set(row_keys(original))
    keys = row_keys(candidate)
    if len(original_keys) != len(original['name']) or len(set(keys)) != len(keys):
        raise ValueError(f"Duplicate prediction identity in frame {original['frame_id']}")
    return np.array([name == 'Pedestrian' and key not in original_keys
                     for name, key in zip(candidate['name'], keys, strict=True)], dtype=bool)


def merge_frame(original, candidate):
    if original['frame_id'] != candidate['frame_id']:
        raise ValueError('Cannot merge predictions from different frames')
    added = new_pedestrians(original, candidate)
    return {key: np.concatenate((value, candidate[key][added]), axis=0)
            if key != 'frame_id' else value for key, value in original.items()}


def make_union(split, report, scratch):
    variant = report['selected_alternative']
    section = 'validation' if split == 'val' else split
    saved = []
    for name in (BASELINE, variant):
        _, rows, ids, fingerprint = load_split(split, SOURCE/f'{split}_{name}.pkl')
        if fingerprint != report[section]['results'][name]['predictions_sha256']:
            raise ValueError(f'{split} {name} does not match the completed NMS comparison')
        saved.append(rows)
    combined, original_counts = [], []
    for original, candidate in zip(*saved, strict=True):
        original_counts.append(len(original['name']))
        combined.append(merge_frame(original, candidate))
    path = scratch/f'{split}.pkl'
    with path.open('xb') as stream:
        pickle.dump(combined, stream, protocol=pickle.HIGHEST_PROTOCOL)
    return path, ids, original_counts, combined


def nearby_projection_overlap(boxes, depths, original, original_depths):
    """Find potential duplicates among visible old pedestrians at similar depths."""
    if not len(original):
        return np.zeros(len(boxes))
    start = np.maximum(boxes[:, None, :2], original[None, :, :2])
    end = np.minimum(boxes[:, None, 2:], original[None, :, 2:])
    intersection = np.maximum(end-start, 0.).prod(axis=-1)
    area = np.maximum(boxes[:, 2:]-boxes[:, :2], 0.).prod(axis=-1)
    original_area = np.maximum(original[:, 2:]-original[:, :2], 0.).prod(axis=-1)
    union = area[:, None]+original_area[None, :]-intersection
    close = np.abs(depths[:, None]-original_depths[None, :]) <= .75
    iou = np.divide(intersection, union, out=np.zeros_like(intersection), where=(union > 0) & close)
    return iou.max(axis=1)


def metrics(counts):
    score = summary(counts)
    score['f1'] = 2*score['tp']/max(1, 2*score['tp']+score['fp']+score['fn'])
    return score


def filtered_scores(match, keep):
    detections = match[2].copy()
    # At a fixed operating point KITTI uses score only to mask boxes.
    detections[:, -1] = np.where(keep, detections[:, -1], -1.)
    return detections


def counts_for(matcher, match, keep):
    return np.array(matcher(*match[:2], filtered_scores(match, keep), *match[3:], 0., True)[:3])


def prepare_fusion_frame(row, end, policies, evidence):
    names, scores = row['name'], row['score'].astype(np.float64, copy=False)
    keep = np.zeros(len(scores), dtype=bool)
    original_keep = keep[:end]
    for name, policy in policies.items():
        mask = names[:end] == name
        original_keep[mask] = policy_mask(scores[:end][mask], evidence[:end][mask], policy)
    visible_ped = original_keep & (names[:end] == 'Pedestrian')
    depth, boxes = row['location'][:, 2], row['bbox']
    duplicate = nearby_projection_overlap(boxes[end:], depth[end:], boxes[:end][visible_ped], depth[:end][visible_ped])
    return end, keep, scores[end:], evidence[end:], duplicate


def prepare_split(split, report, policies, scratch):
    path, ids, original_counts, combined = make_union(split, report, scratch)
    length = policies['Pedestrian']['length_blend']
    lengths = {name: {policy['length_blend']} for name, policy in policies.items()}
    data, evaluator, _, _ = prepare(split, path, lengths)
    frames = [prepare_fusion_frame(row, end, policies, item[2])
              for item, row, end in zip(data['Pedestrian'][length], combined, original_counts, strict=True)]
    return ids, frames, data, evaluator


def select_additions(frame, rule):
    _, _, raw, evidence, duplicate = frame
    score, min_raw, min_evidence, max_duplicate = rule
    keep = (raw+evidence >= score) & (raw >= min_raw) & (evidence >= min_evidence)
    if max_duplicate is not None:
        keep &= duplicate < max_duplicate
    return keep


def with_additions(frame, additions):
    end, before, *_ = frame
    keep = before.copy()
    keep[end:] = additions
    return keep


def evaluate(split, report, policies, scratch, rules):
    section = 'validation' if split == 'val' else split
    ids, frames, data, evaluator = prepare_split(split, report, policies, scratch)
    matcher = evaluator['compute_statistics_jit']
    length = policies['Pedestrian']['length_blend']
    target = data['Pedestrian'][length]
    baseline = np.zeros(3, dtype=np.int64)
    results = np.zeros((len(rules), 3), dtype=np.int64)
    selected_counts = np.zeros(len(rules), dtype=np.int64)
    for frame, (match, *_) in zip(frames, target, strict=True):
        _, before, *_ = frame
        original = counts_for(matcher, match, before)
        baseline += original
        # Many rules produce the same small mask in a frame.
        masks = {}
        for index, rule in enumerate(rules):
            additions = select_additions(frame, rule)
            if not additions.any():
                continue
            selected_counts[index] += additions.sum()
            key = additions.tobytes()
            if key not in masks:
                masks[key] = counts_for(matcher, match, with_additions(frame, additions))
            results[index] += masks[key]-original
    published = report[section]['results'][BASELINE]['classes']['Pedestrian']['combined_filter']
    if any(published[key] != value for key, value in zip(('tp', 'fp', 'fn'), baseline, strict=True)):
        raise ValueError(f'{split} baseline totals differ from the NMS comparison')
    print(f'[checked] {split}, {len(ids)} frames, {len(rules)} rules', flush=True)
    variants = {rule: {'metrics': metrics(baseline+delta), 'added_boxes_after_filter': int(added)}
                for rule, delta, added in zip(rules, results, selected_counts, strict=True)}
    return {'frames': len(ids), 'new_pedestrian_boxes': sum(len(frame[2]) for frame in frames),
            'baseline': metrics(baseline)}, variants, (ids, frames, data, evaluator)


def describe(rule):
    return dict(zip(RULE_FIELDS, rule, strict=True))


def verify_holdout(context, rules, policies, report):
    ids, frames, data, evaluator = context
    fast = evaluator['compute_statistics_jit']
    trace = traced_matcher()
    trace_match = trace['compute_statistics_jit']
    modes = {'baseline': [frame[1] for frame in frames],
             **{label: [with_additions(frame, select_additions(frame, rule)) for frame in frames]
                for label, rule in rules.items()}}
    counts = {name: {} for name in modes}
    matches = {}
    for mode, masks in modes.items():
        for category in CLASSES:
            length = policies[category]['length_blend']
            entries = data[category][length]
            total = np.zeros(3, dtype=np.int64)
            if category == 'Pedestrian':
                matched = set()
                for frame, (match, *_), keep in zip(ids, entries, masks, strict=True):
                    trace['trace'].clear()
                    detections = filtered_scores(match, keep)
                    total += trace_match(*match[:2], detections, *match[3:], 0., True)[:3]
                    matched.update((frame, target) for status, target, _ in trace['trace'] if status == 'TP')
                if len(matched) != total[0]:
                    raise ValueError('Pedestrian trace disagrees with TP total')
                matches[mode] = matched
            else:
                for (match, *_), keep in zip(entries, masks, strict=True):
                    total += counts_for(fast, match, keep)
            counts[mode][category] = metrics(total)
    for category, metric in counts['baseline'].items():
        published = report['holdout']['results'][BASELINE]['classes'][category]['combined_filter']
        if any(metric[key] != published[key] for key in ('tp', 'fp', 'fn')):
            raise ValueError(f'Holdout baseline could not be reproduced for {category}')
    dense = {(row['frame'], row['target_index']) for row in json.loads(
        (CAMERA/'dense_pedestrian_candidate_trace.json').read_text())['rows']}
    for mode in rules:
        recovered = matches[mode]-matches['baseline']
        lost = matches['baseline']-matches[mode]
        counts[mode]['pedestrian_matching'] = {
            'newly_matched': len(recovered), 'no_longer_matched': len(lost),
            'matched_from_previous_76': len(recovered & dense),
            'recovered_targets': sorted(recovered), 'lost_targets': sorted(lost),
        }
    return counts


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    if args.output.exists():
        parser.error('Specify a new output directory')
    args.output.mkdir()
    report_path = SOURCE/'comparison.json'
    report = json.loads(report_path.read_text())
    policies = report['combined_policies']
    if policies['Pedestrian']['camera_weight'] != 1. or policies['Pedestrian']['threshold'] != .75:
        raise ValueError('Unexpected prior pedestrian policy')
    for split in ('val', 'holdout'):
        if digest(CAMERA/f'{split}.json') != report['inputs_sha256'][f'{split}_camera_cache']:
            raise ValueError(f'{split} camera cache changed during the experiment')

    with TemporaryDirectory(prefix='song-added-pedestrians-') as directory:
        scratch = Path(directory)
        validation, trials, _ = evaluate('val', report, policies, scratch, RULES)
        before = validation['baseline']
        valid = [rule for rule, result in trials.items() if result['metrics']['fp'] <= before['fp']
                 and result['metrics']['fn'] < before['fn']]
        fp_limit = before['fp'] + int(before['fp']*VALIDATION_FP_ALLOWANCE)
        low_fp = [rule for rule, result in trials.items() if result['metrics']['fp'] <= fp_limit
                  and result['metrics']['fn'] < before['fn']]
        optimized = [rule for rule, result in trials.items() if result['metrics']['fn'] < before['fn']
                     and result['metrics']['f1'] > before['f1']]
        key = lambda rule: (trials[rule]['metrics']['f1'], -trials[rule]['metrics']['fp'])
        rules = {'existing_filter_on_additions': (.75, 0., 0., None)}
        if valid:
            rules['no_extra_false_positives'] = max(valid, key=key)
        if low_fp:
            rules['low_extra_false_positives'] = max(low_fp, key=key)
        if optimized:
            rules['best_f1'] = max(optimized, key=key)
        validation['selected'] = {name: {'rule': describe(rule), **trials[rule]} for name, rule in rules.items()}
        validation['low_extra_false_positives_limit'] = fp_limit
        output = {'source_comparison_sha256': digest(report_path), 'nms_variant': report['selected_alternative'],
                  'selection': 'Select additions only using validation. A strict option must lower misses '
                               'with no extra false positives. Also compare the highest-F1 options with '
                               'a 1% validation false-positive allowance and with no allowance constraint.',
                  'validation': validation, 'rule_count': len(trials),
                  'validation_grid': [{'rule': describe(rule), **row} for rule, row in trials.items()]}
        write_report(args.output/'validation.json', output)
        print('[selected]', validation['selected'], flush=True)
        holdout, metrics_by_rule, context = evaluate('holdout', report, policies, scratch, tuple(dict.fromkeys(rules.values())))
        checks = verify_holdout(context, rules, policies, report)
        for mode, rule in rules.items():
            if checks[mode]['Pedestrian'] != metrics_by_rule[rule]['metrics']:
                raise ValueError('Holdout trace did not reproduce the fixed-threshold metrics')
        holdout['modes'] = checks
        holdout['added_boxes_after_filter'] = {name: metrics_by_rule[rule]['added_boxes_after_filter']
                                               for name, rule in rules.items()}
        output['holdout'] = holdout
        output['holdout_reuse'] = 'This KITTI split was previously used in earlier development comparisons.'
        write_report(args.output/'comparison.json', output)
        print(args.output/'comparison.json', flush=True)


if __name__ == '__main__':
    main()
