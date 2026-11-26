#!/usr/bin/env python3
"""Select and verify a cyclist display operating point using fixed KITTI splits."""
import argparse
from itertools import product
import json
from pathlib import Path

import numpy as np

from analyze_three_class_pedestrians import PREDICTIONS
from analyze_vehicle_errors import traced_matcher
from evaluate_camera_lidar_balance import CAMERA, HOLDOUT, operating_point, policy_mask, prepare
from evaluate_three_class_holdout import load_split


MIN_PRECISION = .80


def metrics(data, evaluator, policies, category):
    policy = policies[category]
    return operating_point(data[category][policy['length_blend']], category, policy['camera_weight'],
                           policy['threshold'], evaluator, joint=policies)


def recovered_frames(frames, ids, previous, revised):
    matcher = traced_matcher()
    recovered = []
    for frame, (match, _, evidence, _, names) in zip(ids, frames, strict=True):
        det_data = match[2]
        scores = det_data[:, -1]
        matched = []
        for policies in (previous, revised):
            keep = np.zeros(len(scores), dtype=bool)
            for name, policy in policies.items():
                category = names == name
                keep[category] = policy_mask(scores[category], evidence[category], policy)
            filtered = det_data.copy()
            filtered[:, -1] = np.where(keep, scores, -1.)
            matcher['trace'].clear()
            matcher['compute_statistics_jit'](*match[:2], filtered, *match[3:], 0., True)
            matched.append({index for status, index, _ in matcher['trace'] if status == 'TP'})
        new = sorted(matched[1]-matched[0])
        if new:
            recovered.append({'frame': frame, 'target_indexes': new})
    return recovered


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    if args.output.exists():
        parser.error('Choose a new output file')
    baseline = json.loads((CAMERA/'balance_v2.json').read_text())
    policies = baseline['policies']
    category = 'Cyclist'
    old_policy = policies[category]
    search = [(weight, threshold, lidar) for weight, threshold, lidar in product(
        (.25, .5, .75, 1.), (.65, .70, .75, .80, .85), (.60, .65, .70, .75, .80, 1.01))]
    data, evaluator, val_frames, val_digest = prepare('val', PREDICTIONS, {category: {0.}})
    if val_digest != baseline['val_predictions_sha256']:
        raise ValueError('Validation prediction hash differs from the baseline')
    before = metrics(data, evaluator, policies, category)
    experiments = []
    for weight, threshold, lidar in search:
        trial = {'length_blend': 0., 'camera_weight': weight, 'threshold': threshold, 'lidar_threshold': lidar}
        result = metrics(data, evaluator, {**policies, category: trial}, category)
        experiments.append({'policy': trial, 'metrics': result})
    eligible = [row for row in experiments if row['metrics']['precision'] >= MIN_PRECISION
                and row['metrics']['fn'] < before['fn'] and row['metrics']['f1'] > before['f1']]
    selected = max(eligible, key=lambda row: (row['metrics']['f1'], row['metrics']['recall']),
                   default={'policy': old_policy, 'metrics': before})
    print('[validation selected]', selected, flush=True)
    candidate = {**policies, category: selected['policy']}

    data, evaluator, holdout_frames, holdout_digest = prepare(
        'holdout', HOLDOUT, {name: {rule['length_blend']} for name, rule in policies.items()})
    if holdout_digest != baseline['holdout_predictions_sha256']:
        raise ValueError('Holdout prediction hash differs from the baseline')
    heldout = {}
    for name in policies:
        original = metrics(data, evaluator, policies, name)
        reference = baseline['holdout'][name]['balanced']
        if any(original[key] != reference[key] for key in ('tp', 'fp', 'fn')):
            raise ValueError(f'Cannot reproduce published baseline for {name}')
        heldout[name] = {'previous': original, 'cyclist_recall': metrics(data, evaluator, candidate, name)}
    old, new = heldout[category].values()
    accepted = (new['precision'] >= MIN_PRECISION and new['fn'] < old['fn'] and new['f1'] > old['f1']
                and all(heldout[name]['previous'] == heldout[name]['cyclist_recall']
                        for name in policies if name != category))
    _, _, ids, _ = load_split('holdout', HOLDOUT)
    examples = recovered_frames(data[category][0.], ids, policies, candidate)
    report = {'val_frames': val_frames, 'holdout_frames': holdout_frames,
              'val_predictions_sha256': val_digest, 'holdout_predictions_sha256': holdout_digest,
              'precision_floor': MIN_PRECISION, 'tested_policies': len(experiments), 'policies': candidate,
              'validation': {'previous': before, 'cyclist_recall': selected['metrics']},
              'holdout': heldout, 'recovered_examples': examples,
              'accepted_for_demo': accepted, 'grid': experiments}
    with args.output.open('x', encoding='utf-8') as output:
        json.dump(report, output, indent=2, allow_nan=False)
        output.write('\n')


if __name__ == '__main__':
    main()
