#!/usr/bin/env python3
"""Measure cyclist evidence as a veto on extra pedestrian admissions."""
import argparse
import json
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np

from analyze_vehicle_errors import traced_matcher
from audit_perception_precision import YOLO_MIN, image_box_ious
from audit_remaining_pedestrian_misses import MODE, SCORE_REPORT, trace_frame
from evaluate_added_pedestrians import CAMERA, SOURCE, metrics, prepare_split
from evaluate_pedestrian_score_margin import RULE_FIELDS, relaxed_candidates, score_gate_inputs
from evaluate_three_class_holdout import load_split
from evaluate_three_class_nms import CLASSES, digest, write_report


MARGIN_REPORT = SCORE_REPORT.with_name('score_margin.json')
CYCLIST = CLASSES.index('Cyclist')
CYCLIST_IOU_MIN = .50
MODES = ('no_extra_fp', 'uniform_half_tenth')


def cyclist_support(boxes, detections):
    cyclists = [item for item in detections if item['category'] == CYCLIST and item['score'] >= YOLO_MIN]
    reference = np.asarray([item['bbox'] for item in cyclists]).reshape(-1, 4)
    scores = np.asarray([item['score'] for item in cyclists])
    iou = image_box_ious(boxes, reference)
    return np.where(iou >= CYCLIST_IOU_MIN, iou*scores, 0.).max(axis=1, initial=0.)


def evaluate(split, comparison, margin, scores, scratch):
    section = 'validation' if split == 'val' else split
    reference = margin[section]
    rules = {name: tuple(reference['rules'][name]['rule'][field] for field in RULE_FIELDS) for name in MODES}
    policies = comparison['combined_policies']
    ped = policies['Pedestrian']
    threshold = scores[section]['modes'][MODE]['rule']['fused_score_min']
    ids, frames, data, _ = prepare_split(split, comparison, policies, scratch)
    _, predictions, _, _ = load_split(split, scratch/f'{split}.pkl')
    cameras = json.loads((CAMERA/f'{split}.json').read_text())['frames']
    tracer = traced_matcher()
    baseline_counts = np.zeros(3, dtype=np.int64)
    totals = {name: np.zeros((2, 3), dtype=np.int64) for name in MODES}
    admission_counts = dict.fromkeys(MODES, 0)
    changes = {name: {'lost_matches': [], 'gained_matches': [], 'removed_false_positives': [],
                      'new_false_positives': [], 'vetoed_boxes': []} for name in MODES}
    for frame_id, frame, prediction, (match, _, evidence, _, names) in zip(
            ids, frames, predictions, data['Pedestrian'][ped['length_blend']], strict=True):
        before, gap, origins, allowed = score_gate_inputs(frame, match[2][:, -1], evidence, names, ped, threshold)
        baseline_values, _ = trace_frame(tracer, match, before)
        baseline_counts += baseline_values
        depth = prediction['location'][:, 2]
        proposals = {name: relaxed_candidates(gap, depth, evidence, origins, allowed, rule)
                     for name, rule in rules.items()}
        indexes = np.flatnonzero(np.logical_or.reduce(tuple(proposals.values())))
        if not len(indexes):
            for total in totals.values():
                total += baseline_values
            continue
        cyclist = np.zeros(len(names))
        cyclist[indexes] = cyclist_support(prediction['bbox'][indexes], cameras[frame_id])
        conflicts = cyclist > evidence
        for name, candidates in proposals.items():
            admission_counts[name] += int(candidates.sum())
            veto = candidates & conflicts
            prior, targets_before = trace_frame(tracer, match, before | candidates)
            fp_before = {index for status, _, index in tracer['trace'] if status == 'FP'}
            revised, targets_after = trace_frame(tracer, match, before | (candidates & ~veto))
            fp_after = {index for status, _, index in tracer['trace'] if status == 'FP'}
            totals[name] += np.array([prior, revised])
            tp_before = {target for target, (status, _) in targets_before.items() if status == 'TP'}
            tp_after = {target for target, (status, _) in targets_after.items() if status == 'TP'}
            change = changes[name]
            for key, values in (
                ('lost_matches', tp_before-tp_after), ('gained_matches', tp_after-tp_before),
                ('removed_false_positives', fp_before-fp_after), ('new_false_positives', fp_after-fp_before),
            ):
                change[key].extend((frame_id, index) for index in sorted(values))
            for index in np.flatnonzero(veto):
                change['vetoed_boxes'].append({
                    'frame': frame_id, 'prediction_index': int(index), 'source': origins[index],
                    'lidar_score': float(match[2][index, -1]), 'predicted_depth_m': float(depth[index]),
                    'pedestrian_camera_support': float(evidence[index]), 'cyclist_camera_support': float(cyclist[index]),
                })
    if len(ids) != reference['frames'] or metrics(baseline_counts) != reference['current']['metrics']:
        raise ValueError(f'{split} failed to reproduce the original score gate')
    results = {}
    for name, (prior, revised) in totals.items():
        saved = reference['rules'][name]
        if metrics(prior) != saved['metrics'] or admission_counts[name] != saved['admitted_boxes']:
            raise ValueError(f'{split} failed to reproduce the published {name} case')
        results[name] = {'before': metrics(prior), 'after': metrics(revised),
                         'admitted_before': admission_counts[name], **changes[name]}
    return {'frames': len(ids), 'rules': results}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    if args.output.exists():
        parser.error('Specify a new output file')
    path = SOURCE/'comparison.json'
    comparison, margin, scores = (json.loads(source.read_text()) for source in (path, MARGIN_REPORT, SCORE_REPORT))
    if margin['nms_comparison_sha256'] != digest(path) or margin['point_filter_sha256'] != digest(SCORE_REPORT):
        raise ValueError('Score margin report does not match the saved comparisons')
    for split in ('val', 'holdout'):
        if digest(CAMERA/f'{split}.json') != comparison['inputs_sha256'][f'{split}_camera_cache']:
            raise ValueError(f'Camera cache changed for {split}')
    report = {'score_margin_sha256': digest(MARGIN_REPORT), 'cyclist_iou_min': CYCLIST_IOU_MIN,
              'camera_score_min': YOLO_MIN,
              'method': 'Apply only to pedestrians newly admitted by a score relaxation. Veto a candidate '
                        'if a cyclist camera box at 2D IoU >= 0.50 has confidence times IoU greater than '
                        'the best existing pedestrian camera support. No class reassignment. The rule was '
                        'motivated by a previously reviewed holdout case and is exploratory.'}
    with TemporaryDirectory(prefix='song-pedestrian-cyclist-conflicts-') as temp:
        for split, name in (('val', 'validation'), ('holdout', 'holdout')):
            result = evaluate(split, comparison, margin, scores, Path(temp))
            report[name] = result
            print(f'[{name}]', {key: (row['before']['fp'], row['before']['fn'],
                                     row['after']['fp'], row['after']['fn'], len(row['vetoed_boxes']))
                                for key, row in result['rules'].items()}, flush=True)
    write_report(args.output, report)


if __name__ == '__main__':
    main()
