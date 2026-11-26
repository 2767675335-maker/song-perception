#!/usr/bin/env python3
"""Audit qualified pedestrian boxes rejected by the KITTI fusion filters."""
import argparse
from collections import Counter, defaultdict
import json
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np

from analyze_vehicle_errors import traced_matcher
from audit_remaining_pedestrian_misses import MODE, SCORE_REPORT, trace_frame
from evaluate_added_pedestrians import CAMERA, SOURCE, metrics, prepare_split, select_additions, with_additions
from evaluate_three_class_nms import digest, write_report


RESIDUAL = SCORE_REPORT.with_name('residual_misses.json')
DUPLICATE_MAX = .50


def candidate_row(index, end, iou, score, weight, evidence, threshold, duplicate, passing):
    fused = score + weight*evidence
    return {
        'index': int(index), 'source': 'original' if index < end else 'added', 'iou_3d': float(iou),
        'lidar_score': float(score), 'camera_support': float(evidence), 'fused_score': float(fused),
        'score_threshold': threshold, 'score_gap': float(max(0., threshold-fused)),
        'duplicate_projection_iou': None if duplicate is None else float(duplicate),
        'failed_score': not passing, 'failed_duplicate': bool(duplicate is not None and duplicate >= DUPLICATE_MAX),
    }


def blockers(rows):
    if all(row['failed_score'] for row in rows):
        return ('all_fail_both' if all(row['failed_duplicate'] for row in rows) else 'all_fail_score')
    if all(row['failed_duplicate'] for row in rows):
        return 'all_fail_duplicate'
    return 'different_candidates_fail_different_gates'


def audit_split(split, comparison, score_report, residual, scratch):
    section = 'validation' if split == 'val' else split
    reference = score_report[section]['modes'][MODE]
    score_rule = reference['rule']
    if score_rule['box_points_min'] or score_rule['vertical_span_fraction_min']:
        raise ValueError('Expected the score-only operating point')
    new_threshold = score_rule['fused_score_min']
    policies = comparison['combined_policies']
    ped_policy = policies['Pedestrian']
    if 'lidar_threshold' in ped_policy:
        raise ValueError('Expected the original pedestrian rule to use one fused threshold')
    ids, frames, data, _ = prepare_split(split, comparison, policies, scratch)
    if len(ids) != residual[section]['frames'] or len(ids) != score_report[section]['frames']:
        raise ValueError(f'{split} frame counts differ from prior reports')
    targets = defaultdict(dict)
    for row in residual[section]['rows']:
        if row['reason'] == 'filtered_candidate':
            target = row['target_index']
            if target in targets[row['frame']]:
                raise ValueError('Duplicate target in residual report')
            targets[row['frame']][target] = row
    tracer = traced_matcher()
    totals = defaultdict(lambda: np.zeros(3, dtype=np.int64))
    rows, additions = [], 0
    for frame_id, frame, (match, _, evidence, _, names) in zip(
            ids, frames, data['Pedestrian'][ped_policy['length_blend']], strict=True):
        end, before, _, camera_support, duplicate = frame
        score_pass = select_additions(frame, (new_threshold, 0., 0., None))
        duplicate_pass = duplicate < DUPLICATE_MAX
        keep = with_additions(frame, score_pass & duplicate_pass)
        additions += int(keep[end:].sum())
        original_ped = names[:end] == 'Pedestrian'
        ignore_score = with_additions(frame, duplicate_pass)
        ignore_score[:end] |= original_ped
        masks = {
            'current': keep,
            'without_duplicate_gate': with_additions(frame, score_pass),
            'without_fused_score_gates': ignore_score,
            'without_both_gates': keep | (names == 'Pedestrian'),
        }
        traced = {}
        for mode, mask in masks.items():
            counts, traced[mode] = trace_frame(tracer, match, mask)
            totals[mode] += counts
        overlap, _, det, ignored_gt, ignored_dt, _, _, iou_threshold = match
        for target, original in targets.get(frame_id, {}).items():
            if ignored_gt[target] != 0 or traced['current'].get(target, ('', -1))[0] != 'FN':
                raise ValueError(f'Expected a missed evaluable pedestrian {frame_id}/{target}')
            candidates = np.flatnonzero((names == 'Pedestrian') & (ignored_dt == 0)
                                        & (overlap[:, target] > iou_threshold))
            if not len(candidates) or keep[candidates].any() or not np.isclose(
                    overlap[candidates, target].max(), original['best_eligible_3d_iou_before_filter'],
                    rtol=0., atol=1e-8):
                raise ValueError(f'Cannot reproduce eligible candidates for {frame_id}/{target}')
            details = []
            for index in candidates:
                is_old = index < end
                new_index = index-end
                if not is_old and evidence[index] != camera_support[new_index]:
                    raise ValueError('Camera evidence differs between traces')
                details.append(candidate_row(
                    index, end, overlap[index, target], det[index, -1],
                    ped_policy['camera_weight'] if is_old else 1., evidence[index],
                    ped_policy['threshold'] if is_old else new_threshold,
                    None if is_old else duplicate[new_index],
                    before[index] if is_old else score_pass[new_index],
                ))
            rows.append({
                'frame': frame_id, 'target_index': target, 'distance_m': original['distance_m'],
                'occlusion': original['occlusion'], 'reason': blockers(details),
                'best_yolo_2d_iou_to_label': original['best_yolo_2d_iou'],
                'any_candidate_camera_support': any(candidate['camera_support'] > 0 for candidate in details),
                'matched_when_relaxed': {name: state.get(target, ('', -1))[0] == 'TP'
                                         for name, state in traced.items() if name != 'current'},
                'candidates': details,
            })
    expected = residual[section]['summary']['all']['all']['filtered_candidate']
    if (metrics(totals['current']) != reference['metrics'] or additions != reference['added_boxes']
            or len(rows) != expected):
        raise ValueError(f'{split} could not reproduce the published reference')
    return {
        'frames': len(ids), 'filtered_targets': len(rows),
        'reason_counts': dict(Counter(row['reason'] for row in rows)),
        'targets_without_any_camera_support_to_qualified_candidate': sum(
            not row['any_candidate_camera_support'] for row in rows),
        'targets_with_yolo_label_iou_at_least_0.50': sum(row['best_yolo_2d_iou_to_label'] >= .50 for row in rows),
        'targets_with_only_original_candidates': sum(all(item['source'] == 'original' for item in row['candidates'])
                                                       for row in rows),
        'targets_recovered_in_ablations': {name: sum(row['matched_when_relaxed'][name] for row in rows)
                                          for name in masks if name != 'current'},
        'metrics': {name: metrics(value) for name, value in totals.items()},
        'targets': rows,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    if args.output.exists():
        parser.error('Specify a new output file')
    path = SOURCE/'comparison.json'
    comparison = json.loads(path.read_text())
    score_report = json.loads(SCORE_REPORT.read_text())
    residual = json.loads(RESIDUAL.read_text())
    hashes = {'nms_comparison_sha256': digest(path), 'point_filter_sha256': digest(SCORE_REPORT)}
    if residual['mode'] != MODE or any(residual[key] != value for key, value in hashes.items()):
        raise ValueError('Input reports disagree on the prediction set')
    result = {**hashes, 'residual_sha256': digest(RESIDUAL), 'mode': MODE,
              'method': 'Trace every eligible candidate above 0.50 3D IoU for the filtered misses. '
                        'Use cached YOLO weighted projection IoU, original score masks, and the existing '
                        'depth-aware duplicate gate on added boxes. Diagnostic ablations admit all pedestrian '
                        'boxes across the whole split except for any gate retained. Duplicate scores always '
                        'refer to the originally selected boxes and are not recomputed as scores are relaxed. '
                        'Use KITTI Moderate and run matching for each ablation.'}
    with TemporaryDirectory(prefix='song-filtered-pedestrians-') as temp:
        for split, section in (('val', 'validation'), ('holdout', 'holdout')):
            if digest(CAMERA/f'{split}.json') != comparison['inputs_sha256'][f'{split}_camera_cache']:
                raise ValueError(f'Camera cache changed for {split}')
            result[section] = audit_split(split, comparison, score_report, residual, Path(temp))
            print(f'[{section}]', {k: v for k, v in result[section].items() if k != 'targets'}, flush=True)
    write_report(args.output, result)


if __name__ == '__main__':
    main()
