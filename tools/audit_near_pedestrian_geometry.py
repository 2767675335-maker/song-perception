#!/usr/bin/env python3
"""Measure the geometry errors of near-range KITTI pedestrian candidates."""
import argparse
from collections import Counter, defaultdict
import json
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np

from analyze_localization import center, substitute
from analyze_three_class_pedestrians import DATA, camera_boxes, training_dimensions
from analyze_vehicle_errors import traced_matcher
from analyze_vehicle_results import functions
from audit_added_pedestrian_localization import evaluate_frame, probe, replace_axis
from audit_remaining_pedestrian_misses import MODE, SCORE_REPORT
from evaluate_added_pedestrians import CAMERA, SOURCE, prepare_split, select_additions, with_additions
from evaluate_three_class_holdout import load_split, resize_pedestrians
from evaluate_three_class_nms import digest, write_report
from visualize_predictions import module


RESIDUAL = SCORE_REPORT.with_name('residual_misses.json')
MAX_DEPTH_M = 20.
MAX_CENTER_ERROR_M = 1.
PARTS = ('center', 'size', 'yaw', 'lateral_center', 'vertical_center', 'depth', 'height', 'width', 'length')


def geometry_edits(pred, label):
    edits = {part: substitute(pred, label, part) for part in PARTS[:3]}
    for axis, name in enumerate(PARTS[3:6]):
        edits[name] = replace_axis(pred, label, axis)
    for axis, name in enumerate(PARTS[6:]):
        box = pred.copy()
        box[axis] = label[axis]
        box[4] = center(pred)[1] + box[0]/2
        edits[name] = box
    return edits


def audit_split(split, residual, score_report, comparison, scratch):
    section = 'validation' if split == 'val' else split
    selected = defaultdict(list)
    for row in residual[section]['rows']:
        if row['reason'] == 'partial_overlap' and row['distance_m'] < MAX_DEPTH_M:
            selected[row['frame']].append(row)
    policies = comparison['combined_policies']
    length = policies['Pedestrian']['length_blend']
    ids, frames, data, _ = prepare_split(split, comparison, policies, scratch)
    infos, predictions, _, _ = load_split(split, scratch/f'{split}.pkl')
    dimensions = training_dimensions(ids)
    score = score_report[section]['modes'][MODE]['rule']['fused_score_min']
    rule = (score, 0., 0., .50)
    clean = functions()['clean_data']
    tracer = traced_matcher()
    rows = []
    for frame_id, frame, info, prediction, (match, *_) in zip(
            ids, frames, infos, predictions, data['Pedestrian'][length], strict=True):
        if frame_id not in selected:
            continue
        keep = with_additions(frame, select_additions(frame, rule))
        counts, true_positives, _ = evaluate_frame(tracer, match, keep)
        used = set(true_positives.values())
        misses = {target for status, target, _ in tracer['trace'] if status == 'FN'}
        gt = camera_boxes(info['annos'])
        dt = camera_boxes(resize_pedestrians(prediction, info, dimensions, (0., 0., length)))
        calib = module.Calibration(str(DATA/'training/calib'/f'{frame_id}.txt'))
        matrix, _, _, ignored_gt, ignored_dt, *_, threshold = match
        labels = np.flatnonzero(ignored_gt == 0)
        candidates = np.flatnonzero((ignored_dt == 0) & (dt['name'] == 'Pedestrian'))
        for row in selected[frame_id]:
            target = row['target_index']
            if target not in misses or not len(candidates):
                raise ValueError(f'Replay failed to reproduce residual miss {frame_id}/{target}')
            index = int(candidates[matrix[candidates, target].argmax()])
            best = float(matrix[index, target])
            if not np.isclose(best, row['best_eligible_3d_iou_before_filter'], atol=1e-8, rtol=0.):
                raise ValueError(f'Candidate IoU differs for {frame_id}/{target}')
            pred, label = dt['boxes'][index], gt['boxes'][target]
            delta = center(pred)-center(label)
            record = {'frame': frame_id, 'target_index': target, 'prediction_index': index,
                      'distance_m': row['distance_m'], 'occlusion': row['occlusion'],
                      'label_points': row['label_points'], 'kept_by_filter': bool(keep[index]),
                      'original_3d_iou': best}
            reverse_ious = matrix[index, labels]
            if index in used:
                record['excluded'] = 'candidate_assigned_to_other_pedestrian'
            elif best != reverse_ious.max() or np.count_nonzero(reverse_ious == best) != 1:
                record['excluded'] = 'candidate_does_not_uniquely_prefer_target'
            elif np.linalg.norm(delta) > MAX_CENTER_ERROR_M:
                record['excluded'] = 'center_error_above_one_meter'
            else:
                # Include the candidate to isolate its geometry even when the filter removed it.
                trial_keep = keep.copy()
                trial_keep[index] = True
                _, unedited, _ = evaluate_frame(tracer, match, trial_keep)
                if target in unedited:
                    raise ValueError(f'Unexpected match without geometry editing in {frame_id}/{target}')
                edits = geometry_edits(pred, label)
                probes = {part: probe(tracer, clean, match, trial_keep, index, target, gt, dt, corrected, calib,
                                      info['image']['image_shape']) for part, corrected in edits.items()}
                for item in probes.values():
                    item['tp_fp_fn_delta_vs_current_output'] = [
                        after-before for after, before in zip(item.pop('counts'), counts, strict=True)]
                record.update(
                    center_error_m=float(np.linalg.norm(delta)), signed_center_error_xyz_m=delta.tolist(),
                    signed_size_error_hwl_m=(pred[:3]-label[:3]).tolist(),
                    yaw_axis_error_deg=float(np.degrees(abs((pred[6]-label[6]+np.pi/2) % np.pi-np.pi/2))),
                    substitutions=probes,
                )
            rows.append(record)
    if (len(rows) != sum(map(len, selected.values())) or len(ids) != residual[section]['frames']
            or len({(row['frame'], row['target_index']) for row in rows}) != len(rows)):
        raise ValueError('The replay did not cover every selected target exactly once')
    return {'frames': len(ids), 'summary': summarize(rows), 'rows': rows}


def summarize(rows):
    paired = [row for row in rows if 'substitutions' in row]
    return {
        'selected_misses': len(rows), 'paired_misses': len(paired),
        'excluded': dict(Counter(row['excluded'] for row in rows if 'excluded' in row)),
        'pairs_already_kept': sum(row['kept_by_filter'] for row in paired),
        'median_absolute_center_error_xyz_m': np.median(
            [np.abs(row['signed_center_error_xyz_m']) for row in paired], axis=0).tolist() if paired else [],
        'median_absolute_size_error_hwl_m': np.median(
            [np.abs(row['signed_size_error_hwl_m']) for row in paired], axis=0).tolist() if paired else [],
        'median_yaw_axis_error_deg': float(np.median([row['yaw_axis_error_deg'] for row in paired])) if paired else None,
        'pair_iou_above_0.50': {part: sum(row['substitutions'][part]['pair_3d_iou'] > .50 for row in paired)
                                for part in PARTS},
        'target_matched_by_edited_box': {part: sum(row['substitutions'][part]['target_matched_by_edited_box']
                                                  for row in paired) for part in PARTS},
        'target_matched_by_already_kept_edited_box': {
            part: sum(row['kept_by_filter'] and row['substitutions'][part]['target_matched_by_edited_box']
                      for row in paired) for part in PARTS},
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    if args.output.exists():
        parser.error('Specify a new output file')
    comparison_path = SOURCE/'comparison.json'
    source_hashes = {'nms_comparison_sha256': digest(comparison_path), 'point_filter_sha256': digest(SCORE_REPORT)}
    residual = json.loads(RESIDUAL.read_text())
    if residual['mode'] != MODE or any(residual[key] != value for key, value in source_hashes.items()):
        raise ValueError('Residual audit does not use these saved predictions')
    comparison = json.loads(comparison_path.read_text())
    score_report = json.loads(SCORE_REPORT.read_text())
    report = {**source_hashes, 'residual_sha256': digest(RESIDUAL), 'mode': MODE,
              'depth_lt_m': MAX_DEPTH_M, 'max_center_error_m': MAX_CENTER_ERROR_M,
              'method': 'Select partial-overlap misses. Pair to the best evaluable pedestrian box. Require '
                        'reciprocal best eligible target, a center gap of at most 1 m, and a box that did not '
                        'already match a target. Include the candidate when probing and replace one geometry '
                        'component at a time with its annotation, reproject, and rerun KITTI matching. These '
                        'per-pair probes may overlap and do not estimate a deployable gain.'}
    with TemporaryDirectory(prefix='song-near-pedestrian-geometry-') as temporary:
        for split, section in (('val', 'validation'), ('holdout', 'holdout')):
            if digest(CAMERA/f'{split}.json') != comparison['inputs_sha256'][f'{split}_camera_cache']:
                raise ValueError(f'Camera cache changed for {split}')
            report[section] = audit_split(split, residual, score_report, comparison, Path(temporary))
            print(f'[{section}]', report[section]['summary'], flush=True)
    write_report(args.output, report)


if __name__ == '__main__':
    main()
