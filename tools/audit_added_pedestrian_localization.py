#!/usr/bin/env python3
"""Trace the geometry and assignment of added pedestrian false positives."""
import argparse
from collections import Counter, defaultdict
import json
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np

from analyze_localization import center, substitute
from analyze_pedestrian_point_support import box_membership, fov_points
from analyze_three_class_pedestrians import DATA, camera_boxes, training_dimensions
from analyze_vehicle_errors import traced_matcher
from analyze_vehicle_results import functions, overlaps
from build_pedestrian_nms_review import DEFAULT, RESULT
from build_perception_demo import REPORTS
from evaluate_added_pedestrians import CAMERA, RULE_FIELDS, SOURCE, filtered_scores, prepare_split
from evaluate_added_pedestrians import select_additions, with_additions
from evaluate_three_class_holdout import load_split, resize_pedestrians
from evaluate_three_class_nms import PED, digest, write_report
from visualize_predictions import module


CASES = REPORTS/'pedestrian_nms_review/cases.json'
LOCALIZATION_MIN_IOU = .10


def best_index(values, indexes):
    return int(indexes[values[indexes].argmax()]) if len(indexes) else None


def image_ious(box, others):
    start = np.maximum(box[:2], others[:, :2])
    stop = np.minimum(box[2:], others[:, 2:])
    intersection = np.maximum(stop-start, 0.).prod(axis=1)
    union = np.maximum(box[2:]-box[:2], 0.).prod() + np.maximum(
        others[:, 2:]-others[:, :2], 0.).prod(axis=1) - intersection
    return np.divide(intersection, union, out=np.zeros_like(intersection, dtype=float), where=union > 0.)


def evaluate_frame(tracer, match, keep):
    tracer['trace'].clear()
    counts = tracer['compute_statistics_jit'](*match[:2], filtered_scores(match, keep), *match[3:], 0., True)[:3]
    matches = {target: row for status, target, row in tracer['trace'] if status == 'TP'}
    false_positives = {row for status, _, row in tracer['trace'] if status == 'FP'}
    return counts, matches, false_positives


def replace_axis(prediction, label, axis):
    changed = prediction.copy()
    changed[axis + 3] += center(label)[axis]-center(prediction)[axis]
    return changed


def probe(tracer, clean, match, keep, index, target, gt, dt, corrected, calib, image_shape):
    from pcdet.utils.box_utils import boxes3d_kitti_camera_to_imageboxes

    matrix, gt_data, dt_data, ignored_gt, _, dc, metric, threshold = match
    row = overlaps({'name': dt['name'][index:index+1], 'boxes': corrected[None, :]}, gt)[0]
    updated = matrix.copy()
    updated[index] = row
    projected = boxes3d_kitti_camera_to_imageboxes(
        corrected[None, [3, 4, 5, 2, 0, 1, 6]], calib, image_shape)
    projected_boxes = dt['bbox'].copy()
    projected_boxes[index] = projected[0]
    _, _, ignored_dt, _ = clean(gt, {**dt, 'bbox': projected_boxes}, PED, 1)
    dt_data = dt_data.copy()
    dt_data[index, :4] = projected[0]
    changed = (updated, gt_data, dt_data, ignored_gt, np.asarray(ignored_dt), dc, metric, threshold)
    counts, matches, false = evaluate_frame(tracer, changed, keep)
    return {'pair_3d_iou': float(row[target]), 'counts': list(counts),
            'target_matched_by_edited_box': matches.get(target) == index,
            'edited_box_still_false_positive': index in false}


def localization(info, gt, dt, raw, row, index, target, original_tp, revised_tp, revised_counts, points,
                 tracer, clean, match, keep):
    pred, label = dt['boxes'][index], gt['boxes'][target]
    frame = row['frame']
    calib = module.Calibration(str(DATA/'training/calib'/f'{frame}.txt'))
    gt_lidar = info['annos']['gt_boxes_lidar'][info['annos']['index'][target]]
    keep_gt = box_membership(points, gt_lidar)
    keep_pred = box_membership(points, dt['boxes_lidar'][index])
    counts = int(keep_gt.sum()), int(keep_pred.sum()), int(np.count_nonzero(keep_gt & keep_pred))
    if counts[0] != info['annos']['num_points_in_gt'][target]:
        raise ValueError(f'Recounted KITTI points differ for {frame}/{target}')
    corrected = {key: substitute(pred, label, key) for key in ('center', 'size', 'yaw')}
    corrected.update({name: replace_axis(pred, label, axis)
                      for axis, name in enumerate(('lateral_center', 'vertical_center', 'depth'))})
    for axis, name in enumerate(('height', 'width', 'length')):
        size_only = pred.copy()
        size_only[axis] = label[axis]
        size_only[4] = center(pred)[1] + size_only[0]/2
        corrected[name] = size_only
    corrected['raw_box'] = raw
    probes = {name: probe(tracer, clean, match, keep, index, target, gt, dt, box, calib,
                          info['image']['image_shape']) for name, box in corrected.items()}
    for item in probes.values():
        item['tp_fp_fn_delta'] = [after-before for after, before in zip(item.pop('counts'), revised_counts, strict=True)]
    def other_match(detections):
        other = detections.get(target)
        if other is None:
            return None
        predicted = dt['boxes'][other]
        return {'prediction_index': other, 'pair_3d_iou': float(match[0][other, target]),
                'projection_iou_with_false_positive': float(image_ious(dt['bbox'][index], dt['bbox'][other:other+1])[0]),
                'signed_depth_difference_m': float(pred[5]-predicted[5])}

    return {'target_index': target, 'target_camera_depth_m': float(label[5]),
            'signed_center_error_xyz_m': (center(pred)-center(label)).tolist(),
            'predicted_dimensions_hwl_m': pred[:3].tolist(), 'raw_length_m': float(raw[2]),
            'label_dimensions_hwl_m': label[:3].tolist(),
            'yaw_axis_error_deg': float(np.degrees(abs((pred[6]-label[6]+np.pi/2) % np.pi-np.pi/2))),
            'fov_lidar_points': dict(zip(('label', 'prediction', 'shared'), counts, strict=True)),
            'baseline_match': other_match(original_tp), 'revised_match': other_match(revised_tp),
            'single_component_probes': probes}


def audit(cases, comparison, results, scratch):
    policies = comparison['combined_policies']
    ids, inputs, data, _ = prepare_split('holdout', comparison, policies, scratch)
    infos, union, _, _ = load_split('holdout', scratch/'holdout.pkl')
    length = policies['Pedestrian']['length_blend']
    entries = data['Pedestrian'][length]
    dimensions = training_dimensions(ids)
    clean = functions()['clean_data']
    trace = traced_matcher()
    rule = tuple(results['validation']['selected'][DEFAULT]['rule'][key] for key in RULE_FIELDS)
    by_frame = defaultdict(list)
    for row in cases['cases'][DEFAULT]:
        if row['kind'] == 'false_positive':
            by_frame[row['frame']].append(row)
    rows = []
    for frame, info, prediction, inp, (match, *_rest) in zip(ids, infos, union, inputs, entries, strict=True):
        if frame not in by_frame:
            continue
        end, baseline, *_ = inp
        keep = with_additions(inp, select_additions(inp, rule))
        _, baseline_tp, baseline_fp = evaluate_frame(trace, match, baseline)
        revised_counts, revised_tp, revised_fp = evaluate_frame(trace, match, keep)
        expected = {row['prediction_index'] for row in by_frame[frame]}
        if expected != revised_fp-baseline_fp:
            raise ValueError(f'Saved false positives differ from the replay for {frame}')
        gt = camera_boxes(info['annos'])
        raw = camera_boxes(prediction)['boxes']
        dt = camera_boxes(resize_pedestrians(prediction, info, dimensions, (0., 0., length)))
        points = fov_points(frame, info['image']['image_shape'])
        eligible = np.flatnonzero(match[3] == 0)
        any_pedestrian = np.flatnonzero(np.isin(gt['name'], ['Pedestrian', 'Person_sitting']))
        for saved in by_frame[frame]:
            index = saved['prediction_index']
            if index < end or dt['name'][index] != 'Pedestrian':
                raise ValueError(f'Unexpected origin of the new false positive in {frame}')
            np.testing.assert_allclose(dt['bbox'][index], saved['focus_box'], atol=1e-6, rtol=0.)
            values = match[0][index]
            target = best_index(values, eligible)
            best = float(values[target]) if target is not None else 0.
            np.testing.assert_allclose(best, saved['best_3d_iou'], atol=1e-8, rtol=0.)
            projected = image_ious(dt['bbox'][index], gt['bbox'])
            near_2d = best_index(projected, any_pedestrian)
            nearby_label = None
            if near_2d is not None and projected[near_2d] > 0.:
                nearby_label = {'target_index': near_2d, 'class': str(gt['name'][near_2d]),
                                'kitti_moderate_eligible': bool(match[3][near_2d] == 0),
                                'image_iou': float(projected[near_2d]), 'pair_3d_iou': float(values[near_2d])}
            record = {'frame': frame, 'prediction_index': index, 'best_eligible_3d_iou': best,
                      'predicted_depth_m': float(dt['boxes'][index, 5]), 'nearest_pedestrian_label_in_image': nearby_label,
                      'predicted_box_fov_lidar_points': int(box_membership(points, dt['boxes_lidar'][index]).sum())}
            if best > LOCALIZATION_MIN_IOU:
                record['localization'] = localization(info, gt, dt, raw[index], record, index, target, baseline_tp,
                                                      revised_tp, revised_counts, points, trace, clean, match, keep)
            rows.append(record)
    if len(rows) != cases['counts'][DEFAULT]['false_positive']:
        raise ValueError('Failed to reproduce all false positives')
    return rows


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    if args.output.exists():
        parser.error('Specify a new output file')
    comparison_path = SOURCE/'comparison.json'
    comparison = json.loads(comparison_path.read_text())
    results = json.loads(RESULT.read_text())
    cases = json.loads(CASES.read_text())
    if (results['source_comparison_sha256'] != digest(comparison_path) or cases['input_sha256'] != digest(RESULT)
            or comparison['inputs_sha256']['holdout_camera_cache'] != digest(CAMERA/'holdout.json')):
        raise ValueError('The review, comparison and camera cache do not agree')
    with TemporaryDirectory(prefix='song-pedestrian-localization-') as directory:
        rows = audit(cases, comparison, results, Path(directory))
    close = [row['localization'] for row in rows if .46 <= row['best_eligible_3d_iou'] <= .50]
    passed, net_tp = Counter(), Counter()
    for entry in close:
        for name, probe_result in entry['single_component_probes'].items():
            if name == 'raw_box':
                continue
            passed[name] += probe_result['pair_3d_iou'] > .50
            net_tp[name] += probe_result['tp_fp_fn_delta'][0]
    result = {'mode': DEFAULT, 'input_sha256': {'review': digest(CASES), 'filter_comparison': digest(RESULT)},
              'audited_false_positives': len(rows), 'close_to_match_threshold': len(close),
              'close_targets_already_matched_in_baseline': sum(row['baseline_match'] is not None for row in close),
              'close_targets_already_matched_in_revised_mode': sum(row['revised_match'] is not None for row in close),
              'close_pair_ious_above_0.50_after_label_substitution': passed,
              'close_total_tp_delta_after_each_single_box_edit': net_tp,
              'close_raw_box_total_tp_delta': sum(
                  row['single_component_probes']['raw_box']['tp_fp_fn_delta'][0] for row in close),
              'method': 'Pair to the highest eligible 3D IoU above 0.10. Reproject each diagnostic label substitution, '
                        'recalculate KITTI Moderate ignore flags, and rerun the original frame assignment one box '
                        'at a time. Also compare the original model box without the length prior. '
                        'Label substitutions are diagnostics and do not run on unseen data.',
              'cases': rows}
    write_report(args.output, result)
    print(json.dumps({k: v for k, v in result.items() if k not in ('cases', 'input_sha256', 'method')}, indent=2))


if __name__ == '__main__':
    main()
