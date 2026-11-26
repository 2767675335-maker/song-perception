#!/usr/bin/env python3
"""Trace residual KITTI misses in the current combined camera and LiDAR mode."""
import argparse
from collections import Counter
import json
from pathlib import Path

import numpy as np

from analyze_localization import center, iou as box_iou, substitute
from analyze_three_class_pedestrians import camera_boxes, training_dimensions
from analyze_vehicle_errors import traced_matcher
from analyze_vehicle_results import functions, overlaps
from audit_perception_precision import camera_overlap
from evaluate_camera_lidar_balance import CAMERA, HOLDOUT
from evaluate_three_class_holdout import load_split, resize_pedestrians
from run_three_class_holdout import CLASSES


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    if args.output.exists():
        parser.error('Specify a new result file')
    config = json.loads((CAMERA/'balance_v2.json').read_text())
    infos, predictions, frames, digest = load_split('holdout', HOLDOUT)
    camera = json.loads((CAMERA/'holdout.json').read_text())['frames']
    if digest != config['holdout_predictions_sha256'] or list(camera) != frames:
        raise ValueError('Holdout predictions do not match the audited inputs')
    dimensions = training_dimensions(frames)
    policies = config['policies']
    blend = policies['Pedestrian']['length_blend']
    clean = functions()['clean_data']
    matcher = traced_matcher()
    totals = {name: Counter() for name in CLASSES}
    reasons = {name: Counter() for name in CLASSES}
    samples = []
    pedestrian_pairs = []
    pedestrian_matches = []
    for info, prediction in zip(infos, predictions, strict=True):
        frame = prediction['frame_id']
        gt = camera_boxes(info['annos'])
        original = camera_boxes(prediction)
        dt = camera_boxes(resize_pedestrians(prediction, info, dimensions, (0., 0., blend)))
        overlap = overlaps(dt, gt)
        strength = camera_overlap(prediction['bbox'], prediction['name'], camera[frame], score_weighted=True)
        scores, keep = prediction['score'].astype(np.float64), np.zeros(len(strength), dtype=bool)
        for name, policy in policies.items():
            rows = dt['name'] == name
            scores[rows] += policy['camera_weight']*strength[rows]
            keep[rows] = scores[rows] >= policy['threshold']
        gt_data = np.column_stack((gt['bbox'], gt['alpha']))
        for class_id, name in enumerate(CLASSES):
            iou = .7 if name == 'Car' else .5
            _, ignored_gt, ignored_dt, dc = clean(gt, dt, class_id, 1)
            ignored_dt = np.asarray(ignored_dt)
            candidate = ignored_dt == 0
            # The joint mode uses each class's keep mask and the target class's fused scores.
            ranked = np.where(dt['name'] == name, scores, prediction['score'])
            dt_data = np.column_stack((dt['bbox'], dt['alpha'], np.where(keep, ranked, -1.)))
            matcher['trace'].clear()
            matcher['compute_statistics_jit'](
                overlap, gt_data, dt_data, np.asarray(ignored_gt), ignored_dt,
                np.asarray(dc).reshape(-1, 4), 2, iou, 0., True)
            valid_targets = np.flatnonzero(np.asarray(ignored_gt) == 0)
            used_detections = {j for status, _, j in matcher['trace'] if status == 'TP'}
            pedestrian = name == 'Pedestrian'
            for status, target, detection in matcher['trace']:
                totals[name][status] += 1
                if status != 'FN':
                    if pedestrian and status == 'TP':
                        pedestrian_matches.append({'frame': frame, 'target_index': target,
                                                   'prediction_index': detection})
                    continue
                ious = overlap[:, target]
                if np.any(candidate & keep & (ious > iou)):
                    reason = 'qualified_but_unassigned'
                elif np.any(candidate & ~keep & (ious > iou)):
                    reason = 'qualified_but_filtered'
                elif ious[candidate].max(initial=0.) > .1:
                    reason = 'partial_overlap'
                else:
                    reason = 'no_close_eligible_candidate'
                reasons[name][reason] += 1
                best = int(np.argmax(np.where(candidate, ious, -1.))) if candidate.any() else None
                samples.append({'frame': frame, 'class': name, 'target_index': target, 'reason': reason,
                                'depth_m': float(gt['location'][target, 2]),
                                'label_box': gt['bbox'][target].tolist(),
                                'candidate_box': dt['bbox'][best].tolist() if best is not None and ious[best] > .1 else None,
                                'best_saved_3d_iou': float(ious[candidate].max(initial=0.))})
                if not pedestrian or reason != 'partial_overlap':
                    continue
                pred_box, gt_box = dt['boxes'][best], gt['boxes'][target]
                movement = center(pred_box)-center(gt_box)
                # Exclude predictions already matched and ties across ground-truth targets.
                best_for_detection = overlap[best, valid_targets].max()
                if (best in used_detections or ious[best] != best_for_detection
                        or np.count_nonzero(overlap[best, valid_targets] == best_for_detection) != 1
                        or np.linalg.norm(movement) > 1.):
                    continue
                lateral = pred_box.copy()
                lateral[[3, 5]] = gt_box[[3, 5]]
                vertical = pred_box.copy()
                vertical[4] -= movement[1]
                alternatives = {part: substitute(pred_box, gt_box, part) for part in ('center', 'size', 'yaw')}
                alternatives.update(horizontal_center=lateral, vertical_center=vertical)
                pedestrian_pairs.append({
                    'frame': frame, 'target_index': target, 'prediction_index': best,
                    'shown_by_combined_mode': bool(keep[best]), 'depth_m': float(gt['location'][target, 2]),
                    'signed_center_error_xyz_m': movement.tolist(),
                    'signed_size_error_hwl_m': (pred_box[:3]-gt_box[:3]).tolist(),
                    'original_iou': float(ious[best]),
                    'unadjusted_length_m': float(original['boxes'][best, 2]),
                    'adjusted_length_m': float(pred_box[2]),
                    'target_length_m': float(gt_box[2]),
                    'unadjusted_iou': box_iou(original['boxes'][best], gt_box),
                    'substituted_iou': {part: box_iou(box, gt_box) for part, box in alternatives.items()},
                })
    for name, counts in totals.items():
        reference = config['holdout'][name]['balanced']
        if any(counts[key] != reference[key.lower()] for key in ('TP', 'FP', 'FN')):
            raise ValueError(f'Traced metrics differ from the published combined mode: {name}: {counts}')
        assert sum(reasons[name].values()) == counts['FN']
    with args.output.open('x', encoding='utf-8') as stream:
        json.dump({'frames': len(frames), 'predictions_sha256': digest, 'counts': totals,
                   'miss_reasons': reasons, 'cases': samples,
                   'pedestrian_localization_pairs': pedestrian_pairs,
                   'pedestrian_matches': pedestrian_matches}, stream, indent=2)
        stream.write('\n')
    print(json.dumps(reasons, indent=2))


if __name__ == '__main__':
    main()
