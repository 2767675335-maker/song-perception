#!/usr/bin/env python3
"""Explain KITTI pedestrian misses whose labelled box contains 100+ LiDAR returns."""
import argparse
from collections import Counter, defaultdict
import json
from pathlib import Path

import numpy as np

from analyze_three_class_pedestrians import camera_boxes, training_dimensions
from analyze_vehicle_results import functions, overlaps
from audit_perception_precision import YOLO_MIN, camera_overlap
from evaluate_camera_lidar_balance import CAMERA, HOLDOUT
from evaluate_three_class_holdout import load_split, resize_pedestrians
from run_three_class_holdout import CLASSES


PEDESTRIAN = 'Pedestrian'
MIN_POINTS = 100
IOU_3D = .50
CAMERA_IOU = .50


def investigate(infos, predictions, selected, camera, pairs, dimensions, blend):
    clean = functions()['clean_data']
    reviewed = []
    for info, prediction in zip(infos, predictions, strict=True):
        frame = prediction['frame_id']
        if frame not in selected:
            continue
        gt = camera_boxes(info['annos'])
        dt = camera_boxes(resize_pedestrians(prediction, info, dimensions, (0., 0., blend)))
        overlap = overlaps(dt, gt)
        _, _, ignored, _ = clean(gt, dt, CLASSES.index(PEDESTRIAN), 1)
        pedestrian = dt['name'] == PEDESTRIAN
        eligible = pedestrian & (np.asarray(ignored) == 0)
        source_indexes = [row['target_index'] for row in selected[frame]]
        camera_support = camera_overlap(gt['bbox'][source_indexes], gt['name'][source_indexes], camera[frame])
        for source, support in zip(selected[frame], camera_support, strict=True):
            index = source['target_index']
            if gt['name'][index] != PEDESTRIAN:
                raise ValueError(f'Invalid pedestrian annotation at {frame}/{index}')
            values = overlap[:, index]
            best = float(values[eligible].max(initial=0.))
            reason = source['reason']
            if (best > IOU_3D) != (reason in ('qualified_but_filtered', 'qualified_but_unassigned')):
                raise ValueError(f'Stored 3D match diagnosis differs at {frame}/{index}')
            if (.1 < best <= IOU_3D) != (reason == 'partial_overlap'):
                raise ValueError(f'Stored partial overlap diagnosis differs at {frame}/{index}')
            excluded = float(values[pedestrian & ~eligible].max(initial=0.))
            other = float(values[~pedestrian].max(initial=0.))
            reviewed.append({'frame': frame, 'target_index': index, 'reason': reason,
                             'label_points': source['label_points'], 'depth_m': source['depth_m'],
                             'occlusion': source['occlusion'], 'best_eligible_3d_iou': best,
                             'best_ignored_same_class_3d_iou': excluded, 'best_other_class_3d_iou': other,
                             'best_camera_2d_iou': float(support),
                             'localization_pair': pairs.get((frame, index))})
    return reviewed


def summarize(rows):
    by_reason = {}
    for reason in sorted({row['reason'] for row in rows}):
        group = [row for row in rows if row['reason'] == reason]
        by_reason[reason] = {'targets': len(group),
                             'camera_matches': sum(row['best_camera_2d_iou'] >= CAMERA_IOU for row in group),
                             'ignored_same_class_above_3d_iou': sum(row['best_ignored_same_class_3d_iou'] > IOU_3D for row in group),
                             'other_class_above_3d_iou': sum(row['best_other_class_3d_iou'] > IOU_3D for row in group)}
    pairs = [row['localization_pair'] for row in rows if row['localization_pair'] is not None]
    substitute_counts = Counter()
    for pair in pairs:
        for part, iou in pair['substituted_iou'].items():
            substitute_counts[part] += iou > IOU_3D
    return {'by_reason': by_reason, 'conservative_localization_pairs': len(pairs),
            'above_3d_iou_after_gt_substitution': dict(substitute_counts)}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    if args.output.exists():
        parser.error('Specify a new result file')
    info, predictions, ids, digest = load_split('holdout', HOLDOUT)
    support = json.loads((CAMERA/'pedestrian_point_support.json').read_text())
    localization = json.loads((CAMERA/'pedestrian_localization_pairs.json').read_text())
    config = json.loads((CAMERA/'balance_v2.json').read_text())
    camera = json.loads((CAMERA/'holdout.json').read_text())['frames']
    if (digest != support['predictions_sha256'] or digest != localization['predictions_sha256']
            or digest != config['holdout_predictions_sha256'] or list(camera) != ids):
        raise ValueError('Audit, camera and point-cloud result files differ')
    selected = defaultdict(list)
    for row in support['targets']:
        if row['status'] == 'FN' and row['label_points'] >= MIN_POINTS:
            selected[row['frame']].append(row)
    pair_map = {(row['frame'], row['target_index']): row for row in localization['pedestrian_localization_pairs']}
    rows = investigate(info, predictions, selected, camera, pair_map, training_dimensions(ids),
                       config['policies'][PEDESTRIAN]['length_blend'])
    if len({(row['frame'], row['target_index']) for row in rows}) != sum(map(len, selected.values())):
        raise ValueError('Missing or repeated reviewed targets')
    report = {'split': 'KITTI holdout', 'frames_in_split': len(ids), 'predictions_sha256': digest,
              'minimum_lidar_points_in_label_box': MIN_POINTS, 'reviewed_frames': len(selected),
              'reviewed_targets': len(rows), 'camera_min_score': YOLO_MIN, 'camera_min_iou_2d': CAMERA_IOU,
              'lidar_iou_3d_threshold': IOU_3D, **summarize(rows),
              'scope': 'Stored post-NMS predictions; absent candidates cannot be assigned to classification, '
                       'proposal generation or NMS without inspecting pre-NMS tensors. Ground-truth substitutions '
                       'are diagnostics only. Camera matches measure overlap against 2D labels.',
              'targets': rows}
    with args.output.open('x', encoding='utf-8') as stream:
        json.dump(report, stream, indent=2, ensure_ascii=False, allow_nan=False)
        stream.write('\n')
    print(json.dumps({key: value for key, value in report.items() if key != 'targets'}, indent=2))


if __name__ == '__main__':
    main()
