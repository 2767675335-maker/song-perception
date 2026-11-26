#!/usr/bin/env python3
"""Compare pedestrian point support and occlusion for KITTI matches and misses."""
import argparse
from collections import defaultdict
import json
from pathlib import Path

import numpy as np

from analyze_three_class_pedestrians import DATA, training_dimensions
from evaluate_camera_lidar_balance import CAMERA, HOLDOUT
from evaluate_three_class_holdout import load_split
from visualize_predictions import module


def box_membership(points, box):
    relative = points - box[:3]
    cosine, sine = np.cos(box[6]), np.sin(box[6])
    along = relative[:, 0]*cosine + relative[:, 1]*sine
    across = -relative[:, 0]*sine + relative[:, 1]*cosine
    return ((abs(along) <= box[3]/2) & (abs(across) <= box[4]/2)
            & (abs(relative[:, 2]) <= box[5]/2))


def fov_points(frame, image_shape):
    from pcdet.datasets.kitti.kitti_dataset import KittiDataset

    cloud = np.fromfile(DATA/'training/velodyne'/f'{frame}.bin', dtype=np.float32).reshape(-1, 4)[:, :3]
    calib = module.Calibration(str(DATA/'training/calib'/f'{frame}.txt'))
    return cloud[KittiDataset.get_fov_flag(calib.lidar_to_rect(cloud), image_shape, calib)]


def bins(count, edges, labels):
    return labels[int(np.searchsorted(edges, count, side='right'))]


def summarize(rows):
    groups = defaultdict(lambda: {'matched': 0, 'missed': 0})
    for row in rows:
        point_bin = bins(row['label_points'], (10, 30, 100), ('0–9', '10–29', '30–99', '100+'))
        depth_bin = bins(row['depth_m'], (20, 40), ('<20 m', '20–<40 m', '40+ m'))
        occlusion = str(row['occlusion'])
        density = '<30' if row['label_points'] < 30 else '30+'
        for key in (('points', point_bin), ('depth', depth_bin), ('occlusion', occlusion),
                    ('depth', depth_bin, 'points', density)):
            groups[key]['matched' if row['status'] == 'TP' else 'missed'] += 1
    return [{'group': key, **counts, 'recall': counts['matched']/sum(counts.values())}
            for key, counts in sorted(groups.items())]


def paired_stats(rows):
    fields = ('label_points_recounted', 'predicted_box_points', 'shared_points',
              'absolute_center_offset_m', 'absolute_vertical_offset_m')
    return {'pairs': len(rows), 'medians': {field: float(np.median([row[field] for row in rows]))
                                          for field in fields} if rows else {}}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--audit', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    if args.output.exists():
        parser.error('Specify a new output file')
    audit = json.loads(args.audit.read_text())
    infos, predictions, frames, digest = load_split('holdout', HOLDOUT)
    if audit['predictions_sha256'] != digest or audit['frames'] != len(frames):
        raise ValueError('Audit and holdout input differ')
    config = json.loads((CAMERA/'balance_v2.json').read_text())
    length_blend = config['policies']['Pedestrian']['length_blend']
    training_length = training_dimensions(frames)[2]
    misses = [row for row in audit['cases'] if row['class'] == 'Pedestrian']
    pairs = {(row['frame'], row['target_index']): row for row in audit['pedestrian_localization_pairs']}
    targets = defaultdict(list)
    for status, objects in (('TP', audit['pedestrian_matches']), ('FN', misses)):
        for row in objects:
            targets[row['frame']].append((status, row))
    expected = audit['counts']['Pedestrian']
    if len(audit['pedestrian_matches']) != expected['TP'] or len(misses) != expected['FN']:
        raise ValueError('Trace totals differ from the detection audit')
    rows, seen = [], set()
    for info, prediction in zip(infos, predictions, strict=True):
        frame = prediction['frame_id']
        annotations = info['annos']
        points = None
        for status, target in targets[frame]:
            index = target['target_index']
            key = (frame, index)
            if key in seen or annotations['name'][index] != 'Pedestrian':
                raise ValueError(f'Unexpected or duplicated target {key}')
            seen.add(key)
            recorded_count = int(annotations['num_points_in_gt'][index])
            if recorded_count < 0:
                raise ValueError(f'Missing label point count for {key}')
            row = {'frame': frame, 'target_index': index, 'status': status,
                   'reason': target.get('reason'), 'label_points': recorded_count,
                   'occlusion': int(annotations['occluded'][index]),
                   'depth_m': float(annotations['location'][index, 2])}
            pair = pairs.get(key)
            if pair:
                if points is None:
                    points = fov_points(frame, info['image']['image_shape'])
                gt_box = annotations['gt_boxes_lidar'][annotations['index'][index]]
                pred_box = prediction['boxes_lidar'][pair['prediction_index']].copy()
                pred_box[3] += length_blend * (training_length-pred_box[3])
                in_gt = box_membership(points, gt_box)
                in_pred = box_membership(points, pred_box)
                offset = pair['signed_center_error_xyz_m']
                row.update(label_points_recounted=int(in_gt.sum()), predicted_box_points=int(in_pred.sum()),
                           shared_points=int(np.count_nonzero(in_gt & in_pred)),
                           shown_by_combined_mode=pair['shown_by_combined_mode'],
                           absolute_center_offset_m=float(np.linalg.norm(offset)),
                           absolute_vertical_offset_m=abs(offset[1]))
            rows.append(row)
    if len(seen) != expected['TP']+expected['FN']:
        raise ValueError('One or more traced targets were missing')
    recounted = [row for row in rows if 'shared_points' in row]
    if len(recounted) != len(pairs):
        raise ValueError('One or more localization pairs were missing')
    report = {'frames': len(frames), 'counts': expected, 'predictions_sha256': digest,
              'recall_by_group': summarize(rows),
              'miss_reasons_by_group': {reason: {
                  'targets': len(group),
                  'median_label_points': float(np.median([row['label_points'] for row in group])),
                  'targets_below_30_points': sum(row['label_points'] < 30 for row in group),
              } for reason in audit['miss_reasons']['Pedestrian']
                  if (group := [row for row in rows if row['reason'] == reason])},
              'paired_point_support': {
                  'shown': paired_stats([row for row in recounted if row['shown_by_combined_mode']]),
                  'filtered': paired_stats([row for row in recounted if not row['shown_by_combined_mode']]),
                  'maximum_absolute_point_count_difference': max(
                      (abs(row['label_points_recounted']-row['label_points']) for row in recounted), default=0),
              },
              'method': 'LiDAR returns in camera FOV and oriented boxes, before voxelization. Recall groups cover '
                        'the KITTI Moderate TP/FN trace; paired stats cover the earlier conservative localization pairs.',
              'targets': rows}
    with args.output.open('x', encoding='utf-8') as stream:
        json.dump(report, stream, indent=2, ensure_ascii=False, allow_nan=False)
        stream.write('\n')
    print(json.dumps({key: value for key, value in report.items() if key != 'targets'},
                     indent=2, ensure_ascii=False))


if __name__ == '__main__':
    main()
