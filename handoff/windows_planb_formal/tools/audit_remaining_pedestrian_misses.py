#!/usr/bin/env python3
"""Identify where the final pedestrian detections lose KITTI Moderate targets."""
import argparse
from collections import Counter, defaultdict
import json
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np

from analyze_pedestrian_point_support import bins
from analyze_vehicle_errors import traced_matcher
from audit_perception_precision import camera_overlap
from evaluate_added_pedestrians import (
    CAMERA, SOURCE, filtered_scores, metrics, prepare_split, select_additions, with_additions,
)
from evaluate_three_class_holdout import load_split
from evaluate_three_class_nms import digest, write_report


SCORE_REPORT = SOURCE.parent/'pedestrian_nms_filter/point_support_filter.json'
MODE = 'point_support_best_f1_score_only'
REASONS = ('matched', 'visible_unassigned', 'filtered_candidate', 'partial_overlap', 'no_close_candidate')


def trace_frame(tracer, match, keep):
    tracer['trace'].clear()
    matcher = tracer['compute_statistics_jit']
    tp, fp, fn = matcher(*match[:2], filtered_scores(match, keep), *match[3:], 0., True)[:3]
    targets = {target: (status, prediction) for status, target, prediction in tracer['trace']
               if status in ('TP', 'FN')}
    if len(targets) != tp+fn:
        raise ValueError('Inconsistent per-target KITTI trace')
    return (tp, fp, fn), targets


def classify_candidate(best, best_visible, threshold):
    if best_visible > threshold:
        return 'visible_unassigned'
    if best > threshold:
        return 'filtered_candidate'
    return 'partial_overlap' if best > .10 else 'no_close_candidate'


def audit_split(split, comparison, reference, scratch):
    source = reference['validation' if split == 'val' else split]
    scored = source['modes'][MODE]
    rule = (scored['rule']['fused_score_min'], 0., 0., .50)
    policies = comparison['combined_policies']
    ids, frames, data, _ = prepare_split(split, comparison, policies, scratch)
    infos, _, _, _ = load_split(split, scratch/f'{split}.pkl')
    camera = json.loads((CAMERA/f'{split}.json').read_text())['frames']
    ped_frames = data['Pedestrian'][policies['Pedestrian']['length_blend']]
    tracer = traced_matcher()
    totals = np.zeros(3, dtype=int)
    original_totals = np.zeros(3, dtype=int)
    rows = []
    additions = 0
    for frame_id, frame, info, (match, _, _, _, names) in zip(ids, frames, infos, ped_frames, strict=True):
        overlap, _, _, ignored_gt, ignored_dt, _, _, threshold = match
        _, before, *_ = frame
        selected = select_additions(frame, rule)
        additions += int(selected.sum())
        keep = with_additions(frame, selected)
        counts, targets = trace_frame(tracer, match, keep)
        totals += counts
        counts, original = trace_frame(tracer, match, before)
        original_totals += counts
        annotations = info['annos']
        gt_indices = np.flatnonzero(ignored_gt == 0)
        if any(annotations['name'][gt_indices] != 'Pedestrian') or set(targets)-set(gt_indices):
            raise ValueError(f'Unexpected eligible target at {frame_id}')
        # A GT consumed by an ignored prediction is excluded from TP and FN by KITTI.
        camera_match = camera_overlap(annotations['bbox'][gt_indices], annotations['name'][gt_indices], camera[frame_id])
        same_class = names == 'Pedestrian'
        eligible = same_class & (ignored_dt == 0)
        for index, yolo_iou in zip(gt_indices, camera_match, strict=True):
            values = overlap[:, index]
            best = float(values[eligible].max(initial=0.))
            best_visible = float(values[eligible & keep].max(initial=0.))
            status, _ = targets.get(index, ('ignored_assignment', -1))
            reason = ('matched' if status == 'TP' else
                      classify_candidate(best, best_visible, threshold) if status == 'FN' else status)
            rows.append({
                'frame': frame_id, 'target_index': int(index), 'reason': reason,
                'original_status': original.get(index, ('ignored_assignment', -1))[0],
                'distance_m': float(annotations['location'][index, 2]),
                'occlusion': int(annotations['occluded'][index]),
                'label_points': int(annotations['num_points_in_gt'][index]),
                'best_eligible_3d_iou_before_filter': best,
                'best_eligible_3d_iou_after_filter': best_visible,
                'best_ignored_pedestrian_3d_iou': float(values[same_class & ~eligible].max(initial=0.)),
                'best_other_class_3d_iou': float(values[~same_class].max(initial=0.)),
                'best_yolo_2d_iou': float(yolo_iou),
            })
    if (metrics(totals) != scored['metrics'] or metrics(original_totals) != source['original']['metrics']
            or additions != scored['added_boxes'] or len(ids) != source['frames']):
        raise ValueError(f'{split} failed to reproduce the published operating points')
    actual = Counter(row['reason'] for row in rows)
    if len({(row['frame'], row['target_index']) for row in rows}) != len(rows) or (
            actual['matched'] != totals[0] or sum(actual[reason] for reason in REASONS[1:]) != totals[2]):
        raise ValueError(f'{split} reason counts are inconsistent')
    return {'frames': len(ids), 'metrics': metrics(totals), 'ignored_assignments': actual['ignored_assignment'],
            'summary': summarize(rows), 'rows': rows}


def summarize(rows):
    groups = defaultdict(Counter)
    for row in rows:
        distance = bins(row['distance_m'], (20, 40), ('<20', '20–<40', '40+'))
        points = bins(row['label_points'], (30, 100), ('<30', '30–99', '100+'))
        occlusion = str(row['occlusion'])
        keys = (('all', 'all'), ('distance_m', distance), ('occlusion', occlusion), ('label_points', points),
                ('distance_and_occlusion', f'{distance} / {occlusion}'))
        for key in keys:
            group = groups[key]
            group[row['reason']] += 1
            if row['reason'] in REASONS[1:]:
                group['misses_with_yolo_2d_iou_ge_0.50'] += row['best_yolo_2d_iou'] >= .50
                for kind, field in (('ignored', 'best_ignored_pedestrian_3d_iou'),
                                    ('other', 'best_other_class_3d_iou')):
                    group[f'{kind}_box_above_0.50_without_eligible_match'] += (
                        row['best_eligible_3d_iou_before_filter'] <= .50 and row[field] > .50)
    result = defaultdict(dict)
    for (name, value), group in groups.items():
        result[name][value] = {'misses': sum(group[reason] for reason in REASONS[1:]),
                               **dict.fromkeys((*REASONS, 'ignored_assignment'), 0), **group}
    return dict(result)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    if args.output.exists():
        parser.error('Specify a new output file')
    comparison_path = SOURCE/'comparison.json'
    comparison = json.loads(comparison_path.read_text())
    reference = json.loads(SCORE_REPORT.read_text())
    if reference['nms_comparison_sha256'] != digest(comparison_path):
        raise ValueError('Point-filter comparison does not use these NMS predictions')
    result = {'nms_comparison_sha256': digest(comparison_path), 'point_filter_sha256': digest(SCORE_REPORT),
              'mode': MODE,
              'method': 'Use the union of saved original and added post-NMS pedestrian boxes. '
                        'Compare before and after the 0.70 fused-score and depth-aware duplicate filters; '
                        'exclude ignored detections when counting eligible candidates. '
                        'KITTI Moderate requires 3D IoU strictly greater than 0.50. '
                        'Depth is the KITTI rectified camera Z coordinate. YOLO matching uses same-class '
                        '2D IoU with confidence at least 0.25 and is diagnostic. '
                        'This audit starts after detector NMS and cannot attribute missing boxes to the network alone.'}
    with TemporaryDirectory(prefix='song-pedestrian-residual-') as temporary:
        for split, name in (('val', 'validation'), ('holdout', 'holdout')):
            if digest(CAMERA/f'{split}.json') != comparison['inputs_sha256'][f'{split}_camera_cache']:
                raise ValueError(f'Camera cache changed for {split}')
            result[name] = audit_split(split, comparison, reference, Path(temporary))
            print(f"[{name}]", result[name]['summary']['all']['all'], flush=True)
    write_report(args.output, result)


if __name__ == '__main__':
    main()
