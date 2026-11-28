#!/usr/bin/env python3
"""Compare camera resolution on the fixed KITTI 2D and camera–LiDAR protocols."""
import argparse
import json
from pathlib import Path
import sys
from tempfile import TemporaryDirectory

import numpy as np

from analyze_three_class_pedestrians import ap_r40
from analyze_vehicle_errors import traced_matcher
from audit_perception_precision import YOLO_MIN, camera_overlap, image_box_ious
from audit_remaining_pedestrian_misses import MODE, SCORE_REPORT, trace_frame
from build_perception_demo import ROOT, WEIGHTS
from evaluate_added_pedestrians import CAMERA, SOURCE, counts_for, metrics, prepare_fusion_frame, prepare_split
from evaluate_pedestrian_cyclist_conflicts import MARGIN_REPORT, cyclist_support
from evaluate_pedestrian_score_margin import AUDIT, RULE_FIELDS, relaxed_candidates, score_gate_inputs
from evaluate_three_class_holdout import load_split
from evaluate_three_class_nms import CLASSES, PED, digest, write_report

sys.path.insert(0, str(ROOT))
from src.evaluation.kitti_2d import annotation, official_functions


EXAMPLE = ('005391', 1)  # The crossing pedestrian reviewed in the existing demo.
IOU_THRESHOLDS = (.70, .50, .50)
CONFLICTS = SCORE_REPORT.with_name('cyclist_conflicts.json')


def camera_matches(prediction, labels, evaluator):
    boxes = annotation([CLASSES[row['category']] for row in prediction],
                       [row['bbox'] for row in prediction], [row['score'] for row in prediction])
    overlap = evaluator['image_box_overlap'](boxes['bbox'], labels['bbox'].astype(np.float64))
    label_array = np.column_stack((labels['bbox'], labels['alpha'])).astype(np.float64)
    prediction_array = np.column_stack((boxes['bbox'], boxes['alpha'], boxes['score']))
    for class_index, threshold in enumerate(IOU_THRESHOLDS):
        count, ignore_gt, ignore_dt, dontcare = evaluator['clean_data'](labels, boxes, class_index, 1)
        yield (overlap, label_array, prediction_array, np.asarray(ignore_gt, dtype=np.int64),
               np.asarray(ignore_dt, dtype=np.int64), np.asarray(dontcare, dtype=np.float64).reshape(-1, 4),
               0, threshold), count


def camera_case(detections, label):
    pedestrians = [row for row in detections if row['category'] == PED]
    boxes = np.asarray([row['bbox'] for row in pedestrians]).reshape(-1, 4)
    ious = image_box_ious(np.asarray(label)[None, :], boxes)[0]
    return {'best_pedestrian_2d_iou': float(ious.max(initial=0.)),
            'best_pedestrian_2d_iou_at_0.25': max((float(iou) for row, iou in zip(pedestrians, ious, strict=True)
                                                   if row['score'] >= YOLO_MIN), default=0.),
            'pedestrian_boxes_near_label': [{**row, 'label_iou': float(iou)} for row, iou in zip(
                pedestrians, ious, strict=True) if iou > .10]}


def evaluate_split(split, higher_dir, comparison, scores, margin, conflicts, scratch, evaluator):
    section = 'validation' if split == 'val' else split
    policies = comparison['combined_policies']
    pedestrian = policies['Pedestrian']
    threshold = scores[section]['modes'][MODE]['rule']['fused_score_min']
    rule = tuple(margin[section]['rules']['no_extra_fp']['rule'][field] for field in RULE_FIELDS)
    ids, frames, data, matcher = prepare_split(split, comparison, policies, scratch)
    infos, predictions, _, _ = load_split(split, scratch/f'{split}.pkl')
    old_path, new_path = CAMERA/f'{split}.json', higher_dir/f'{split}.json'
    old, new = (json.loads(path.read_text()) for path in (old_path, new_path))
    if (digest(old_path) != comparison['inputs_sha256'][f'{split}_camera_cache']
            or any(packet['weights_sha256'] != digest(WEIGHTS) or packet['split'] != split
                   or list(packet['frames']) != ids for packet in (old, new))
            or old['imgsz'] != 768 or new['imgsz'] != 1024):
        raise ValueError(f'{split} camera predictions do not match the fixed resolution comparison')
    stats_2d = evaluator['compute_statistics_jit']
    stats_3d = matcher['compute_statistics_jit']
    tracer = traced_matcher()
    results = {}
    targets = {}
    for packet in (old, new):
        size = str(packet['imgsz'])
        all_2d = [[] for _ in CLASSES]
        counts_2d = np.zeros((len(CLASSES), 3), dtype=np.int64)
        counts_3d = np.zeros_like(counts_2d)
        matched = set()
        example = None
        for index, (frame_id, old_frame, info, prediction) in enumerate(zip(ids, frames, infos, predictions, strict=True)):
            camera = packet['frames'][frame_id]
            for category, (match_2d, count) in enumerate(camera_matches(camera, info['annos'], evaluator)):
                all_2d[category].append((match_2d, count))
                counts_2d[category] += stats_2d(*match_2d, YOLO_MIN, True)[:3]
            match, _, old_evidence, _, names = data['Pedestrian'][pedestrian['length_blend']][index]
            evidence = camera_overlap(prediction['bbox'], names, camera, score_weighted=True)
            if packet is old:
                np.testing.assert_array_equal(evidence, old_evidence)
            frame = prepare_fusion_frame(prediction, old_frame[0], policies, evidence)
            keep, gap, origins, allowed = score_gate_inputs(frame, match[2][:, -1], evidence, names, pedestrian, threshold)
            extra = np.flatnonzero(relaxed_candidates(gap, prediction['location'][:, 2], evidence, origins, allowed, rule))
            keep[extra] = cyclist_support(prediction['bbox'][extra], camera) <= evidence[extra]
            ped_counts, ped_trace = trace_frame(tracer, match, keep)
            matched.update((frame_id, target) for target, (status, _) in ped_trace.items() if status == 'TP')
            for category, label in enumerate(CLASSES):
                entry = data[label][policies[label]['length_blend']][index][0]
                counts_3d[category] += ped_counts if category == PED else counts_for(stats_3d, entry, keep)
            if frame_id == EXAMPLE[0]:
                target = EXAMPLE[1]
                label = info['annos']
                if label['name'][target] != 'Pedestrian':
                    raise ValueError('Unexpected annotation for the reviewed pedestrian')
                example = {**camera_case(camera, label['bbox'][target]),
                           'matched_in_3d': ped_trace.get(target, ('ignored', -1))[0] == 'TP'}
                candidates = np.flatnonzero((names == 'Pedestrian') & (match[4] == 0) & (match[0][:, target] > .50))
                example['qualified_3d_candidates'] = [
                    {'lidar_score': float(match[2][item, -1]), 'camera_support': float(evidence[item]),
                     'iou_3d': float(match[0][item, target]), 'selected': bool(keep[item])} for item in candidates]
        if len(matched) != counts_3d[PED, 0]:
            raise ValueError(f'{split} {size} pedestrian trace differs from 3D totals')
        by_class = {}
        for index, label in enumerate(CLASSES):
            arguments, eligible = zip(*all_2d[index], strict=True)
            by_class[label] = {'2d_ap_r40': ap_r40(arguments, sum(eligible), evaluator),
                               '2d_at_0.25': metrics(counts_2d[index]), 'fused_3d': metrics(counts_3d[index])}
        results[size] = {'classes': by_class, 'example': example}
        targets[size] = matched
    expected = conflicts[section]['rules']['no_extra_fp']['after']
    if results['768']['classes']['Pedestrian']['fused_3d'] != expected or len(ids) != margin[section]['frames']:
        raise ValueError(f'{split} did not reproduce the published 768 fusion baseline')
    return {'frames': len(ids), 'input_sha256': {'768': digest(old_path), '1024': digest(new_path)},
            'resolutions': results, 'fused_pedestrian_match_changes': {
                'gained': sorted(targets['1024']-targets['768']), 'lost': sorted(targets['768']-targets['1024']),
            }}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--predictions-1024', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    if args.output.exists():
        parser.error('Specify a new report path')
    nms_path = SOURCE/'comparison.json'
    comparison, scores, margin, conflicts = (json.loads(path.read_text()) for path in (
        nms_path, SCORE_REPORT, MARGIN_REPORT, CONFLICTS))
    if (margin['nms_comparison_sha256'] != digest(nms_path)
            or margin['point_filter_sha256'] != digest(SCORE_REPORT)
            or margin['gate_audit_sha256'] != digest(AUDIT)
            or conflicts['score_margin_sha256'] != digest(MARGIN_REPORT)):
        raise ValueError('The fusion experiment inputs do not match')
    evaluator = official_functions()
    result = {'method': 'Same YOLO weights, CPU, minimum export score 0.10 and YOLO NMS IoU 0.70. Compare '
                        'KITTI Moderate 2D AP_R40 and counts at score 0.25, using class IoUs 0.70/0.50/0.50. '
                        'Rerun the existing fusion and cyclist conflict rules with the same saved LiDAR boxes.',
              'weights_sha256': digest(WEIGHTS), 'nms_comparison_sha256': digest(nms_path),
              'fusion_rule_sha256': digest(CONFLICTS)}
    with TemporaryDirectory(prefix='song-camera-resolution-') as directory:
        for split, section in (('val', 'validation'), ('holdout', 'holdout')):
            result[section] = evaluate_split(split, args.predictions_1024, comparison, scores, margin, conflicts,
                                             Path(directory), evaluator)
            print(f'[{section}]', result[section]['resolutions'], flush=True)
    write_report(args.output, result)


if __name__ == '__main__':
    main()
