#!/usr/bin/env python3
"""Evaluate distance-based pedestrian camera evidence on KITTI validation only."""

import argparse
from collections import Counter
from pathlib import Path

import cv2
import numpy as np
import torch

import audit_pedestrian_recall as recall_audit
import evaluate_batch2_fusion as fusion
import evaluate_pedestrian_refinement as ranking
from analyze_vehicle_errors import traced_matcher
from audit_perception_precision import YOLO_MIN

MINIMA = (YOLO_MIN, .15, .10, .05)
DISTANCE = (20., 40.)
DEFAULT_CACHE = fusion.FINAL / 'recall_validation/camera_conf005/val.json'


def alternative_evidence(boxes, names, depths, camera, low_confidence):
    original = ranking.camera_overlap(boxes, names, camera, score_weighted=True)
    far = (depths >= DISTANCE[0]) & (depths < DISTANCE[1])
    results = {YOLO_MIN: original}
    if not far.any() or not low_confidence:
        return dict.fromkeys(MINIMA, original)

    low_boxes = np.asarray([item['bbox'] for item in low_confidence])
    confidence = np.asarray([item['score'] for item in low_confidence])
    weighted_iou = ranking.image_box_ious(boxes[far], low_boxes) * confidence
    for minimum in MINIMA[1:]:
        additional = weighted_iou[:, confidence >= minimum].max(axis=1, initial=0.)
        evidence = original.copy()
        evidence[far] = np.maximum(original[far], additional)
        results[minimum] = evidence
    return results


def collect_matches(data, low_frames, evaluator, dimensions, model, rule, fit, geometry, size_prior):
    infos, primary, alternate, cameras, ids, _ = data
    matches = {minimum: [] for minimum in MINIMA}
    counters = {minimum: Counter() for minimum in MINIMA}
    center_blend, surface_blend, projection_iou = geometry
    for index, (info, base, extra, camera, low, frame) in enumerate(
            zip(infos, primary, alternate, cameras, low_frames, ids, strict=True), 1):
        points = np.fromfile(ranking.DATA / 'training/velodyne' / f'{frame}.bin',
                             dtype=np.float32).reshape(-1, 4)
        union = ranking.merge_frame(base, extra)
        pedestrians = np.flatnonzero(union['name'] == ranking.PED)
        raw_scores = union['score'].astype(float)
        if len(pedestrians):
            descriptors = ranking.point_features(points, union['boxes_lidar'][pedestrians],
                                                 union['score'][pedestrians])
            _, quality = ranking.predict_frame(model, descriptors, union, camera)
            depths = union['location'][pedestrians, 2]
            quality_weight = ranking.pedestrian_quality_weight(rule['quality_weight'],
                                                               rule.get('depth_quality_shift', 0.), depths)
            quality_part = quality_weight * quality.astype(float)
            evidence = alternative_evidence(union['bbox'][pedestrians], union['name'][pedestrians],
                                            depths, camera, low)
            center_features = ranking.with_camera_features(descriptors, union, camera)
        else:
            quality_part = np.empty(0)
            evidence = dict.fromkeys(MINIMA, np.empty(0))

        prepared = ranking.resize_pedestrians(union, info, dimensions, size_prior)
        gt = ranking.camera_boxes(info['annos'])
        gt_data = np.column_stack((gt['bbox'], gt['alpha']))
        matches_by_active = {}
        for minimum, support in evidence.items():
            scores = raw_scores.copy()
            ped_scores = raw_scores[pedestrians] + rule['camera_weight'] * support + quality_part
            scores[pedestrians] = ranking.suppress_duplicate_scores(union, pedestrians, ped_scores)
            active = scores[pedestrians] >= 0.
            key = active.tobytes()
            if key not in matches_by_active:
                row = prepared
                chosen = pedestrians[active]
                if len(chosen):
                    boxes = ranking.correct_pedestrian_boxes(union, chosen, row, center_features[active],
                                                             *fit[:2], center_blend)
                    row = ranking.projected_camera_row(row, chosen, boxes, info)
                    row, _ = ranking.apply_surface(row, chosen, points, camera, info,
                                                   (surface_blend, .18, projection_iou))
                matches_by_active[key] = ranking.make_match(row, gt, gt_data, scores, evaluator)
            match, eligible = matches_by_active[key]
            keep = scores >= 0.
            dt = match[2][keep].copy()
            dt[:, -1] = scores[keep]
            matches[minimum].append(((match[0][keep], match[1], dt, match[3], match[4][keep], *match[5:]),
                                    eligible))
            raised = int(np.count_nonzero(support > evidence[YOLO_MIN]))
            counters[minimum]['score_increased_candidates_before_dedup'] += raised
            counters[minimum]['frames_with_increased_candidates'] += bool(raised)
        if index % 300 == 0 or index == len(ids):
            print(f'[distance camera] {index}/{len(ids)} validation frames', flush=True)
    return matches, counters


def recall_by_distance(matches, infos, cutoff):
    tracer = traced_matcher()
    bins = {item: Counter() for item in ('<20 m', '20–40 m', '≥40 m')}
    for (match, _), info in zip(matches, infos, strict=True):
        tracer['trace'].clear()
        tracer['compute_statistics_jit'](*match, cutoff, True)
        for kind, target, _ in tracer['trace']:
            if kind in ('TP', 'FN'):
                depth = info['annos']['location'][target, 2]
                bins[recall_audit.bin_depth(depth)][kind.lower()] += 1
    return {name: {'tp': counts['tp'], 'fn': counts['fn'],
                   'recall': counts['tp'] / (counts['tp'] + counts['fn']) if counts.total() else None}
            for name, counts in bins.items()}


def evaluate(config, low_camera_path):
    locked_path = config.output / 'validation_selection.json'
    locked = fusion.read(locked_path)
    data = fusion.load_batch2('val', config)
    infos, _, _, _, ids, hashes = data
    if hashes != locked['inputs']:
        raise ValueError('Current inputs differ from the locked fusion evaluation')
    policy = locked['selected']
    ranker_path = config.rankers[policy['ranker']]
    for artifact in (ranker_path, config.center):
        if fusion.fingerprint(artifact) != locked['files_sha256'][str(artifact.relative_to(fusion.ROOT))]:
            raise ValueError(f'Fusion artifact changed after validation: {artifact}')

    low_camera = fusion.read(low_camera_path)
    base_camera = fusion.read(config.camera_path('val'))
    if (low_camera['split'] != 'val' or list(low_camera['frames']) != ids
            or low_camera['weights_sha256'] != base_camera['weights_sha256']
            or low_camera['imgsz'] != base_camera['imgsz']
            or not 0 < low_camera.get('confidence_floor', 1.) <= min(MINIMA)
            or low_camera.get('nms_iou') != base_camera.get('nms_iou', .70)):
        raise ValueError('Use a low-confidence export for the same camera weights, size, and validation frames')
    low_frames = [[item for item in boxes if item['category'] == ranking.PED_ID and item['score'] < YOLO_MIN]
                  for boxes in low_camera['frames'].values()]

    evaluator = fusion.matcher()
    rule = policy['rule']
    if any(rule[key] != 0. for key in ('geometry_strength', 'other_camera_weight', 'new_box_penalty')):
        raise ValueError('Expected the existing quality and same-class camera ranking')
    matches, counters = collect_matches(data, low_frames, evaluator, ranking.training_dimensions(ids),
                                        ranking.restore(ranker_path), rule,
                                        ranking.restore_box_fit(fusion.read(config.center)), tuple(policy['geometry']),
                                        tuple(policy.get('size_prior_hwl', ranking.LENGTH_ONLY_PRIOR)))
    cutoff = rule['score_threshold']
    budget = locked['candidate']['Pedestrian']['fp']
    results = []
    for minimum in MINIMA:
        rows = matches[minimum]
        original_cutoff = ranking.summarize(rows, evaluator, cutoff)
        if minimum == YOLO_MIN and original_cutoff != locked['candidate']['Pedestrian']:
            raise ValueError(f'Distance experiment did not reproduce the baseline: {original_cutoff}')
        points = recall_audit.threshold_grid(rows, evaluator['compute_statistics_jit'], cutoff)
        eligible = [(threshold, point) for threshold, point in points.items() if point['fp'] <= budget]
        chosen, point = max(eligible, key=lambda pair: (pair[1]['tp'], -pair[1]['fp'], -abs(pair[0] - cutoff)))
        by_distance = recall_by_distance(rows, infos, chosen)
        if tuple(sum(values[key] for values in by_distance.values()) for key in ('tp', 'fn')) != (point['tp'], point['fn']):
            raise ValueError('Distance-group matching counts do not agree with the selected operating point')
        results.append({'far_camera_minimum': minimum, 'original_display_cutoff': cutoff,
                        'metrics_at_original_cutoff': original_cutoff,
                        'selected_display_cutoff': chosen, 'selected_metrics': point,
                        'ap_r40_percent': original_cutoff['3d_ap_r40_percent'],
                        'selected_by_distance': by_distance, **counters[minimum]})
    return {'split': 'val', 'frames': len(ids), 'difficulty': 'KITTI Moderate', 'iou_3d': .50,
            'validation_selection_sha256': fusion.fingerprint(locked_path),
            'inputs': {**hashes, 'low_confidence_camera_sha256': fusion.fingerprint(low_camera_path)},
            'validation_fp_budget': budget, 'distance_interval_m': list(DISTANCE),
            'other_distance_camera_minimum': YOLO_MIN,
            'score_rule': 'Maximum confidence times projected IoU, scaled by the locked camera weight. '
                          'Only the direct pedestrian camera term uses the distance-based minimum.',
            'selection': 'Maximize TP under the shared validation FP budget. Ties favor fewer FP and the cutoff nearest the locked value.',
            'variants': results}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--report', type=Path, required=True)
    parser.add_argument('--low-confidence-camera', type=Path, default=DEFAULT_CACHE)
    parser.add_argument('--output', type=Path, help='Custom fusion run folder')
    for option in ('checkpoint', 'model-config', 'camera-weights', 'camera-val'):
        parser.add_argument(f'--{option}', type=Path)
    parser.add_argument('--imgsz', type=int)
    args = parser.parse_args()
    if ranking.OUT not in args.report.resolve().parents or args.report.exists():
        parser.error('Use a new report path under Song/outputs/three_class')
    if args.output is None and any((args.checkpoint, args.model_config, args.camera_weights, args.camera_val, args.imgsz)):
        parser.error('Custom model inputs require --output')
    args.camera_holdout = None
    args.device = 'cpu'
    config = fusion.custom_inputs(args) if args.output else fusion.LEGACY
    torch.set_num_threads(4)
    cv2.setNumThreads(1)
    fusion.write(args.report, evaluate(config, args.low_confidence_camera))


if __name__ == '__main__':
    main()
