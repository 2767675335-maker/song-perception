#!/usr/bin/env python3
"""Explain validation-only pedestrian ranking and localization errors from the batch-2 experiment."""
import argparse
from collections import Counter, defaultdict
from pathlib import Path

import cv2
import numpy as np
import torch

import audit_pedestrian_recall as audit
import evaluate_batch2_fusion as fusion
import evaluate_pedestrian_refinement as ranking
from analyze_pedestrian_point_support import bins, box_membership
from analyze_vehicle_errors import traced_matcher
from audit_perception_precision import YOLO_MIN


SOURCE = fusion.FINAL / 'recall_validation'
MATCH_IOU = .50
NEAR_SCORE = .02


def camera_matches(camera, proposal, target=None):
    people = [item for item in camera if item['category'] == ranking.PED_ID]
    if not people:
        return None, None, None
    scores = np.array([item['score'] for item in people])
    boxes = np.array([item['bbox'] for item in people])
    iou = ranking.image_box_ious(np.array([proposal]), boxes)[0]
    target_iou = (ranking.image_box_ious(np.array([target]), boxes)[0] if target is not None
                  else np.zeros(len(boxes)))

    def details(index):
        return {'confidence': float(scores[index]), 'projection_iou': float(iou[index]),
                'annotation_2d_iou': float(target_iou[index]), 'bbox': boxes[index].tolist()}

    weighted = iou * scores
    direct = np.where(scores >= YOLO_MIN, weighted, 0.)
    used = details(direct.argmax()) if direct.max() > 0. else None
    refiner = details(weighted.argmax()) if weighted.max() > 0. else None
    aligned = target_iou >= MATCH_IOU
    annotated = details(np.where(aligned, scores, -1.).argmax()) if aligned.any() else None
    return used, refiner, annotated


def camera_status(annotation_match):
    if annotation_match is None:
        return 'no_yolo_match_to_annotation'
    if annotation_match['confidence'] < YOLO_MIN:
        return 'yolo_match_below_camera_minimum'
    return 'yolo_match_above_camera_minimum'


def score_parts(union, selected, descriptors, camera, rule, model, i, target=None):
    pos, = np.flatnonzero(selected == i)
    _, quality = ranking.predict_frame(model, descriptors[pos:pos+1], {
        key: (value[i:i+1] if key != 'frame_id' else value) for key, value in union.items()
    }, camera)
    used, refiner, annotated = camera_matches(camera, union['bbox'][i], target)
    evidence = 0. if used is None else used['confidence'] * used['projection_iou']
    base = float(union['score'][i])
    q = float(quality[0])
    weight = float(np.broadcast_to(ranking.pedestrian_quality_weight(
        rule['quality_weight'], rule['depth_quality_shift'], union['location'][i:i+1, 2]), (1,))[0])
    return {'lidar_score': base, 'refiner_quality': q, 'quality_contribution': q * weight,
            'camera_contribution': evidence * rule['camera_weight'],
            'camera_used': used, 'camera_refiner_input': refiner, 'camera_annotation_match': annotated,
            'camera_status': camera_status(annotated)}


def verify_score(details, expected):
    total = sum(details[key] for key in ('lidar_score', 'quality_contribution', 'camera_contribution'))
    if not np.isclose(total, expected, rtol=0., atol=5e-7):
        raise ValueError(f'Score components fail to reproduce ranking: {total} vs {expected}')


def physical(box):
    center = box[[3, 4, 5]].copy()
    center[1] -= box[0] / 2
    return np.r_[center, box[[2, 1, 0]], box[6]]


def kitti_boxes(rows):
    return np.column_stack((rows[:, 5], rows[:, 4], rows[:, 3], rows[:, 0],
                            rows[:, 1] + rows[:, 5] / 2, rows[:, 2], rows[:, 6]))


def localization(miss, gt, sources):
    index = miss['target_index']
    target = {k: gt[k][index:index+1] for k in ('boxes', 'name')}
    best_iou = 0.
    for stage, row in sources.items():
        dt = ranking.camera_boxes(row)
        selected = np.flatnonzero(dt['name'] == ranking.PED)
        overlaps = ranking.overlaps({key: dt[key][selected] for key in target}, target)[:, 0]
        if overlaps.max(initial=0.) > best_iou:
            best_iou = float(overlaps.max())
            proposal = dt['boxes'][selected[overlaps.argmax()]]
            stage_name = stage
    saved = max(item['any_3d_iou'] for item in miss['stages'].values())
    if not np.isclose(best_iou, saved, rtol=0., atol=1e-10):
        raise ValueError(f'Localization candidate differs from the original audit: {miss["frame"]}')
    pred, truth = physical(proposal), physical(target['boxes'][0])
    components = {'lateral': [0], 'vertical': [1], 'depth': [2], 'length': [3], 'width': [4],
                  'height': [5], 'yaw': [6], 'all_center': [0, 1, 2], 'all_size': [3, 4, 5]}
    counterfactuals = np.repeat(pred[None, :], len(components), axis=0)
    for row, axes in zip(counterfactuals, components.values(), strict=True):
        row[axes] = truth[axes]
    ious = ranking.overlaps({'name': np.repeat(ranking.PED, len(components)),
                             'boxes': kitti_boxes(counterfactuals)}, target)[:, 0]
    error = abs(pred - truth)
    error[6] = abs((pred[6] - truth[6] + np.pi / 2) % np.pi - np.pi / 2) * 180 / np.pi
    return {'frame': miss['frame'], 'target_index': index, 'depth_m': miss['depth_m'],
            'occlusion': miss['occlusion'], 'best_stage': stage_name, 'iou': best_iou,
            'absolute_error_m_or_deg': dict(zip(tuple(components)[:7], map(float, error), strict=True)),
            'substituted_iou': dict(zip(components, map(float, ious), strict=True))}


def fp_type(i, row, gt, overlap, assigned_targets, cutoff):
    name = gt['name']
    ped = np.flatnonzero(name == ranking.PED)
    other = np.flatnonzero(np.isin(name, ['Car', 'Van', 'Truck', 'Cyclist', 'Person_sitting', 'Tram', 'Misc']))
    val = overlap[i]
    j = int(ped[val[ped].argmax()]) if len(ped) else None
    k = int(other[val[other].argmax()]) if len(other) else None
    ped_iou = float(val[j]) if j is not None else 0.
    other_iou = float(val[k]) if k is not None else 0.
    # Cross-class association needs positive 3D support. Weak overlap remains visible in the export.
    if ped_iou > MATCH_IOU and j in assigned_targets:
        label = 'duplicate_pedestrian'
    elif other_iou >= .10 and other_iou > ped_iou:
        label = ('cyclist_confusion' if name[k] == 'Cyclist' else 'other_annotated_class')
    elif ped_iou >= .10:
        label = 'pedestrian_localization_or_assignment'
    else:
        label = 'unassociated_background_or_unlabeled'
    return {'kind': label, 'best_pedestrian_3d_iou': ped_iou,
            'best_other_class': str(name[k]) if k is not None and other_iou > 0 else None,
            'best_other_3d_iou': other_iou, 'published_visible': bool(row['score'][i] >= cutoff)}


def group_scores(rows):
    grouped = defaultdict(list)
    for row in rows:
        keys = ('all', audit.bin_depth(row['depth_m']), str(row['occlusion']),
                bins(row['prediction_points'], (10, 30, 100), ('0–9', '10–29', '30–99', '100+')))
        for name, key in zip(('all', 'depth', 'occlusion', 'prediction_points'), keys, strict=True):
            grouped[name, key].append(row)
    results = []
    for (name, key), values in sorted(grouped.items()):
        medians = {field: float(np.median([row[field] for row in values]))
                   for field in ('lidar_score', 'refiner_quality', 'camera_contribution', 'fused_score')}
        results.append({'group': name, 'bin': key, 'count': len(values), 'medians': medians,
                        'camera_status': dict(Counter(row['camera_status'] for row in values)),
                        'annotation_match_used_by_fusion': sum(row['annotation_match_used_by_fusion'] for row in values)})
    return results


def run(args):
    misses = fusion.read(SOURCE/'miss_audit.json')
    locked = fusion.read(fusion.OUTPUT/'validation_selection.json')
    data = fusion.load_batch2('val')
    infos, primary, alternate, cameras, ids, provenance = data
    if provenance != locked['inputs']:
        raise ValueError('Validation inputs differ from the locked experiment')
    _, ranked, _, ranked_hash = ranking.load_split('val', SOURCE/'val_ranked.pkl')
    if ranked_hash != misses['inputs_sha256']['final']:
        raise ValueError('Miss records use different ranked predictions')
    rule = locked['selected']['rule']
    model_path = fusion.RANKERS[locked['selected']['ranker']]
    if fusion.fingerprint(model_path) != locked['files_sha256'][str(model_path.relative_to(ranking.ROOT))]:
        raise ValueError('Ranker differs from the locked experiment')
    model = ranking.restore(model_path)
    cutoff = rule['score_threshold']
    evaluator = ranking.functions()
    tracer = traced_matcher()
    targets = defaultdict(list)
    for miss in misses['misses']:
        targets[miss['frame']].append(miss)
    low, geometry, all_fp = [], [], []
    fp_at_cutoff = 0
    # Reuse one standard-score match per frame and retain the scored pool for a second, lower diagnostic cutoff.
    for info, base, alt, camera, final, frame in zip(infos, primary, alternate, cameras, ranked, ids, strict=True):
        gt = ranking.camera_boxes(info['annos'])
        gt_data = np.column_stack((gt['bbox'], gt['alpha']))
        keep = np.flatnonzero(final['score'] >= 0.)
        active = {key: value[keep] for key, value in final.items() if key != 'frame_id'}
        match, _ = ranking.make_match(active, gt, gt_data, active['score'], evaluator)
        tracer['trace'].clear()
        tracer['compute_statistics_jit'](*match, cutoff, True)
        fp_at_cutoff += sum(kind == 'FP' for kind, _, _ in tracer['trace'])
        all_fp.append((match, keep))
        current = targets[frame]
        for miss in current:
            if miss['reason'] == 'localization':
                geometry.append(localization(miss, gt, {'after_nms': base, 'before_fusion_filter': alt,
                                                        'final_ranked': final}))
        low_misses = [miss for miss in current if miss['detail'] == 'below_display_cutoff']
        if not low_misses:
            continue
        union = ranking.merge_frame(base, alt)
        selected = np.flatnonzero(union['name'] == ranking.PED)
        if not np.array_equal(union['name'], final['name']):
            raise ValueError(f'Candidate order differs from ranked cache in {frame}')
        points = np.fromfile(ranking.DATA/'training/velodyne'/f'{frame}.bin', dtype=np.float32).reshape(-1, 4)
        descriptors = ranking.point_features(points, union['boxes_lidar'][selected], union['score'][selected])
        for miss in low_misses:
            j = miss['target_index']
            mask = (match[0][:, j] > MATCH_IOU) & (match[4] == 0)
            i = int(keep[np.argmax(np.where(mask, active['score'], -np.inf))])
            score = float(final['score'][i])
            if not (mask.any() and 0 <= score < cutoff):
                raise ValueError(f'Unexpected candidate for low-scoring miss in {frame}/{j}')
            parts = score_parts(union, selected, descriptors, camera, rule, model, i, gt['bbox'][j])
            verify_score(parts, score)
            camera_used = parts['camera_used']
            low.append({'frame': frame, 'target_index': j, 'prediction_index': i,
                        'depth_m': miss['depth_m'], 'occlusion': miss['occlusion'],
                        'annotation_points': int(gt['num_points_in_gt'][j]),
                        'prediction_points': int(box_membership(points[:, :3], final['boxes_lidar'][i]).sum()),
                        'iou': float(match[0][keep == i, j][0]), 'fused_score': score, 'margin': cutoff - score,
                        **parts, 'annotation_match_used_by_fusion':
                        camera_used is not None and camera_used['annotation_2d_iou'] >= MATCH_IOU})
    if (len(low), len(geometry), fp_at_cutoff) != (234, 179, misses['baseline']['fp']):
        raise ValueError('Detailed groups differ from the verified validation audit')

    low_scores = np.array([item['fused_score'] for item in low])
    diagnostic_cutoff = max(0., float(low_scores.min()) - NEAR_SCORE)
    false_positives = []
    for info, base, alt, camera, final, (match, keep) in zip(
            infos, primary, alternate, cameras, ranked, all_fp, strict=True):
        tracer['trace'].clear()
        tracer['compute_statistics_jit'](*match, diagnostic_cutoff, True)
        assigned = {j for kind, j, _ in tracer['trace'] if kind == 'TP'}
        close = []
        for kind, _, k in tracer['trace']:
            if kind != 'FP':
                continue
            i = int(keep[k])
            distance = float(abs(low_scores-final['score'][i]).min())
            if distance <= NEAR_SCORE:
                close.append((k, i, distance))
        if not close:
            continue
        union = ranking.merge_frame(base, alt)
        if not np.array_equal(union['name'], final['name']):
            raise ValueError('False-positive candidate order differs from the ranked cache')
        gt = ranking.camera_boxes(info['annos'])
        frame = final['frame_id']
        points = np.fromfile(ranking.DATA/'training/velodyne'/f'{frame}.bin', dtype=np.float32).reshape(-1, 4)
        indices = np.array([i for _, i, _ in close])
        descriptors = ranking.point_features(points, union['boxes_lidar'][indices], union['score'][indices])
        for k, i, distance in close:
            parts = score_parts(union, indices, descriptors, camera, rule, model, i)
            verify_score(parts, final['score'][i])
            false_positives.append({'frame': frame, 'prediction_index': i,
                                    'fused_score': float(final['score'][i]), 'nearest_miss_score_delta': distance,
                                    'projected_bbox': final['bbox'][i].tolist(),
                                    'prediction_points': int(box_membership(points[:, :3], final['boxes_lidar'][i]).sum()),
                                    **parts, **fp_type(k, {'score': final['score'][keep]}, gt, match[0], assigned, cutoff)})
    false_positives.sort(key=lambda item: (-item['fused_score'], item['frame'], item['prediction_index']))
    comparisons = {}
    for key in geometry[0]['substituted_iou']:
        gain = [row['substituted_iou'][key] - row['iou'] for row in geometry]
        comparisons[key] = {'crossed_match_iou': sum(row['substituted_iou'][key] > MATCH_IOU for row in geometry),
                            'median_iou_gain': float(np.median(gain))}
    report = {'split': 'val', 'frames': len(ids), 'published_cutoff': cutoff, 'baseline': misses['baseline'],
              'inputs': {**provenance, 'ranked_sha256': ranked_hash,
                         'ranker_sha256': fusion.fingerprint(model_path),
                         'miss_audit_sha256': fusion.fingerprint(SOURCE/'miss_audit.json')},
              'low_score_groups': group_scores(low), 'low_scores': low,
              'localization': {'summary': comparisons, 'cases': geometry},
              'false_positives': {'diagnostic_cutoff': diagnostic_cutoff, 'max_score_delta': NEAR_SCORE,
                                  'counts': dict(Counter(row['kind'] for row in false_positives)),
                                  'cases': false_positives}}
    fusion.write(args.output, report)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    if ranking.OUT not in args.output.resolve().parents or args.output.exists():
        parser.error('Use a new report path under Song/outputs/three_class')
    cv2.setNumThreads(1)
    torch.set_num_threads(2)
    run(args)


if __name__ == '__main__':
    main()
