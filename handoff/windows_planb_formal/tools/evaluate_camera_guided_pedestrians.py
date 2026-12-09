#!/usr/bin/env python3
"""Compare camera-guided pre-NMS additions against the published pedestrian center correction."""
import argparse
from collections import Counter
from itertools import product
import json
from pathlib import Path
import pickle

import cv2
import numba
import numpy as np
from scipy.optimize import linear_sum_assignment
import torch

import evaluate_pedestrian_refinement as ranking
from analyze_vehicle_errors import traced_matcher
from collect_camera_guided_pedestrians import (CHECKPOINT, MIN_CAMERA_SCORE, MODEL_CONFIG, OUT, PEDESTRIAN)
from evaluate_pedestrian_multiresolution_ranking import MODEL


RULES = tuple(product((.35, .55, .70), (.45, .60), (.05, .15), (.0, .10, .20)))
FIELDS = ('camera_score_min', 'projection_iou_min', 'lidar_score_min', 'score_bonus')
POINT_RULES = tuple(product((.55, .70), (.60, .70), (.10, .15), (-.10, .0, .10), ('moderate', 'strong')))
POINT_FIELDS = (*FIELDS, 'point_support')


def camera_support(camera):
    return [item for item in camera if item['category'] == PEDESTRIAN and item['score'] >= MIN_CAMERA_SCORE]


def proposal_geometry(row, info, dimensions, descriptors, camera, fit):
    calibrated = ranking.resize_pedestrians(row, info, dimensions, (0., 0., 1.))
    indexes = np.arange(len(row['name']))
    fused_features = ranking.with_camera_features(descriptors, row, camera)
    corrected = ranking.correct_pedestrian_boxes(row, indexes, calibrated, fused_features, *fit)
    return ranking.projected_camera_row(calibrated, indexes, corrected, info)


def prepare(split, packet_path, exact, nms, model, fit, policy, evaluator, inspect_geometry=None):
    packet = pickle.loads(packet_path.read_bytes())
    infos, baseline, _, cameras, ids, hashes = ranking.load_evaluation(split, nms)
    _, alternative, _, _ = ranking.load_split(split, ranking.SOURCE/f'{split}_{nms["selected_alternative"]}.pkl')
    if (packet['split'] != split or packet['frames'] != ids or packet['camera_sha256'] != hashes['camera_sha256']
            or hashes != exact['inputs'] or packet['checkpoint_sha256'] != ranking.sha256(CHECKPOINT)
            or packet['model_config_sha256'] != ranking.sha256(MODEL_CONFIG)):
        raise ValueError(f'Unexpected cached inputs for {split}')
    dimensions = ranking.training_dimensions(ids)
    cutoff = policy['score_threshold']
    all_frames = []
    provenance = {'camera_frames': 0, 'new_proposals': 0, 'new_proposals_below_original_cutoff': 0,
                  'new_proposals_with_other_lidar_class': 0, 'max_matches_base': 0, 'max_matches_extended': 0}
    for info, base, alt, camera, frame in zip(infos, baseline, alternative, cameras, ids, strict=True):
        point_path = ranking.DATA/'training/velodyne'/f'{frame}.bin'
        points = np.fromfile(point_path, dtype=np.float32).reshape(-1, 4)
        projected, indices, scores, _ = ranking.refined_pedestrian_frame(
            base, alt, points, camera, model, policy, info, dimensions, fit)
        detection_scores = projected['score'].astype(float)
        detection_scores[indices] = scores
        gt = ranking.camera_boxes(info['annos'])
        gt_data = np.column_stack((gt['bbox'], gt['alpha']))
        original, eligible = ranking.make_match(projected, gt, gt_data, detection_scores, evaluator)
        added = None
        camera_rows = camera_support(camera)
        if bool(camera_rows) != (frame in packet['candidates']):
            raise ValueError(f'Candidate collection did not cover {frame}')
        if camera_rows:
            cached, class_scores = packet['candidates'][frame]
            provenance['camera_frames'] += 1
            published_boxes = projected['boxes_lidar'][indices[scores >= cutoff]]
            if len(published_boxes):
                close = np.abs(cached['boxes_lidar'][:, None, :3]-published_boxes[None, :, :3]).max(axis=2)
                keep = close.min(axis=1) > .03
            else:
                keep = np.ones(len(cached['name']), dtype=bool)
            cached = {key: value[keep] if key != 'frame_id' else value for key, value in cached.items()}
            class_scores = class_scores[keep]
            if len(class_scores):
                raw_score = cached['score']
                descriptors = ranking.point_features(points, cached['boxes_lidar'], raw_score)
                _, quality = ranking.predict_frame(model, descriptors, cached, camera)
                weight = ranking.pedestrian_quality_weight(policy['quality_weight'], policy['depth_quality_shift'],
                                                            cached['location'][:, 2])
                geometry = proposal_geometry(cached, info, dimensions, descriptors, camera, fit)
                camera_scores = np.asarray([row['score'] for row in camera_rows])
                image_boxes = np.asarray([row['bbox'] for row in camera_rows])
                image_iou = ranking.image_box_ious(geometry['bbox'], image_boxes)
                displayed = projected['bbox'][indices[scores >= cutoff]]
                covered = ranking.image_box_ious(displayed, image_boxes).max(axis=0, initial=0.) >= .45
                evidence = raw_score[:, None] + weight[:, None]*quality[:, None] + image_iou*camera_scores
                extra_match, _ = ranking.make_match(geometry, gt, gt_data, raw_score, evaluator)
                # The inner crop occupies the second 17-value block after the two histograms.
                point_count = np.rint(np.expm1(descriptors[:, 145])).astype(int)
                vertical_span = descriptors[:, 158] - descriptors[:, 152]
                added = (extra_match, camera_scores, image_iou, covered, evidence, raw_score,
                         geometry['location'][:, 2], point_count, vertical_span)
                if inspect_geometry is not None:
                    inspect_geometry(frame, info, geometry, points, camera_rows, original, eligible, added)
                provenance['new_proposals'] += len(raw_score)
                provenance['new_proposals_below_original_cutoff'] += int((raw_score < .10).sum())
                provenance['new_proposals_with_other_lidar_class'] += int((class_scores.argmax(axis=1) != PEDESTRIAN).sum())
        truth = original[3] == 0
        valid = (original[4] == 0) & (original[2][:, -1] >= 0.)
        matches = original[0][valid][:, truth] > .50
        extended = matches
        if added is not None:
            possible = added[0][0][added[0][4] == 0][:, truth] > .50
            extended = np.concatenate((matches, possible), axis=0)
        for key, matrix in (('max_matches_base', matches), ('max_matches_extended', extended)):
            rows, columns = linear_sum_assignment(matrix, maximize=True)
            provenance[key] += int(matrix[rows, columns].sum())
        all_frames.append((original, eligible, added))
    return all_frames, {'frames': len(ids), 'inputs': {**hashes, 'proposals_sha256': ranking.sha256(packet_path)},
                        'proposal_audit': provenance}


def apply_rule(frames, rule, added_counts=None, selected_proposals=None, pair_priority=None):
    camera_min, projection_min, minimum_raw, bonus, *point_support = rule
    output = []
    for original, eligible, added in frames:
        if added is None:
            output.append((original, eligible))
            continue
        extra, camera_score, iou, covered, scores, raw, depths, point_count, vertical_span = added
        possible = ((camera_score >= camera_min) & ~covered)[None, :]
        possible = possible & (iou >= projection_min) & (raw[:, None] >= minimum_raw) & (extra[4][:, None] == 0)
        if point_support:
            strong = point_support[0] == 'strong'
            distance_factor = (20./np.maximum(20., depths))**2
            count_min = np.maximum(4 if strong else 3, (14 if strong else 8)*distance_factor)
            enough_points = (point_count >= count_min) & (vertical_span >= (.40 if strong else .25))
            possible &= enough_points[:, None]
        pairs = np.argwhere(possible)
        if not len(pairs):
            output.append((original, eligible))
            continue
        pair_scores = scores[tuple(pairs.T)]
        priority = pair_scores if pair_priority is None else pair_priority(added, pairs, pair_scores)
        chosen, used_camera = {}, set()
        for index in np.argsort(-priority, kind='stable'):
            proposal, image = pairs[index]
            if image not in used_camera and proposal not in chosen:
                # Keep separate nearby people when their proposed depths differ.
                duplicate = any(abs(depths[prev]-depths[proposal]) < .35
                                and iou[prev, image] >= .60 and iou[proposal, prev_image] >= .60
                                for prev, (_, prev_image) in chosen.items())
                if not duplicate:
                    chosen[proposal] = (pair_scores[index]+bonus, image)
                    used_camera.add(image)
        if not chosen:
            output.append((original, eligible))
            continue
        indices = np.asarray(sorted(chosen))
        if added_counts is not None:
            added_counts[len(output)] = len(indices)
        if selected_proposals is not None:
            selected_proposals[len(output)] = (indices, np.asarray([chosen[i][1] for i in indices]))
        detections = extra[2][indices].copy()
        detections[:, -1] = [chosen[i][0] for i in indices]
        output.append(((np.concatenate((original[0], extra[0][indices]), axis=0), original[1],
                        np.concatenate((original[2], detections), axis=0), original[3],
                        np.concatenate((original[4], extra[4][indices])), *original[5:]), eligible))
    return output


def trace_additions(frames, ids, rule, cutoff):
    added_counts = {}
    revised = apply_rule(frames, rule, added_counts)
    tracer = traced_matcher()
    counts = Counter()
    cases = []
    for index, extra_count in added_counts.items():
        match, _ = revised[index]
        first_added = len(match[2])-extra_count
        tracer['trace'].clear()
        tracer['compute_statistics_jit'](*match, cutoff, True)
        status = {box: kind for kind, _, box in tracer['trace'] if box >= first_added}
        for box in range(first_added, len(match[2])):
            if match[2][box, -1] < cutoff:
                continue
            best = float(match[0][box, match[3] == 0].max(initial=0.))
            result = status.get(box, 'ignored')
            if result == 'FP':
                if best > .50:
                    result = 'duplicate_or_assignment_conflict'
                elif best > .10:
                    result = 'partial_overlap'
                else:
                    result = 'low_or_zero_overlap'
            counts[result] += 1
            cases.append({'frame': ids[index], 'outcome': result, 'best_eligible_3d_iou': best,
                          'projected_bbox': match[2][box, :4].tolist(), 'score': float(match[2][box, -1])})
    return {'added_box_counts': dict(counts), 'added_boxes': cases}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--validation', type=Path, required=True)
    parser.add_argument('--holdout', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--point-support', action='store_true',
                        help='Evaluate minimum interior LiDAR count and vertical span')
    parser.add_argument('--trace-from', type=Path, nargs='+',
                        help='Trace the displayed additions of existing comparison reports on their original splits')
    args = parser.parse_args()
    output = args.output.resolve()
    if OUT not in output.parents or output.exists() or any(OUT not in p.resolve().parents for p in (args.validation, args.holdout)):
        parser.error('Use Song proposal caches and a new output under Song/outputs/three_class')
    cv2.setNumThreads(1)
    torch.set_num_threads(4)
    evaluator = ranking.functions()
    for name in ('image_box_overlap', 'compute_statistics_jit'):
        evaluator[name] = numba.njit(evaluator[name])
    rank_path = MODEL/'depth_ranking.json'
    rank_report = json.loads(rank_path.read_text())
    fit_path = MODEL/'robust_box_fit.json'
    fit_report = json.loads(fit_path.read_text())
    nms_path = ranking.SOURCE/'comparison.json'
    weights = MODEL/'refiner.pt'
    if (ranking.sha256(rank_path) != fit_report['prior_report_sha256']
            or ranking.sha256(nms_path) != rank_report['nms_report_sha256']
            or ranking.sha256(weights) != rank_report['checkpoint_sha256']):
        raise ValueError('Published input fingerprints differ')
    model, fit = ranking.restore(weights), ranking.restore_box_fit(fit_report)
    nms = json.loads(nms_path.read_text())
    policy = rank_report['selected_on_validation']
    rules, fields = (POINT_RULES, POINT_FIELDS) if args.point_support else (RULES, FIELDS)
    existing = {}
    for path in args.trace_from or ():
        if OUT not in path.resolve().parents:
            parser.error('Use existing reports from Song/outputs/three_class')
        source = json.loads(path.read_text())
        rule = source['selected_rule']
        existing[path.name] = (tuple(rule[key] for key in POINT_FIELDS if key in rule), source)
    report = {'schema': 'song_camera_guided_pedestrians_v1', 'difficulty': 'KITTI Moderate', 'iou_3d': .50,
              'published_center_fit_sha256': ranking.sha256(fit_path), 'score_threshold': policy['score_threshold']}
    for split, section, cache in (('val', 'validation', args.validation), ('holdout', 'holdout', args.holdout)):
        frames, result = prepare(split, cache, fit_report[section], nms, model, fit, policy, evaluator)
        print(f'[{section}] prepared {result["frames"]} frames', flush=True)
        baseline = ranking.summarize([(match, eligible) for match, eligible, _ in frames], evaluator, policy['score_threshold'])
        if baseline != fit_report[section]['candidate']:
            raise ValueError(f'Published result could not be reproduced for {split}')
        result['baseline'] = baseline
        if existing:
            indexes = (ranking.DATA/'ImageSets'/f'{split}.txt').read_text().split()
            result['added_box_audits'] = {}
            for name, (rule, previous) in existing.items():
                current = ranking.summarize(apply_rule(frames, rule), evaluator, policy['score_threshold'])
                if (current != previous[section]['candidate'] or result['inputs'] != previous[section]['inputs']):
                    raise ValueError(f'Failed to reproduce {name} on {section}')
                result['added_box_audits'][name] = trace_additions(frames, indexes, rule, policy['score_threshold'])
                print(f'[{section}] {name}: {result["added_box_audits"][name]["added_box_counts"]}', flush=True)
            report[section] = result
            continue
        trials = {}
        for rule in rules if split == 'val' else (selected,):
            trials[rule] = ranking.summarize(apply_rule(frames, rule), evaluator, policy['score_threshold'])
        if split == 'val':
            conservative = [rule for rule, score in trials.items() if score['fp'] <= baseline['fp']]
            selected = max(conservative or rules, key=lambda rule: (trials[rule]['3d_ap_r40_percent'], trials[rule]['f1']))
            result['grid'] = [{**dict(zip(fields, key, strict=True)), **value} for key, value in trials.items()]
            report['selected_rule'] = dict(zip(fields, selected, strict=True))
            report['met_validation_fp_budget'] = bool(conservative)
        result['candidate'] = trials[selected]
        report[section] = result
        print(f'[{section}] {result["proposal_audit"]}, baseline {baseline}, selected {result["candidate"]}', flush=True)
    with output.open('x') as stream:
        json.dump(report, stream, indent=2, allow_nan=False)
        stream.write('\n')


if __name__ == '__main__':
    main()
