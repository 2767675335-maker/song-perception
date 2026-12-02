#!/usr/bin/env python3
"""Calibrate camera-supported scores and compare KITTI 3D detection operating points."""
import argparse
import json
from pathlib import Path

import numba
import numpy as np

from analyze_three_class_pedestrians import PREDICTIONS, ap_r40, camera_boxes, training_dimensions
from analyze_vehicle_results import functions, overlaps
from audit_perception_precision import camera_overlap, keep_detections, summary
from evaluate_three_class_holdout import load_split, resize_pedestrians
from run_three_class_holdout import CLASSES, ROOT


CAMERA = ROOT/'outputs/three_class/camera_corroboration'
HOLDOUT = ROOT/'outputs/three_class/holdout_epoch80/result.pkl'


def policy_mask(original, evidence, policy):
    keep = original + policy['camera_weight']*evidence >= policy['threshold']
    if 'lidar_threshold' in policy:
        keep |= original >= policy['lidar_threshold']
    return keep


def prepare(split, predictions_path, weight_lookup, camera_path=None, *, camera_score_floor=None):
    infos, predictions, ids, digest = load_split(split, predictions_path)
    camera = json.loads((camera_path or CAMERA/f'{split}.json').read_text())['frames']
    if list(camera) != ids:
        raise ValueError('Camera and LiDAR frame IDs differ')
    dimensions = training_dimensions(ids)
    evaluator = functions()
    stats = evaluator['compute_statistics_jit']
    stats.__globals__['image_box_overlap'] = numba.njit(stats.__globals__['image_box_overlap'])
    evaluator['compute_statistics_jit'] = numba.njit(stats)
    data = {category: {length: [] for length in lengths} for category, lengths in weight_lookup.items()}
    for info, prediction in zip(infos, predictions, strict=True):
        gt = camera_boxes(info['annos'])
        gt_data = np.column_stack((gt['bbox'], gt['alpha']))
        yolo = camera[prediction['frame_id']]
        if camera_score_floor is not None:
            yolo = [box for box in yolo if box['score'] >= camera_score_floor]
        base = camera_boxes(prediction)
        base_iou = overlaps(base, gt)
        evidence = camera_overlap(base['bbox'], base['name'], yolo, score_weighted=True)
        support = camera_overlap(base['bbox'], base['name'], yolo)
        for length in set().union(*weight_lookup.values()):
            candidate = base if not length else camera_boxes(resize_pedestrians(prediction, info, dimensions, (0., 0., length)))
            matrix = base_iou
            if length:
                rows = base['name'] == 'Pedestrian'
                matrix = base_iou.copy()
                matrix[rows] = overlaps({'name': candidate['name'][rows], 'boxes': candidate['boxes'][rows]}, gt)
            for index, category in enumerate(CLASSES):
                if category not in data or length not in data[category]:
                    continue
                eligible, ig, idt, dc = evaluator['clean_data'](gt, candidate, index, 1)
                dt_data = np.column_stack((candidate['bbox'], candidate['alpha'], candidate['score']))
                match = (matrix, gt_data, dt_data, np.asarray(ig, dtype=np.int64), np.asarray(idt, dtype=np.int64),
                         np.asarray(dc, dtype=np.float64).reshape(-1, 4), 2, .70 if category == 'Car' else .50)
                data[category][length].append((match, eligible, evidence, support, candidate['name']))
    return data, evaluator, len(ids), digest


def operating_point(frames, category, weight, threshold, evaluator, prior_policy=None, rank=False, joint=None):
    stats = evaluator['compute_statistics_jit']
    counts = np.zeros(3, dtype=np.int64)
    ranked = []
    eligible = 0
    for match, gt_count, evidence, support, names in frames:
        det_data = match[2]
        original = det_data[:, -1]
        scores = original + weight*evidence
        chosen = names == category
        accepted = scores >= threshold
        if prior_policy is not None:
            accepted = keep_detections(original, support, prior_policy)
        keep = np.where(chosen, accepted, original >= .30)
        if joint is not None:
            for label, config in joint.items():
                selected = names == label
                keep[selected] = policy_mask(original[selected], evidence[selected], config)
        filtered = det_data.copy()
        filtered[:, -1] = np.where(keep, scores, -1.)
        counts += stats(*match[:2], filtered, *match[3:], 0., True)[:3]
        if rank:
            # AP integrates the reranked detections over all scores in the saved pool.
            ordered = det_data.copy()
            ordered[:, -1] = np.where(chosen, scores, original)
            ranked.append((*match[:2], ordered, *match[3:]))
            eligible += gt_count
    report = summary(counts)
    report['f1'] = 2*report['tp']/max(1, 2*report['tp']+report['fp']+report['fn'])
    if rank:
        report['3d_ap_r40_percent'] = ap_r40(ranked, eligible, evaluator)
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    if args.output.exists():
        parser.error('Choose a new output file')
    lengths = {category: {0., .5, 1.} if category == 'Pedestrian' else {0.} for category in CLASSES}
    validation, evaluator, val_count, val_hash = prepare('val', PREDICTIONS, lengths)
    old = json.loads((CAMERA/'audit_final.json').read_text())
    chosen, val_results = {}, {}
    for category, entries in validation.items():
        reference_mode = 'threshold_only' if category == 'Cyclist' else 'camera_supported'
        previous = old['policies'][category][reference_mode]
        policy = (previous['confirmed_threshold'], previous['standalone_threshold'], previous['camera_iou'])
        reference = operating_point(entries[0.], category, 0., .3, evaluator, prior_policy=policy)
        trials = []
        for length, frames in sorted(entries.items()):
            for weight in (0., .15, .25, .5, .75, 1., 1.5):
                for threshold in np.arange(.30, 1.051, .05).round(2):
                    point = operating_point(frames, category, weight, threshold, evaluator)
                    trials.append(((length, weight, float(threshold)), point))
        # Prefer a validation result with no more misses or false positives than the old browser mode.
        pareto = [entry for entry in trials if entry[1]['fn'] <= reference['fn'] and entry[1]['fp'] <= reference['fp']]
        # Include the existing threshold-only operating point for cyclists when
        # the objective prioritizes both errors over precision alone.
        best, result = max(pareto or trials, key=lambda entry: (entry[1]['f1'], -entry[1]['fp']))
        chosen[category] = dict(zip(('length_blend', 'camera_weight', 'threshold'), best, strict=True))
        val_results[category] = {'reference_mode': reference_mode, 'reference': reference,
                                 'balanced': result, 'matched_both_validation_constraints': bool(pareto)}
    print('[validation selected]', chosen, flush=True)

    holdout, evaluator, held_count, held_hash = prepare('holdout', HOLDOUT, {
        category: {0., config['length_blend']} for category, config in chosen.items()})
    results = {}
    for category, config in chosen.items():
        length, weight, threshold = (config[key] for key in ('length_blend', 'camera_weight', 'threshold'))
        previous = old['policies'][category]['camera_supported']
        policy = (previous['confirmed_threshold'], previous['standalone_threshold'], previous['camera_iou'])
        results[category] = {
            'original': operating_point(holdout[category][0.], category, 0., .30, evaluator, rank=True),
            'previous': operating_point(holdout[category][0.], category, 0., .30, evaluator, prior_policy=policy),
            'threshold_only': operating_point(holdout[category][0.], category, 0.,
                                              old['policies'][category]['threshold_only']['standalone_threshold'], evaluator),
            'balanced': operating_point(holdout[category][length], category, weight, threshold, evaluator, rank=True, joint=chosen),
        }
    with args.output.open('x', encoding='utf-8') as output:
        json.dump({'val_frames': val_count, 'holdout_frames': held_count, 'val_predictions_sha256': val_hash,
                   'holdout_predictions_sha256': held_hash, 'policies': chosen, 'validation_selection': val_results,
                   'holdout': results,
                   'previous_joint_modes': old['holdout'],
                   'selection': 'Validation F1 with preference for candidates reducing both errors versus earlier camera assistance. Each class is evaluated separately.',
                   'holdout_reuse': 'The same holdout was previously used for earlier experiments.'}, output, indent=2)
        output.write('\n')


if __name__ == '__main__':
    main()
