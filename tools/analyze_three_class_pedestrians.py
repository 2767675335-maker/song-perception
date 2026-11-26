#!/usr/bin/env python3
"""Diagnose pedestrian errors in the saved three-class KITTI validation outputs."""
import argparse
from collections import Counter, defaultdict
import hashlib
import json
from pathlib import Path
import pickle

import numpy as np

from analyze_localization import center, iou, substitute
from analyze_vehicle_errors import traced_matcher
from analyze_vehicle_results import ROOT, functions, overlaps


DATA = ROOT/'data/processed/kitti_three_class_seed666'
RUN = ROOT/'external/OpenPCDet/output/custom_models/song_pointpillar_three_class/three_class_seed666'
PREDICTIONS = RUN/'eval/eval_with_train/epoch_80/val/result.pkl'
THRESHOLDS = (.1, .3, .5)
REVIEW_SCORE = .3
IOU = .5


def camera_boxes(annotations):
    # The saved camera dimensions are length, height, width. The CPU IoU
    # helper expects height, width, length followed by KITTI location and yaw.
    return {**annotations, 'boxes': np.column_stack((annotations['dimensions'][:, [1, 2, 0]],
                                                    annotations['location'], annotations['rotation_y']))}


def describe_miss(best_high, best_low):
    if best_high > IOU:
        return 'overlap_qualified_but_unmatched'
    if best_low > IOU:
        return 'overlap_qualified_below_score'
    if best_high > .1:
        return 'partial_overlap_at_display_score'
    return 'no_close_prediction_at_display_score'


def group_rates(groups):
    rows = []
    for name, counts in sorted(groups.items()):
        tp, fn = counts['TP'], counts['FN']
        rows.append({'group': name, 'tp': tp, 'fn': fn, 'recall': tp/(tp+fn)})
    return rows


def ap_r40(frames, eligible, evaluator):
    if eligible == 0:
        return None
    stats = evaluator['compute_statistics_jit']
    scores = np.concatenate([stats(*frame)[4] for frame in frames])
    thresholds = evaluator['get_thresholds'](scores, eligible)
    precision = np.zeros(41)
    for index, threshold in enumerate(thresholds):
        tp = fp = 0
        for frame in frames:
            matched, extra = stats(*frame, threshold, True)[:2]
            tp += matched
            fp += extra
        precision[index] = tp/(tp+fp) if tp+fp else 0.
    interpolated = np.maximum.accumulate(precision[::-1])[::-1]
    return float(evaluator['get_mAP_R40'](interpolated))


def analyze(infos, predictions, ordered_frames, median_dimensions):
    ground_truth = {row['point_cloud']['lidar_idx']: row['annos'] for row in infos}
    if (len(ground_truth) != len(infos) or len(ordered_frames) != len(ground_truth)
            or set(ordered_frames) != set(ground_truth)
            or [row['frame_id'] for row in predictions] != ordered_frames):
        raise ValueError('Ground truth, predictions and validation split must match')
    evaluator = functions()
    clean = evaluator['clean_data']
    matcher = traced_matcher()
    matches = matcher['compute_statistics_jit']
    totals = {score: Counter() for score in THRESHOLDS}
    groups = defaultdict(Counter)
    reasons, false_alarms = Counter(), Counter()
    oracle = Counter({'pairs': 0, 'center': 0, 'size': 0, 'yaw': 0})
    dimensions = {'prediction': [], 'label': []}
    size_prior_counts = np.zeros(3, dtype=int)
    original_frames, calibrated_frames = [], []
    eligible_total = 0
    for prediction in predictions:
        gt = camera_boxes(ground_truth[prediction['frame_id']])
        dt = camera_boxes(prediction)
        eligible, ignored_gt, ignored_dt, dc = clean(gt, dt, 1, 1)
        eligible_total += eligible
        overlap = overlaps(dt, gt)
        gt_data = np.column_stack((gt['bbox'], gt['alpha']))
        dt_data = np.column_stack((dt['bbox'], dt['alpha'], dt['score']))
        ignored_gt, ignored_dt = np.array(ignored_gt), np.array(ignored_dt)
        dont_care = np.array(dc).reshape(-1, 4)
        for threshold in THRESHOLDS:
            matcher['trace'].clear()
            counts = matches(overlap, gt_data, dt_data, ignored_gt, ignored_dt,
                             dont_care, 2, IOU, threshold, True)[:3]
            observed = Counter(kind for kind, _, _ in matcher['trace'])
            assert tuple(observed[kind] for kind in ('TP', 'FP', 'FN')) == counts
            totals[threshold].update(observed)
            if threshold == REVIEW_SCORE:
                trace = matcher['trace'].copy()

        valid_gt = np.flatnonzero(ignored_gt == 0)
        valid_dt = np.flatnonzero(ignored_dt == 0)
        high = valid_dt[dt['score'][valid_dt] >= REVIEW_SCORE]
        low = np.flatnonzero((ignored_dt == 0) & (dt['score'] < REVIEW_SCORE))
        adjusted_overlap = overlap
        if len(valid_dt):
            adjusted = dt['boxes'][valid_dt].copy()
            # Retain the geometric centre when changing box height.
            adjusted[:, 4] += (median_dimensions[0]-adjusted[:, 0])/2
            adjusted[:, :3] = median_dimensions
            adjusted_overlap = overlap.copy()
            adjusted_overlap[valid_dt] = overlaps({'name': dt['name'][valid_dt], 'boxes': adjusted}, gt)
        matching_args = (gt_data, dt_data, ignored_gt, ignored_dt, dont_care, 2, IOU)
        original_frames.append((overlap, *matching_args))
        calibrated_frames.append((adjusted_overlap, *matching_args))
        matcher['trace'].clear()
        size_prior_counts += matches(adjusted_overlap, gt_data, dt_data, ignored_gt, ignored_dt,
                                     dont_care, 2, IOU, REVIEW_SCORE, True)[:3]
        fp_indexes = {j for kind, _, j in trace if kind == 'FP'}
        for kind, i, j in trace:
            if kind == 'FP':
                same_class = gt['name'] == 'Pedestrian'
                best = overlap[j, same_class].max(initial=0.)
                false_alarms['overlap_above_0.1' if best > .1 else 'overlap_at_most_0.1'] += 1
                continue
            depth = float(gt['location'][i, 2])
            points = int(gt['num_points_in_gt'][i])
            depth_group = '20–40 m' if 20 <= depth < 40 else ('≥40 m' if depth >= 40 else '<20 m')
            point_group = 'unknown' if points < 0 else ('0–9' if points < 10 else ('10–29' if points < 30 else '≥30'))
            groups['相机深度', depth_group][kind] += 1
            groups['框内视野点数', point_group][kind] += 1
            groups['遮挡等级', str(int(gt['occluded'][i]))][kind] += 1
            if kind != 'FN':
                continue
            best_high = overlap[high, i].max(initial=0.)
            best_low = overlap[low, i].max(initial=0.)
            reason = describe_miss(best_high, best_low)
            reasons[reason] += 1
            if reason != 'partial_overlap_at_display_score':
                continue
            j = int(high[np.argmax(overlap[high, i])])
            pred_box, gt_box = dt['boxes'][j], gt['boxes'][i]
            if j not in fp_indexes or valid_gt[np.argmax(overlap[j, valid_gt])] != i:
                continue
            if np.linalg.norm(center(pred_box)-center(gt_box)) > 1.:
                continue
            oracle['pairs'] += 1
            dimensions['prediction'].append(pred_box[:3])
            dimensions['label'].append(gt_box[:3])
            for component in ('center', 'size', 'yaw'):
                corrected = substitute(pred_box, gt_box, component)
                oracle[component] += int(iou(corrected, gt_box) > IOU)

    scored = []
    for threshold, counts in totals.items():
        tp, fp, fn = [counts[kind] for kind in ('TP', 'FP', 'FN')]
        scored.append({'score': threshold, 'tp': tp, 'fp': fp, 'fn': fn,
                       'ignored_matches': eligible_total-tp-fn,
                       'precision': tp/(tp+fp) if tp+fp else None,
                       'recall': tp/(tp+fn) if tp+fn else None})
    assert sum(reasons.values()) == totals[REVIEW_SCORE]['FN']
    assert sum(false_alarms.values()) == totals[REVIEW_SCORE]['FP']
    tp, fp, fn = map(int, size_prior_counts)
    size_prior = {'training_median_hwl_m': median_dimensions.tolist(), 'score': REVIEW_SCORE,
                  'tp': tp, 'fp': fp, 'fn': fn, 'ignored_matches': eligible_total-tp-fn,
                  'precision': tp/(tp+fp) if tp+fp else None,
                  'recall': tp/(tp+fn) if tp+fn else None}
    paired_medians = {key: np.median(rows, axis=0).tolist() if rows else None
                      for key, rows in dimensions.items()}
    cpu_ap = {'original': ap_r40(original_frames, eligible_total, evaluator),
              'training_size_prior': ap_r40(calibrated_frames, eligible_total, evaluator)}
    return {'checkpoint_epoch': 80, 'frames': len(ordered_frames), 'difficulty': 'Moderate', 'iou_3d': IOU,
            'minimum_saved_score': THRESHOLDS[0], 'review_score': REVIEW_SCORE,
            'eligible_gt': eligible_total, 'fixed_score_metrics': scored,
            'recall_groups': group_rates(groups), 'miss_reasons': dict(reasons),
            'false_positive_overlap': dict(false_alarms), 'ground_truth_substitution': dict(oracle),
            'paired_median_hwl_m': paired_medians, 'training_size_prior_recheck': size_prior,
            'saved_predictions_cpu_3d_ap_r40_percent': cpu_ap}


def training_dimensions(validation_frames):
    frames = (DATA/'ImageSets/train.txt').read_text().split()
    with (DATA/'kitti_infos_train.pkl').open('rb') as source:
        infos = pickle.load(source)
    info_ids = {row['point_cloud']['lidar_idx'] for row in infos}
    if len(infos) != len(frames) or len(info_ids) != len(frames) or info_ids != set(frames):
        raise ValueError('Training metadata and split differ')
    if info_ids.intersection(validation_frames):
        raise ValueError('Training dimensions must come from a disjoint split')
    annotations = [row['annos'] for row in infos]
    dimensions = np.concatenate([row['dimensions'][row['name'] == 'Pedestrian'] for row in annotations])
    return np.median(dimensions[:, [1, 2, 0]], axis=0)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    if args.output.exists():
        parser.error('Use a new output file')
    with (DATA/'kitti_infos_val.pkl').open('rb') as source:
        infos = pickle.load(source)
    with PREDICTIONS.open('rb') as source:
        predictions = pickle.load(source)
    frames = (DATA/'ImageSets/val.txt').read_text().split()
    report = analyze(infos, predictions, frames, training_dimensions(frames))
    report['inputs'] = {str(path.relative_to(ROOT)): hashlib.sha256(path.read_bytes()).hexdigest()
                        for path in (PREDICTIONS, DATA/'ImageSets/val.txt', DATA/'ImageSets/train.txt',
                                     DATA/'kitti_infos_val.pkl', DATA/'kitti_infos_train.pkl')}
    with args.output.open('x', encoding='utf-8') as output:
        json.dump(report, output, ensure_ascii=False, indent=2)
        output.write('\n')
    print(args.output)


if __name__ == '__main__':
    main()
