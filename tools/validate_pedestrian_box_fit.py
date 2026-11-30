#!/usr/bin/env python3
"""Verify the deployed pedestrian center correction on both entire KITTI splits."""
import argparse
from collections import defaultdict
import csv
import json
from pathlib import Path

import cv2
import numba
import numpy as np
import torch

import evaluate_pedestrian_refinement as ranking
from evaluate_added_pedestrians import merge_frame
from evaluate_pedestrian_multiresolution_ranking import MODEL


def evaluate(split, nms, model, rule, fit, reference, evaluator, drives=None):
    infos, base, _, cameras, ids, fingerprints = ranking.load_evaluation(split, nms)
    _, alternatives, _, _ = ranking.load_split(split, ranking.SOURCE/f'{split}_{nms["selected_alternative"]}.pkl')
    if reference['inputs'] != fingerprints:
        raise ValueError(f'Unexpected inputs in {split}')
    dimensions = ranking.training_dimensions(ids)
    matches = []
    drive_counts = defaultdict(lambda: np.zeros((2, 3), dtype=int))
    for i, (info, original, alternative, camera) in enumerate(zip(infos, base, alternatives, cameras, strict=True), 1):
        point_file = ranking.DATA/'training/velodyne'/f"{original['frame_id']}.bin"
        points = np.fromfile(point_file, dtype=np.float32).reshape(-1, 4)
        projected, indices, scores, _ = ranking.refined_pedestrian_frame(
            original, alternative, points, camera, model, rule, info, dimensions, fit)
        original_count = len(original['name'])
        other = original['name'] != ranking.PED
        for name in ('bbox', 'location', 'boxes_lidar', 'rotation_y', 'dimensions', 'score'):
            if not np.array_equal(original[name][other], projected[name][:original_count][other]):
                raise ValueError(f'Non-pedestrian output changed for {original["frame_id"]}')
        gt = ranking.camera_boxes(info['annos'])
        detection_scores = projected['score'].astype(float)
        detection_scores[indices] = scores
        gt_data = np.column_stack((gt['bbox'], gt['alpha']))
        fitted_match = ranking.make_match(projected, gt, gt_data, detection_scores, evaluator)
        matches.append(fitted_match)
        if drives is not None:
            merged = merge_frame(original, alternative)
            baseline = ranking.resize_pedestrians(merged, info, dimensions, (0., 0., 1.))
            baseline_match, _ = ranking.make_match(baseline, gt, gt_data, detection_scores, evaluator)
            current = drive_counts[drives[original['frame_id']]]
            for index, match in enumerate((baseline_match, fitted_match[0])):
                current[index] += evaluator['compute_statistics_jit'](*match, rule['score_threshold'], True)[:3]
        if i % 300 == 0 or i == len(ids):
            print(f'[runtime] {split} {i}/{len(ids)}', flush=True)
    actual = ranking.summarize(matches, evaluator, rule['score_threshold'])
    if actual != reference['candidate']:
        raise ValueError(f'Deployed {split} result does not match the evaluated candidate: {actual}')
    evaluator_r11 = {**evaluator, 'get_mAP_R40': lambda curve: float(curve[::4].mean()*100)}
    ap11 = ranking.summarize(matches, evaluator_r11, rule['score_threshold'])['3d_ap_r40_percent']
    result = {'frames': len(ids), 'inputs': fingerprints, 'metrics': actual, '3d_ap_r11_percent': ap11}
    if drives is not None:
        combined = np.stack(list(drive_counts.values())).sum(axis=0)
        keys = ('tp', 'fp', 'fn')
        for row, key in zip(combined, ('baseline', 'candidate'), strict=True):
            if list(row) != [reference[key][metric] for metric in keys]:
                raise ValueError(f'Per-drive totals differ from the verified {key} counts')
        result['by_drive'] = {drive: {key: ranking.summary(row) for key, row in
                                    zip(('baseline', 'candidate'), counts, strict=True)}
                              for drive, counts in sorted(drive_counts.items())}
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--by-drive', action='store_true', help='Audit baseline and revised counts by KITTI drive')
    args = parser.parse_args()
    path = args.output.resolve()
    if ranking.OUT not in path.parents or path.exists():
        parser.error('Use a new output under Song/outputs/three_class')
    torch.set_num_threads(4)
    cv2.setNumThreads(1)
    report_path = MODEL/'robust_box_fit.json'
    report = json.loads(report_path.read_text())
    ranking_path = MODEL/'depth_ranking.json'
    previous = json.loads(ranking_path.read_text())
    weights = MODEL/'refiner.pt'
    nms_path = ranking.SOURCE/'comparison.json'
    if (ranking.sha256(ranking_path) != report['prior_report_sha256']
            or ranking.sha256(weights) != previous['checkpoint_sha256']
            or ranking.sha256(nms_path) != previous['nms_report_sha256']):
        raise ValueError('Invalid pedestrian ranker inputs')
    nms = json.loads(nms_path.read_text())
    model = ranking.restore(weights)
    fit = ranking.restore_box_fit(report)
    rule = previous['selected_on_validation']
    evaluator = ranking.functions()
    for name in ('image_box_overlap', 'compute_statistics_jit'):
        evaluator[name] = numba.njit(evaluator[name])
    output = {'box_fit_sha256': ranking.sha256(report_path), 'score_checkpoint_sha256': ranking.sha256(weights),
              'task': 'pedestrian detection', 'difficulty': 'KITTI Moderate', 'iou_3d': .50,
              'scope': 'Runtime replay from frozen detector proposals, LiDAR point clouds and YOLO predictions.'}
    drives = None
    if args.by_drive:
        mapping = ranking.ROOT/'outputs/sequence_audit/current_split/frame_mapping.csv'
        assignment = json.loads((ranking.ROOT/'data/processed/kitti_sequence_seed666/experiment.json').read_text())
        with mapping.open(newline='') as stream:
            drives = {row['object_id']: row['drive'] for row in csv.DictReader(stream)}
        for split in ('val', 'holdout'):
            ids = (ranking.DATA/'ImageSets'/f'{split}.txt').read_text().split()
            if any(assignment['drive_assignment'].get(drives.get(frame)) != split for frame in ids):
                raise ValueError(f'Unexpected KITTI drive mapping for {split}')
        output['frame_mapping_sha256'] = ranking.sha256(mapping)
    for split, section in (('val', 'validation'), ('holdout', 'holdout')):
        output[section] = evaluate(split, nms, model, rule, fit, report[section], evaluator, drives)
    with path.open('x') as stream:
        json.dump(output, stream, indent=2, allow_nan=False)
        stream.write('\n')
    print(json.dumps({section: output[section]['metrics'] for section in ('validation', 'holdout')}, indent=2))


if __name__ == '__main__':
    main()
