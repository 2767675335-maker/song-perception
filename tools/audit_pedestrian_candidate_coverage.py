#!/usr/bin/env python3
"""Audit the best possible KITTI pedestrian recall from the existing proposal geometry."""
import argparse
import json
from pathlib import Path

import cv2
import numpy as np
from scipy.optimize import linear_sum_assignment

import evaluate_pedestrian_refinement as ranking
from evaluate_pedestrian_multiresolution_ranking import MODEL


def audit_split(split, nms, reference, evaluator):
    infos, _, candidates, _, ids, inputs = ranking.load_evaluation(split, nms)
    if inputs != reference['inputs']:
        raise ValueError(f'Prediction inputs changed for {split}')
    median = ranking.training_dimensions(ids)
    cases = []
    for info, row in zip(infos, candidates, strict=True):
        original = ranking.camera_boxes(ranking.resize_pedestrians(row, info, median, (0., 0., 1.)))
        truth = ranking.camera_boxes(info['annos'])
        count, ignored_gt, ignored_dt, _ = evaluator['clean_data'](truth, original, ranking.PED_ID, 1)
        gt_indices = np.flatnonzero(np.asarray(ignored_gt) == 0)
        prediction = np.asarray(ignored_dt) == 0
        if count != len(gt_indices):
            raise ValueError('Unexpected KITTI count')
        if not count:
            continue
        predicted = {key: original[key][prediction] for key in ('name', 'boxes')}
        targets = {key: truth[key][gt_indices] for key in predicted}
        overlap = ranking.overlaps(predicted, targets)
        best_iou = overlap.max(axis=0, initial=0.)
        valid = overlap > .50
        pred_idx, gt_idx = linear_sum_assignment(valid, maximize=True)
        pair_count = int(valid[pred_idx, gt_idx].sum())
        cases.append({'frame': row['frame_id'], 'targets': count, 'max_distinct_matches': pair_count,
                      'no_eligible_overlap': int((best_iou <= 0.).sum()),
                      'overlap_below_threshold': int(((best_iou > 0.) & (best_iou <= .50)).sum()),
                      'best_eligible_iou': best_iou.tolist()})
    counts = {field: sum(case[field] for case in cases)
              for field in ('targets', 'max_distinct_matches', 'no_eligible_overlap', 'overlap_below_threshold')}
    counts['conflicts_at_max_recall'] = counts['targets'] - counts['max_distinct_matches'] - counts[
        'no_eligible_overlap'] - counts['overlap_below_threshold']
    counts['max_recall'] = counts['max_distinct_matches']/counts['targets']
    counts['matched_by_published_rule'] = reference['candidate']['tp']
    counts['missed_by_published_rule'] = reference['candidate']['fn']
    counts['irrecoverable_with_fixed_geometry'] = counts['targets'] - counts['max_distinct_matches']
    if counts['targets'] != counts['matched_by_published_rule'] + counts['missed_by_published_rule']:
        raise ValueError('Ground-truth count differs from the published result')
    return {'frames': len(ids), 'inputs': inputs, 'totals': counts, 'positive_frames': cases}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    output = args.output.resolve()
    if ranking.OUT not in output.parents or output.exists():
        parser.error('Use a new output file under Song/outputs/three_class')
    cv2.setNumThreads(1)
    published = MODEL/'depth_ranking.json'
    report = json.loads(published.read_text())
    nms_path = ranking.SOURCE/'comparison.json'
    if ranking.sha256(nms_path) != report['nms_report_sha256']:
        raise ValueError('Published NMS inputs have changed')
    nms = json.loads(nms_path.read_text())
    evaluator = ranking.functions()
    result = {'difficulty': 'KITTI Moderate', 'iou_3d': .50,
              'published_ranking_sha256': ranking.sha256(published),
              'scope': 'Ground-truth-assisted maximum one-to-one matching of every eligible proposal before score ranking and deduplication.'}
    for split, key in (('val', 'validation'), ('holdout', 'holdout')):
        result[key] = audit_split(split, nms, report[key], evaluator)
        print(f'[{split}] {result[key]["totals"]}', flush=True)
    with output.open('x') as stream:
        json.dump(result, stream, indent=2, allow_nan=False)
        stream.write('\n')


if __name__ == '__main__':
    main()
