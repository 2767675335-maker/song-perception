#!/usr/bin/env python3
"""Compare projected overlap and oriented 3D overlap for pedestrian deduplication."""
import argparse
from itertools import product
import json
from pathlib import Path

import cv2
import numba
import numpy as np
import torch

import evaluate_pedestrian_refinement as ranking
from evaluate_pedestrian_multiresolution_ranking import MODEL, select_threshold


REFERENCE = ('projection', 0.)
RULES = (REFERENCE, *product(('3d', 'either', 'both'), (.10, .20, .30, .40)))


def prepare_split(split, checkpoint, expected, nms, evaluator, baseline):
    infos, original, merged, camera, ids, inputs = ranking.load_evaluation(split, nms)
    if inputs != expected['inputs']:
        raise ValueError(f'{split} predictions differ from the published evaluation')
    dims = ranking.training_dimensions(ids)
    _, data = ranking.evaluated_frames(infos, original, merged, camera, ranking.dataset_features(merged),
                                       checkpoint, dims, evaluator, (0.,))
    frames = []
    for frame in data[0.]:
        (match, eligible), support, quality, _, source, selected, _, corrected = frame
        depth = source['location'][selected, 2]
        weights = ranking.pedestrian_quality_weight(baseline['quality_weight'], baseline['depth_quality_shift'], depth)
        scores = match[2][selected, -1] + baseline['camera_weight']*support[selected] + weights*quality[selected]
        projected = source['bbox'][selected]
        projection_pairs = ((ranking.image_box_ious(projected, projected) >= .60)
                            & (np.abs(depth[:, None]-depth) <= .55))
        boxes = ranking.camera_boxes(corrected)
        pedestrian_boxes = {key: boxes[key][selected] for key in ('name', 'boxes')}
        overlap_3d = ranking.overlaps(pedestrian_boxes, pedestrian_boxes)
        frames.append((match, eligible, selected, scores, projection_pairs, overlap_3d))
    return frames, ids, inputs


def rank(frames, rule):
    mode, iou = rule
    result = []
    for match, eligible, selected, scores, projection, overlap_3d in frames:
        similar = overlap_3d >= iou
        if mode == 'projection':
            similar = projection
        elif mode == 'either':
            similar |= projection
        elif mode == 'both':
            similar &= projection
        detections = match[2].copy()
        detections[selected, -1] = ranking.greedy_duplicate_scores(similar, scores)
        result.append(((*match[:2], detections, *match[3:]), eligible))
    return result


def check_baseline(measured, expected):
    if any(measured[key] != expected[key] for key in ('tp', 'fp', 'fn', '3d_ap_r40_percent')):
        raise ValueError(f'Published baseline did not reproduce: {measured}')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', required=True, type=Path)
    args = parser.parse_args()
    output = args.output.resolve()
    if ranking.OUT not in output.parents or output.exists():
        parser.error('Use a new file under Song/outputs/three_class')
    torch.set_num_threads(4)
    cv2.setNumThreads(1)
    prior = MODEL/'depth_ranking.json'
    reference = json.loads(prior.read_text())
    nms_path = ranking.SOURCE/'comparison.json'
    weights = MODEL/'refiner.pt'
    if (ranking.sha256(weights) != reference['checkpoint_sha256']
            or ranking.sha256(nms_path) != reference['nms_report_sha256']):
        raise ValueError('The published ranker inputs have changed')
    baseline = reference['selected_on_validation']
    nms = json.loads(nms_path.read_text())
    evaluator = ranking.functions()
    for name in ('image_box_overlap', 'compute_statistics_jit'):
        evaluator[name] = numba.njit(evaluator[name])
    checkpoint = ranking.restore(weights)

    def evaluate(split, rules, thresholds):
        section = 'validation' if split == 'val' else split
        expected = reference[section]
        frames, ids, inputs = prepare_split(split, checkpoint, expected, nms, evaluator, baseline)
        results = {}
        for rule in rules:
            ordered = rank(frames, rule)
            threshold = thresholds.get(rule)
            if threshold is None:
                threshold = select_threshold(ordered, evaluator, expected['candidate'])
            results[rule] = {'threshold': threshold, **ranking.summarize(ordered, evaluator, threshold)}
            print(f'[{split}] {rule} {results[rule]["3d_ap_r40_percent"]:.2f}', flush=True)
        check_baseline(results[REFERENCE], expected['candidate'])
        return results, ids, inputs

    validation, val_ids, val_inputs = evaluate('val', RULES, {REFERENCE: baseline['score_threshold']})
    selected = max(RULES[1:], key=lambda rule: (validation[rule]['3d_ap_r40_percent'], validation[rule]['f1']))
    print(f'[validation] selected {selected}', flush=True)
    thresholds = {rule: validation[rule]['threshold'] for rule in (REFERENCE, selected)}
    holdout, hold_ids, hold_inputs = evaluate('holdout', tuple(thresholds), thresholds)
    if set(val_ids).intersection(hold_ids):
        raise ValueError('Validation and holdout contain the same frame')
    report = {
        'schema': 'song_pedestrian_duplicate_geometry_v1',
        'difficulty': 'KITTI Moderate', 'iou_3d': .50,
        'prior_report_sha256': ranking.sha256(prior),
        'selected_rule': {'mode': selected[0], 'deduplication_iou_3d': selected[1]},
        'validation': {'frames': len(val_ids), 'inputs': val_inputs, 'baseline': validation[REFERENCE],
                       'candidate': validation[selected],
                       'grid': [{'mode': rule[0], 'deduplication_iou_3d': rule[1], **metrics}
                                for rule, metrics in validation.items()]},
        'holdout': {'frames': len(hold_ids), 'inputs': hold_inputs, 'baseline': holdout[REFERENCE],
                    'candidate': holdout[selected]},
        'scope': 'Previously used drive-disjoint holdout. Fixed scores and box geometry before deduplication.',
    }
    with output.open('x') as stream:
        json.dump(report, stream, indent=2, allow_nan=False)
        stream.write('\n')
    print(json.dumps(report['holdout'], indent=2), flush=True)


if __name__ == '__main__':
    main()
