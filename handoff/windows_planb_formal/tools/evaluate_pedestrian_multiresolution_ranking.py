#!/usr/bin/env python3
"""Evaluate multiresolution image evidence with the frozen pedestrian ranker."""
import argparse
from itertools import product
import json
import math
from pathlib import Path

import cv2
import numba
import numpy as np
import torch

import evaluate_pedestrian_refinement as ranking


MODEL = ranking.OUT/'pedestrian_refinement_v1/fit_camera_adjusted'
BASELINE = (0., 0.)
RULES = tuple(product((0., .25, .50, .75, 1.), (0., .25, .50, 1.)))
RULE_FIELDS = ('secondary_camera_weight', 'rival_camera_weight')


def prepare_split(split, checkpoint, reference, nms, evaluator):
    infos, original, merged, camera, ids, fingerprints = ranking.load_evaluation(split, nms)
    if fingerprints != reference['inputs']:
        raise ValueError(f'{split} predictions differ from the published evaluation')
    secondary_path = ranking.CAMERA/'yolo_imgsz1024'/f'{split}.json'
    secondary = json.loads(secondary_path.read_text())
    if (secondary['split'] != split or secondary['imgsz'] != 1024 or list(secondary['frames']) != ids
            or secondary['weights_sha256'] != ranking.sha256(ranking.WEIGHTS)):
        raise ValueError(f'Invalid secondary camera predictions for {split}')
    dimensions = ranking.training_dimensions(ids)
    _, prepared = ranking.evaluated_frames(infos, original, merged, camera, ranking.dataset_features(merged),
                                           checkpoint, dimensions, evaluator, (0.,))
    result = []
    for frame_id, frame in zip(ids, prepared[0.], strict=True):
        _, primary_support, _, rivals, source, selected, _, _ = frame
        image = secondary['frames'][frame_id]
        boxes = source['bbox'][selected]
        second = ranking.camera_overlap(boxes, source['name'][selected], image, score_weighted=True)
        other = [row for row in image if row['category'] != ranking.PED_ID and row['score'] >= .25]
        rival_support = rivals[selected]
        if len(selected) and other:
            second_rival = (ranking.image_box_ious(boxes, np.asarray([row['bbox'] for row in other]))
                            * np.asarray([row['score'] for row in other])).max(axis=1)
            rival_support = np.maximum(rival_support, second_rival)
        result.append((frame, np.maximum(second-primary_support[selected], 0.), rival_support))
    return result, {**fingerprints, 'secondary_camera_sha256': ranking.sha256(secondary_path)}, ids


def apply_rule(frames, rule, baseline):
    secondary_weight, rival_weight = rule
    ranked = []
    for frame, secondary_gain, rival_support in frames:
        if rule == BASELINE:
            ranked.append(ranking.rerank(frame, baseline['camera_weight'], baseline['quality_weight'],
                                         0., 0., baseline['depth_quality_shift']))
            continue
        (match, eligible), support, quality, _, source, selected, _, _ = frame
        depth = source['location'][selected, 2]
        weights = ranking.pedestrian_quality_weight(baseline['quality_weight'], baseline['depth_quality_shift'], depth)
        camera_evidence = support[selected] + secondary_weight*secondary_gain
        conflict = np.maximum(rival_support-camera_evidence, 0.)
        scores = match[2][selected, -1] + baseline['camera_weight']*camera_evidence + weights*quality[selected]
        scores -= rival_weight*conflict
        detections = match[2].copy()
        detections[selected, -1] = ranking.suppress_duplicate_scores(source, selected, scores)
        ranked.append(((*match[:2], detections, *match[3:]), eligible))
    return ranked


def select_threshold(frames, evaluator, reference):
    matcher = evaluator['compute_statistics_jit']
    matches = [frame[0] for frame in frames]
    fp_budget = reference['fp']
    max_score = max(match[2][:, -1].max(initial=0.) for match in matches)
    feasible = []
    # Some deduplication rules need a stricter cutoff to meet the false-positive budget.
    for step in range(170, max(171, math.floor(max_score*200)+2)):
        score = step/200
        tp, fp, _ = np.sum([matcher(*match, score, True)[:3] for match in matches], axis=0)
        if fp <= fp_budget:
            feasible.append((tp, -fp, score))
    return float(max(feasible)[-1])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', required=True, type=Path)
    args = parser.parse_args()
    output = args.output.resolve()
    if ranking.OUT not in output.parents or output.exists():
        parser.error('Use a new file under Song/outputs/three_class')
    torch.set_num_threads(4)
    cv2.setNumThreads(1)
    previous_path = MODEL/'depth_ranking.json'
    previous = json.loads(previous_path.read_text())
    nms_path = ranking.SOURCE/'comparison.json'
    weights = MODEL/'refiner.pt'
    if (ranking.sha256(weights) != previous['checkpoint_sha256']
            or ranking.sha256(nms_path) != previous['nms_report_sha256']):
        raise ValueError('The published ranker inputs have changed')
    baseline = previous['selected_on_validation']
    nms = json.loads(nms_path.read_text())
    evaluator = ranking.functions()
    for name in ('image_box_overlap', 'compute_statistics_jit'):
        evaluator[name] = numba.njit(evaluator[name])
    checkpoint = ranking.restore(weights)

    val, val_inputs, validation_ids = prepare_split('val', checkpoint, previous['validation'], nms, evaluator)
    cutoff = baseline['score_threshold']
    trials = {}
    for rule in RULES:
        ordered = apply_rule(val, rule, baseline)
        threshold = cutoff if rule == BASELINE else select_threshold(ordered, evaluator, previous['validation']['candidate'])
        trials[rule] = {'threshold': threshold, **ranking.summarize(ordered, evaluator, threshold)}
        print(f'[validation] {rule} AP_R40 {trials[rule]["3d_ap_r40_percent"]:.2f}', flush=True)
    if any(trials[BASELINE][key] != previous['validation']['candidate'][key]
           for key in ('tp', 'fp', 'fn', '3d_ap_r40_percent')):
        raise ValueError('Failed to reproduce the validation baseline')
    selected = max(RULES[1:], key=lambda key: (trials[key]['3d_ap_r40_percent'], trials[key]['f1'], -sum(key)))
    print(f'[validation] selected {selected}', flush=True)
    del val, ordered
    holdout, holdout_inputs, holdout_ids = prepare_split('holdout', checkpoint, previous['holdout'], nms, evaluator)
    if set(validation_ids).intersection(holdout_ids):
        raise ValueError('Validation and holdout contain the same frame')
    old = ranking.summarize(apply_rule(holdout, BASELINE, baseline), evaluator, cutoff)
    candidate = ranking.summarize(apply_rule(holdout, selected, baseline), evaluator, trials[selected]['threshold'])
    if any(old[key] != previous['holdout']['candidate'][key] for key in ('tp', 'fp', 'fn', '3d_ap_r40_percent')):
        raise ValueError('Failed to reproduce the holdout baseline')
    report = {
        'schema': 'song_pedestrian_multiresolution_ranking_v1',
        'difficulty': 'KITTI Moderate', 'iou_3d': .50,
        'prior_report_sha256': ranking.sha256(previous_path),
        'selected_rule': dict(zip(RULE_FIELDS, selected, strict=True)),
        'validation': {'frames': len(validation_ids), 'inputs': val_inputs, 'baseline': trials[BASELINE],
                       'candidate': trials[selected],
                       'grid': [{**dict(zip(RULE_FIELDS, key, strict=True)), **value} for key, value in trials.items()]},
        'holdout': {'frames': len(holdout_ids), 'inputs': holdout_inputs,
                    'baseline': {'threshold': cutoff, **old}, 'candidate': {'threshold': trials[selected]['threshold'], **candidate}},
        'scope': 'Previously used drive-disjoint holdout. Fixed candidate pool, 3D geometry and learned quality scores.',
    }
    with output.open('x') as stream:
        json.dump(report, stream, indent=2, allow_nan=False)
        stream.write('\n')
    print(json.dumps(report['holdout'], indent=2), flush=True)


if __name__ == '__main__':
    main()
