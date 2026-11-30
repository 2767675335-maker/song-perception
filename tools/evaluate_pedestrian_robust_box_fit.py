#!/usr/bin/env python3
"""Fit robust local-box residuals on the training split and validate the resulting geometry."""
import argparse
from itertools import product
import json
from pathlib import Path

import cv2
import numba
import numpy as np
import torch

import evaluate_pedestrian_refinement as ranking
from evaluate_pedestrian_duplicate_geometry import check_baseline
from evaluate_pedestrian_multiresolution_ranking import MODEL


BASE = ('none', 0.)
RULES = (BASE, *product(('center', 'size', 'both'), (.30, .60, 1.)))


def fit(training):
    features, residuals, iou, _ = (tensor.numpy() for tensor in training)
    # The last features are point quantiles, box size, depth, score and 2D alignment.
    # The first 128 are point-density bins, which the existing quality model still uses.
    selected = (iou >= .20) & (iou <= .85)
    features = features[selected, ranking.BOX_FIT_FEATURE_START:]
    targets = residuals[selected]
    mean = features.mean(axis=0)
    scale = features.std(axis=0).clip(.05)
    x = np.column_stack((np.ones(len(features)), ((features-mean)/scale).clip(-6., 6.)))
    base_weight = .25 + np.maximum(1.-abs(iou[selected]-.50)/.35, 0.)
    penalties = np.diag(np.r_[.01, np.full(x.shape[1]-1, 12.)])
    coefficients = np.zeros((x.shape[1], targets.shape[1]))
    for column, target in enumerate(targets.T):
        estimate = np.zeros(x.shape[1])
        for _ in range(8):
            residual = np.abs(target-x @ estimate)
            weight = base_weight*np.minimum(1., .10/np.maximum(residual, 1.e-6))
            weighted = x.T*weight
            estimate = np.linalg.solve(weighted @ x+penalties, weighted @ target)
        coefficients[:, column] = estimate
    return (mean, scale, coefficients), int(selected.sum())


def evaluate_split(split, reference, nms, evaluator, model, rule, geometry, configs):
    infos, original, merged, camera, ids, inputs = ranking.load_evaluation(split, nms)
    if inputs != reference['inputs']:
        raise ValueError(f'Prediction inputs changed on {split}')
    descriptors = ranking.dataset_features(merged)
    size = ranking.training_dimensions(ids)
    _, frames = ranking.evaluated_frames(infos, original, merged, camera, descriptors,
                                         model, size, evaluator, (0.,))
    results = {config: [] for config in configs}
    for info, frame, features, detections in zip(infos, frames[0.], descriptors, camera, strict=True):
        result = ranking.rerank(frame, rule['camera_weight'], rule['quality_weight'], 0., 0., rule['depth_quality_shift'])
        results[BASE].append(result)
        match, eligible = result
        _, _, _, _, raw, all_pedestrians, _, adjusted = frame
        if not len(all_pedestrians):
            for config in configs[1:]:
                results[config].append(result)
            continue
        active = match[2][all_pedestrians, -1] >= 0.
        indices = all_pedestrians[active]
        descriptors_with_camera = ranking.with_camera_features(features, raw, detections)
        gt = ranking.camera_boxes(info['annos'])
        for config in configs[1:]:
            changed = ranking.correct_pedestrian_boxes(raw, indices, adjusted, descriptors_with_camera[active],
                                                      geometry, *config)
            updated = ranking.projected_camera_row(adjusted, indices, changed, info)
            updated_camera = ranking.camera_boxes(updated)
            overlaps = match[0].copy()
            overlaps[indices] = ranking.overlaps({key: updated_camera[key][indices] for key in ('name', 'boxes')}, gt)
            data = match[2].copy()
            data[indices, :5] = np.column_stack((updated['bbox'][indices], updated['alpha'][indices]))
            flags = match[4].copy()
            flags[indices] = (np.abs(updated['bbox'][indices, 3]-updated['bbox'][indices, 1]) < 25).astype(int)
            results[config].append(((overlaps, match[1], data, match[3], flags, *match[5:]), eligible))
    metrics = {config: ranking.summarize(items, evaluator, rule['score_threshold']) for config, items in results.items()}
    check_baseline(metrics[BASE], reference['candidate'])
    for config, metric in metrics.items():
        print(f'[{split}] {config} AP_R40 {metric["3d_ap_r40_percent"]:.2f}', flush=True)
    return metrics, ids, inputs


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    output = args.output.resolve()
    if ranking.OUT not in output.parents or output.exists():
        parser.error('Use a new output under Song/outputs/three_class')
    cv2.setNumThreads(1)
    torch.set_num_threads(4)
    path = MODEL/'depth_ranking.json'
    reference = json.loads(path.read_text())
    nms_path = ranking.SOURCE/'comparison.json'
    weights = MODEL/'refiner.pt'
    if (ranking.sha256(weights) != reference['checkpoint_sha256']
            or ranking.sha256(nms_path) != reference['nms_report_sha256']):
        raise ValueError('Published model inputs have changed')
    model = ranking.restore(weights)
    rule = reference['selected_on_validation']
    nms = json.loads(nms_path.read_text())
    evaluator = ranking.functions()
    for name in ('image_box_overlap', 'compute_statistics_jit'):
        evaluator[name] = numba.njit(evaluator[name])
    train_proposals = MODEL.parent/'train_proposals.pkl'
    train_camera = MODEL.parent/'train_camera.json'
    training = ranking.prepare_training(train_proposals, train_camera, score_adjusted_boxes=True)
    geometry, train_count = fit(training)
    validation, val_ids, val_inputs = evaluate_split('val', reference['validation'], nms, evaluator, model, rule,
                                                      geometry, RULES)
    selected = max(RULES[1:], key=lambda key: (validation[key]['3d_ap_r40_percent'], validation[key]['f1']))
    print(f'[validation] selected {selected}', flush=True)
    holdout, hold_ids, hold_inputs = evaluate_split('holdout', reference['holdout'], nms, evaluator, model, rule,
                                                      geometry, (BASE, selected))
    if set(val_ids).intersection(hold_ids):
        raise ValueError('Validation and holdout contain the same frame')
    mean, scale, coefficients = geometry
    report = {'schema': 'song_pedestrian_robust_box_fit_v1', 'prior_report_sha256': ranking.sha256(path),
              'difficulty': 'KITTI Moderate', 'iou_3d': .50,
              'train_proposals_sha256': ranking.sha256(train_proposals), 'train_camera_sha256': ranking.sha256(train_camera),
              'training_candidates': train_count, 'quality_cutoff': rule['score_threshold'],
              'selected_rule': {'box_components': selected[0], 'blend': selected[1]},
              'regressor': {'mean': mean.tolist(), 'scale': scale.tolist(), 'coefficients': coefficients.tolist()},
              'validation': {'frames': len(val_ids), 'inputs': val_inputs, 'baseline': validation[BASE],
                             'candidate': validation[selected],
                             'grid': [{'box_components': key[0], 'blend': key[1], **value} for key, value in validation.items()]},
              'holdout': {'frames': len(hold_ids), 'inputs': hold_inputs,
                          'baseline': holdout[BASE], 'candidate': holdout[selected]},
              'scope': 'Previously used drive-disjoint holdout. Frozen scoring and deduplication, fitted box residuals.'}
    with output.open('x') as stream:
        json.dump(report, stream, indent=2, allow_nan=False)
        stream.write('\n')
    print(json.dumps(report['holdout'], indent=2), flush=True)


if __name__ == '__main__':
    main()
