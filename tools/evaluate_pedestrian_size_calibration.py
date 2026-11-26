#!/usr/bin/env python3
"""Fit near-pedestrian width and length factors on training frames and evaluate on KITTI."""
import argparse
import json
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import torch

from analyze_localization import center
from analyze_three_class_pedestrians import DATA, camera_boxes, training_dimensions
from analyze_vehicle_results import functions, overlaps
from audit_remaining_pedestrian_misses import MODE, SCORE_REPORT
from evaluate_added_pedestrians import CAMERA, SOURCE, counts_for, metrics, prepare_split, select_additions, with_additions
from evaluate_three_class_holdout import load_split
from evaluate_three_class_nms import BASELINE, CLASSES, PED, digest, select_boxes, write_report
from fit_pedestrian_length_head import features, setup
from run_three_class_holdout import CHECKPOINT, MODEL_CONFIG
from visualize_predictions import module


DEPTH_LIMIT_M = 20.
SEED = 666
BASE = 'fixed_length'
RULES = (
    BASE, 'raw_length', 'width_half', 'width_full', 'length_prior_half',
    'length_prior_full', 'width_and_length_prior_half', 'width_and_length_prior_full',
    'raw_length_calibrated', 'width_and_raw_length_calibrated',
)


def fit_train(sample_count, variant, threshold):
    model, datasets = setup()
    dataset = datasets['train']
    clean = functions()['clean_data']
    eligible = []
    for index, info in enumerate(dataset.kitti_infos):
        gt = info['annos']
        if np.any((gt['name'] == 'Pedestrian') & (gt['location'][:, 2] < DEPTH_LIMIT_M)):
            eligible.append(index)
    indexes = sorted(np.random.default_rng(SEED).choice(eligible, min(len(eligible), sample_count), replace=False))
    rows = []
    with torch.inference_mode():
        for number, index in enumerate(indexes, 1):
            batch, _ = features(model, dataset, int(index))
            boxes = batch['batch_box_preds'][0].contiguous()
            scores, classes = batch['batch_cls_preds'][0].sigmoid().max(dim=1)
            nms = select_boxes(boxes, scores, classes, model.model_cfg.POST_PROCESSING, {
                BASELINE: None, variant: threshold,
            })
            # Use the same union of original and class-specific NMS candidates as the evaluation.
            kept = torch.unique(torch.cat(tuple(nms.values())))
            kept = kept[classes[kept] == PED]
            dt = camera_boxes(dataset.generate_prediction_dicts(batch, [{
                'pred_boxes': boxes[kept], 'pred_scores': scores[kept], 'pred_labels': classes[kept]+1,
            }], CLASSES)[0])
            gt = camera_boxes(dataset.kitti_infos[index]['annos'])
            _, ignored_gt, ignored_dt, _ = clean(gt, dt, PED, 1)
            labels = np.flatnonzero(np.asarray(ignored_gt) == 0)
            predictions = np.flatnonzero(np.asarray(ignored_dt) == 0)
            matrix = overlaps(dt, gt)
            for target in labels[gt['location'][labels, 2] < DEPTH_LIMIT_M]:
                if not len(predictions):
                    continue
                pred = predictions[matrix[predictions, target].argmax()]
                iou = float(matrix[pred, target])
                reverse = matrix[pred, labels]
                a, b = dt['boxes'][pred], gt['boxes'][target]
                if (iou <= .10 or iou != reverse.max() or np.count_nonzero(reverse == iou) != 1
                        or np.linalg.norm(center(a)-center(b)) > 1.):
                    continue
                rows.append({'frame': dataset.sample_id_list[index], 'target_index': int(target),
                             'iou': iou, 'raw_width_length_m': a[1:3].tolist(),
                             'label_width_length_m': b[1:3].tolist()})
            if number == 1 or number % 40 == 0 or number == len(indexes):
                print(f'[fit] {number}/{len(indexes)} train frames, {len(rows)} usable pairs', flush=True)
    if not rows:
        raise ValueError('No usable training pairs')
    predicted = np.array([row['raw_width_length_m'] for row in rows])
    labeled = np.array([row['label_width_length_m'] for row in rows])
    prior = float(training_dimensions([])[2])
    return {'seed': SEED, 'frames': [dataset.sample_id_list[index] for index in indexes],
            'sampling_pool_frames': len(eligible), 'paired_targets': len(rows),
            'median_pred_minus_label_width_length_m': np.median(predicted-labeled, axis=0).tolist(),
            'median_log_label_over_prediction_width_length': np.median(np.log(labeled/predicted), axis=0).tolist(),
            'fixed_length_m': prior, 'near_length_target_m': float(np.median(labeled[:, 1])),
            'rows': rows}


def corrected_sizes(raw, fit, rule):
    width_log, length_log = fit['median_log_label_over_prediction_width_length']
    prior = fit['fixed_length_m']
    near_length = fit['near_length_target_m']
    width = raw[:, 1].copy()
    length = np.full(len(raw), prior)
    if rule in ('width_half', 'width_and_length_prior_half'):
        width *= np.exp(.5*width_log)
    elif rule in ('width_full', 'width_and_length_prior_full', 'width_and_raw_length_calibrated'):
        width *= np.exp(width_log)
    if rule == 'raw_length':
        length = raw[:, 2].copy()
    elif rule in ('raw_length_calibrated', 'width_and_raw_length_calibrated'):
        length = raw[:, 2]*np.exp(length_log)
    elif rule in ('length_prior_half', 'width_and_length_prior_half'):
        length.fill((prior+near_length)/2)
    elif rule in ('length_prior_full', 'width_and_length_prior_full'):
        length.fill(near_length)
    return width, length


def revised_match(match, indexes, edited, gt, calib, image_shape):
    from pcdet.utils.box_utils import boxes3d_kitti_camera_to_imageboxes

    matrix, gt_data, dt_data, ignored_gt, ignored_dt, dc, metric, threshold = match
    projections = boxes3d_kitti_camera_to_imageboxes(edited[:, [3, 4, 5, 2, 0, 1, 6]], calib, image_shape)
    matrix = matrix.copy()
    matrix[indexes] = overlaps({'name': ['Pedestrian']*len(indexes), 'boxes': edited}, gt)
    dt_data = dt_data.copy()
    dt_data[indexes, :4] = projections
    ignored_dt = ignored_dt.copy()
    ignored_dt[indexes] = np.abs(projections[:, 3]-projections[:, 1]) < 25.
    return matrix, gt_data, dt_data, ignored_gt, ignored_dt, dc, metric, threshold


def compare(split, comparison, score_report, scratch, fit, rules):
    section = 'validation' if split == 'val' else split
    reference = score_report[section]['modes'][MODE]
    policies = comparison['combined_policies']
    if policies['Pedestrian']['length_blend'] != 1.:
        raise ValueError('Expected the fixed pedestrian length')
    ids, frames, data, evaluator = prepare_split(split, comparison, policies, scratch)
    infos, predictions, _, _ = load_split(split, scratch/f'{split}.pkl')
    if set(ids).intersection(fit['frames']):
        raise ValueError('Training calibration and evaluation must be disjoint')
    stats = evaluator['compute_statistics_jit']
    base = np.zeros(3, dtype=np.int64)
    changes = {rule: np.zeros(3, dtype=np.int64) for rule in rules if rule != BASE}
    changed = dict.fromkeys(changes, 0)
    score = reference['rule']['fused_score_min']
    for frame, info, prediction, frame_id, (match, *_) in zip(
            frames, infos, predictions, ids, data['Pedestrian'][1.], strict=True):
        keep = with_additions(frame, select_additions(frame, (score, 0., 0., .50)))
        initial = counts_for(stats, match, keep)
        base += initial
        indexes = np.flatnonzero(keep & (prediction['name'] == 'Pedestrian')
                                 & (prediction['location'][:, 2] < DEPTH_LIMIT_M))
        if not len(indexes):
            continue
        gt = camera_boxes(info['annos'])
        raw = camera_boxes(prediction)['boxes'][indexes]
        calib = module.Calibration(str(DATA/'training/calib'/f'{frame_id}.txt'))
        image_shape = info['image']['image_shape']
        for rule in changes:
            edited = raw.copy()
            edited[:, 1], edited[:, 2] = corrected_sizes(raw, fit, rule)
            modified = (np.abs(edited[:, 1]-raw[:, 1]) > 1e-6) | (np.abs(edited[:, 2]-fit['fixed_length_m']) > 1e-6)
            if modified.any():
                updated = revised_match(match, indexes[modified], edited[modified], gt, calib, image_shape)
                changes[rule] += counts_for(stats, updated, keep)-initial
                changed[rule] += int(modified.sum())
    if metrics(base) != reference['metrics'] or len(ids) != score_report[section]['frames']:
        raise ValueError(f'{split} did not reproduce the published baseline')
    results = {BASE: {'metrics': metrics(base), 'edited_boxes': 0},
               **{rule: {'metrics': metrics(base+change), 'edited_boxes': changed[rule]}
                  for rule, change in changes.items()}}
    print(f'[{split}]', {name: (row['metrics']['fp'], row['metrics']['fn']) for name, row in results.items()},
          flush=True)
    return {'frames': len(ids), 'rules': results}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--train-frames', type=int, default=160)
    parser.add_argument('--threads', type=int, default=4)
    args = parser.parse_args()
    if args.output.exists() or min(args.train_frames, args.threads) < 1:
        parser.error('Use a new output path and positive frame/thread counts')
    path = SOURCE/'comparison.json'
    comparison = json.loads(path.read_text())
    score_report = json.loads(SCORE_REPORT.read_text())
    if score_report['nms_comparison_sha256'] != digest(path):
        raise ValueError('The saved score experiment and NMS comparison disagree')
    torch.set_num_threads(args.threads)
    variant = comparison['selected_alternative']
    fit = fit_train(args.train_frames, variant, comparison['rules'][variant])
    with TemporaryDirectory(prefix='song-pedestrian-size-') as temp:
        scratch = Path(temp)
        for split in ('val', 'holdout'):
            if digest(CAMERA/f'{split}.json') != comparison['inputs_sha256'][f'{split}_camera_cache']:
                raise ValueError(f'Camera cache changed for {split}')
        validation = compare('val', comparison, score_report, scratch, fit, RULES)
        by_rule = validation['rules']
        original = by_rule[BASE]['metrics']
        calibrated = [rule for rule in RULES[2:] if by_rule[rule]['edited_boxes']]
        preferred = [rule for rule in calibrated if all(by_rule[rule]['metrics'][key] <= original[key] for key in ('fp', 'fn'))
                     and any(by_rule[rule]['metrics'][key] < original[key] for key in ('fp', 'fn'))]
        selected = max(preferred or calibrated, key=lambda rule: (by_rule[rule]['metrics']['f1'],
                                                                  -by_rule[rule]['metrics']['fp']), default=None)
        holdout_rules = (BASE, 'raw_length', selected) if selected else (BASE, 'raw_length')
        holdout = compare('holdout', comparison, score_report, scratch, fit, holdout_rules)
    write_report(args.output, {
        'mode': MODE, 'near_depth_lt_m': DEPTH_LIMIT_M, 'selected_calibration': selected,
        'validation_improves_without_tradeoff': bool(preferred),
        'method': 'Seeded sampling of training frames with a near pedestrian. Use reciprocal best Moderate '
                  'pedestrian pairs with 3D IoU above 0.10 and center gap at most 1 m, including pairs below '
                  'the detection acceptance threshold. Fit median log width and length ratios on train; '
                  'the fixed-length variants target the median label length in those pairs. Apply to visible '
                  'near predictions after NMS with score, center, height, yaw and prior selection fixed. '
                  'Reproject and rerun KITTI Moderate; choose calibration on validation, then evaluate holdout.',
        'inputs_sha256': {'checkpoint': digest(CHECKPOINT), 'model_config': digest(MODEL_CONFIG),
                          'nms_comparison': digest(path), 'score_comparison': digest(SCORE_REPORT),
                          'train_info': digest(DATA/'kitti_infos_train.pkl')},
        'fit': fit, 'validation': validation, 'holdout': holdout,
    })


if __name__ == '__main__':
    main()
