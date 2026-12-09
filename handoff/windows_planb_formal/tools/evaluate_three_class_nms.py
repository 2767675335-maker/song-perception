#!/usr/bin/env python3
"""Compare PointPillars NMS rules on fixed KITTI splits and frozen weights."""
import argparse
import json
from pathlib import Path
import pickle
import time

import numpy as np
import torch

from analyze_three_class_pedestrians import PREDICTIONS
from evaluate_camera_lidar_balance import CAMERA, HOLDOUT, operating_point, prepare
from evaluate_three_class_holdout import load_split
from fit_pedestrian_length_head import features, setup
from run_three_class_holdout import CHECKPOINT, CLASSES, MODEL_CONFIG, nms_cpu
from trace_dense_pedestrian_candidates import digest, nms_stages


BASELINE = 'joint_0.01'
PED = CLASSES.index('Pedestrian')
RULES = {BASELINE: None, **{f'per_class_ped_{value:.2f}': value for value in (.01, .05, .10, .20)}}
REFERENCE = {'val': PREDICTIONS, 'holdout': HOLDOUT}


def select_boxes(boxes, scores, labels, config, rules):
    entered, retained, _ = nms_stages(boxes, scores, config)
    selected = {BASELINE: retained}
    alternatives = {name: threshold for name, threshold in rules.items() if threshold is not None}
    if not alternatives:
        return selected
    nms = config.NMS_CONFIG
    buckets = [entered[labels[entered] == index] for index in range(len(CLASSES))]
    fixed = []
    for label, ids in enumerate(buckets):
        if label != PED:
            keep, _ = nms_cpu(boxes[ids], scores[ids], nms.NMS_THRESH)
            fixed.append(ids[keep])
    peds = buckets[PED]
    for name, threshold in alternatives.items():
        keep, _ = nms_cpu(boxes[peds], scores[peds], threshold)
        indexes = torch.cat((*fixed, peds[keep]))
        # Preserve a single output budget and use the global candidate order
        # as the tie breaker when merging the three classes.
        ordered = entered[torch.isin(entered, indexes)]
        selected[name] = ordered[scores[ordered].argsort(descending=True, stable=True)[:nms.NMS_POST_MAXSIZE]]
    return selected


def same_predictions(actual, saved):
    return (
        actual['frame_id'] == saved['frame_id']
        and np.array_equal(actual['name'], saved['name'])
        and np.allclose(actual['boxes_lidar'], saved['boxes_lidar'], rtol=0., atol=.002)
        and np.allclose(actual['score'], saved['score'], rtol=0., atol=.0002)
    )


def infer(model, dataset, split, rules, saved=None, limit=None):
    config = model.model_cfg.POST_PROCESSING
    nms = config.NMS_CONFIG
    if (nms.MULTI_CLASSES_NMS or config.OUTPUT_RAW_SCORE or config.SCORE_THRESH != .10
            or nms.NMS_TYPE != 'nms_gpu' or nms.NMS_THRESH != .01
            or nms.NMS_PRE_MAXSIZE != 4096 or nms.NMS_POST_MAXSIZE != 500):
        raise ValueError('Unexpected original NMS configuration')
    results = {name: [] for name in rules}
    mismatches = []
    count = len(dataset) if limit is None else min(len(dataset), limit)
    if saved is not None and len(saved) != len(dataset):
        raise ValueError('Reference prediction count differs from the dataset')
    started = time.monotonic()
    with torch.inference_mode():
        for index in range(count):
            batch, _ = features(model, dataset, index)
            boxes = batch['batch_box_preds'][0].cpu().contiguous()
            scores, labels = batch['batch_cls_preds'][0].sigmoid().max(dim=1)
            scores, labels = scores.cpu(), labels.cpu()
            selected = select_boxes(boxes, scores, labels, config, rules)
            for name, keep in selected.items():
                result = {'pred_boxes': boxes[keep], 'pred_scores': scores[keep], 'pred_labels': labels[keep]+1}
                prediction = dataset.generate_prediction_dicts(batch, [result], CLASSES)[0]
                results[name].append(prediction)
            frame = dataset.sample_id_list[index]
            if results[BASELINE][-1]['frame_id'] != frame:
                raise ValueError(f'Unexpected {split} frame at {index}: {frame}')
            if saved is not None and not same_predictions(results[BASELINE][-1], saved[index]):
                mismatches.append(frame)
            step = index + 1
            if step == 1 or step % 50 == 0 or step == count:
                print(f'[inference] {split} {step}/{count}, {time.monotonic()-started:.1f}s, '
                      f'baseline frame mismatches={len(mismatches)}', flush=True)
    return results, mismatches


def score_modes(split, predictions, policies):
    lengths = {name: {0., policy['length_blend']} for name, policy in policies.items()}
    data, evaluator, frames, sha256 = prepare(split, predictions, lengths)
    results = {}
    for name, policy in policies.items():
        raw = operating_point(data[name][0.], name, 0., .30, evaluator, rank=True)
        length = policy['length_blend']
        assisted = operating_point(data[name][length], name, policy['camera_weight'],
                                   policy['threshold'], evaluator, joint=policies)
        results[name] = {'raw_3d_ap_r40_percent': raw['3d_ap_r40_percent'], 'raw_score_0.30': raw,
                         'combined_filter': assisted}
    return {'frames': frames, 'predictions_sha256': sha256, 'classes': results}


def compare_split(output, model, datasets, split, rules, baseline):
    _, saved, ids, reference_hash = load_split(split, REFERENCE[split])
    if reference_hash != baseline[f'{split}_predictions_sha256'] or ids != datasets[split].sample_id_list:
        raise ValueError(f'{split} inputs do not match the published split and prediction hashes')
    variants, mismatches = infer(model, datasets[split], split, rules, saved, None)
    results = {}
    for name, rows in variants.items():
        path = output/f'{split}_{name}.pkl'
        with path.open('xb') as stream:
            pickle.dump(rows, stream, protocol=pickle.HIGHEST_PROTOCOL)
        results[name] = score_modes(split, path, baseline['policies'])
        results[name]['boxes'] = sum(len(row['name']) for row in rows)
        print(f'[evaluate] {split} {name}', {
            label: (round(row['raw_3d_ap_r40_percent'], 2), row['combined_filter']['fp'], row['combined_filter']['fn'])
            for label, row in results[name]['classes'].items()}, flush=True)
    if split == 'holdout' and mismatches:
        raise ValueError(f'CPU holdout baseline differs from saved CPU predictions in {len(mismatches)} frames')
    if not mismatches:
        for category, row in results[BASELINE]['classes'].items():
            point = baseline['validation_selection'][category] if split == 'val' else baseline['holdout'][category]
            expected = point['balanced']
            if any(row['combined_filter'][entry] != expected[entry] for entry in ('tp', 'fp', 'fn')):
                raise ValueError(f'{split} combined-filter counts differ from the published {category} baseline')
    return {'reference_predictions_sha256': reference_hash, 'baseline_frame_mismatches': mismatches,
            'results': results}


def ped_point(result):
    return result['classes']['Pedestrian']['combined_filter']


def write_report(path, report):
    with path.open('x', encoding='utf-8') as stream:
        json.dump(report, stream, indent=2, allow_nan=False)
        stream.write('\n')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path)
    parser.add_argument('--threads', type=int, default=4)
    parser.add_argument('--smoke', type=int, help='Run the first N validation frames without publishing metrics')
    args = parser.parse_args()
    if args.threads < 1 or (args.smoke is not None and args.smoke < 1):
        parser.error('Thread and frame counts must be positive')
    if args.smoke is None and (args.output is None or args.output.exists()):
        parser.error('Specify a new output directory for full evaluation')
    if args.smoke is None:
        args.output.mkdir()
    torch.set_num_threads(args.threads)
    model, datasets = setup()
    if args.smoke is not None:
        _, saved, _, _ = load_split('val', PREDICTIONS)
        predictions, missing = infer(model, datasets['val'], 'val', RULES, saved, args.smoke)
        print('[smoke]', {name: sum(len(row['name']) for row in rows) for name, rows in predictions.items()},
              'baseline mismatches:', missing, flush=True)
        return

    policy_path = CAMERA/'balance_v2.json'
    baseline = json.loads(policy_path.read_text())
    validation = compare_split(args.output, model, datasets, 'val', RULES, baseline)
    winner = max((name for name in RULES if name != BASELINE), key=lambda name: (
        ped_point(validation['results'][name])['f1'], -ped_point(validation['results'][name])['fp']))
    report = {'device': 'CPU', 'difficulty': 'Moderate',
              'inputs_sha256': {'checkpoint': digest(CHECKPOINT), 'model_config': digest(MODEL_CONFIG),
                                'combined_policy': digest(policy_path),
                                **{f'{split}_camera_cache': digest(CAMERA/f'{split}.json') for split in REFERENCE}},
              'rules': RULES, 'score_cutoff': .10, 'shared_pre_limit': 4096, 'shared_post_limit': 500,
              'unchanged_car_cyclist_nms_threshold': .01, 'combined_policies': baseline['policies'],
              'selection': 'Highest validation pedestrian combined-filter F1 among alternatives, '
                           'then fewer pedestrian false positives. Compare baseline and selected rule on holdout.',
              'validation': validation, 'selected_alternative': winner,
              'holdout_reuse': 'This holdout has already been used in prior development comparisons.'}
    write_report(args.output/'validation.json', report)
    print('[selected from validation]', winner, flush=True)
    holdout = compare_split(args.output, model, datasets, 'holdout', {
        BASELINE: RULES[BASELINE], winner: RULES[winner]}, baseline)
    report['holdout'] = holdout
    write_report(args.output/'comparison.json', report)
    print(f'[output] {args.output / "comparison.json"}', flush=True)


if __name__ == '__main__':
    main()
