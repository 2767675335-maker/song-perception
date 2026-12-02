#!/usr/bin/env python3
"""Calibrate the existing KITTI fusion pipeline for the batch-2 PointPillars checkpoint."""
import argparse
from itertools import product
import json
from pathlib import Path
import pickle

import cv2
import numba
import numpy as np
import torch

import evaluate_pedestrian_refinement as ranking
from build_perception_demo import WEIGHTS
from evaluate_camera_lidar_balance import CAMERA, operating_point, prepare
from evaluate_cyclist_recall import MIN_PRECISION
from evaluate_pedestrian_refinement import sha256 as fingerprint
from evaluate_three_class_nms import BASELINE, RULES, infer, setup
from run_three_class_holdout import MODEL_CONFIG

ROOT = ranking.ROOT
FINAL = ranking.OUT / 'pointpillars_batch2_final'
OUTPUT = FINAL / 'fusion'
RUN = ROOT / 'external/OpenPCDet/output/custom_models/song_retrain_pointpillars_batch2/local_batch2_from_scratch_seed666'
CHECKPOINT = RUN / 'ckpt/checkpoint_epoch_80.pth'
MODEL = ranking.OUT / 'pedestrian_refinement_v1/fit_camera_adjusted'
ALTERNATIVE = 'per_class_ped_0.20'
FRAME_COUNTS = {'val': 1218, 'holdout': 986}
RANKERS = {'published': MODEL / 'refiner.pt', 'iou_classifier': MODEL / 'quality_classifier.pt'}
BASE_GEOMETRY = (0.60, 0.25, 0.70)
PEDESTRIAN_THRESHOLDS = np.arange(65, 156, 2.5).round(1) / 100
CYCLIST_THRESHOLDS = np.arange(45, 116, 2.5).round(1) / 100


def read(path):
    return json.loads(path.read_text())


def write(path, report):
    with path.open('x') as stream:
        json.dump(report, stream, indent=2, allow_nan=False)
        stream.write('\n')


def collect(split):
    if any((OUTPUT / f'{split}_{label}.pkl').exists() for label in (BASELINE, ALTERNATIVE)):
        raise ValueError(f'Proposals already exist for {split}')
    result = FINAL / 'comparison.json'
    expected = read(result)['models']['batch2']
    if expected['checkpoint_sha256'] != fingerprint(CHECKPOINT):
        raise ValueError('Unexpected batch-2 checkpoint')
    reference = (RUN / 'eval/eval_with_train/epoch_80/val/result.pkl' if split == 'val'
                 else FINAL / 'holdout/result.pkl')
    section = 'validation' if split == 'val' else 'holdout'
    if fingerprint(reference) != expected[f'{section}_predictions_sha256']:
        raise ValueError('Unexpected reference predictions')
    _, saved, ids, _ = ranking.load_split(split, reference)
    model, datasets = setup(CHECKPOINT, (split,))
    if datasets[split].sample_id_list != ids:
        raise ValueError('LiDAR input and reference frames differ')
    rows, mismatches = infer(model, datasets[split], split,
                             {key: RULES[key] for key in (BASELINE, ALTERNATIVE)}, saved, None)
    if split == 'holdout' and mismatches:
        raise ValueError(f'CPU reference differs in {len(mismatches)} holdout frames')
    for label, predictions in rows.items():
        with (OUTPUT / f'{split}_{label}.pkl').open('xb') as stream:
            pickle.dump(predictions, stream, protocol=pickle.HIGHEST_PROTOCOL)
    write(OUTPUT / f'{split}_proposals.json', {
        'checkpoint_sha256': expected['checkpoint_sha256'],
        'primary_reference_sha256': fingerprint(reference),
        'primary_reference_mismatches': mismatches,
        'predictions_sha256': {
            label: fingerprint(OUTPUT / f'{split}_{label}.pkl') for label in (BASELINE, ALTERNATIVE)
        },
    })


def load_batch2(split):
    main = OUTPUT / f'{split}_{BASELINE}.pkl'
    info, base, ids, base_hash = ranking.load_split(split, main)
    alternative_path = OUTPUT / f'{split}_{ALTERNATIVE}.pkl'
    _, alternative, _, alt_hash = ranking.load_split(split, alternative_path)
    camera_path = CAMERA / f'{split}.json'
    camera = read(camera_path)
    if (len(ids) != FRAME_COUNTS[split] or list(camera['frames']) != ids
            or camera['weights_sha256'] != fingerprint(WEIGHTS) or camera['imgsz'] != 768):
        raise ValueError('Unexpected YOLOv8n inputs or split')
    cache = read(OUTPUT / f'{split}_proposals.json')
    if (cache['checkpoint_sha256'] != fingerprint(CHECKPOINT)
            or cache['predictions_sha256'] != {BASELINE: base_hash, ALTERNATIVE: alt_hash}):
        raise ValueError('Unexpected PointPillars proposals')
    return info, base, alternative, list(camera['frames'].values()), ids, {
        'primary_predictions_sha256': base_hash, 'alternate_predictions_sha256': alt_hash,
        'camera_predictions_sha256': fingerprint(camera_path),
        'split_sha256': fingerprint(ranking.DATA / 'ImageSets' / f'{split}.txt'),
    }


def matcher():
    evaluator = ranking.functions()
    for key in ('image_box_overlap', 'compute_statistics_jit'):
        evaluator[key] = numba.njit(evaluator[key])
    return evaluator


def choose_ranker(data, evaluator, original_rule, dimensions):
    infos, base, alternative, camera, _, _ = data
    union = [ranking.merge_frame(a, b) for a, b in zip(base, alternative, strict=True)]
    descriptors = ranking.dataset_features(union)
    grid = []
    for name, path in RANKERS.items():
        model = ranking.restore(path)
        _, prepared = ranking.evaluated_frames(infos, base, union, camera, descriptors,
                                               model, dimensions, evaluator, (0.,))
        for camera_weight, quality_weight, shift in product((.75, 1.), (.80, 1.05, 1.30), (-.30, 0., .30)):
            policy = {**original_rule, 'camera_weight': camera_weight, 'quality_weight': quality_weight,
                      'depth_quality_shift': shift}
            matches = [ranking.rerank(row, camera_weight, quality_weight, 0., 0., shift) for row in prepared[0.]]
            result = ranking.summarize(matches, evaluator, original_rule['score_threshold'])
            grid.append({'ranker': name, 'rule': policy, 'metrics': result})
    chosen = max(grid, key=lambda row: (row['metrics']['3d_ap_r40_percent'], row['metrics']['f1']))
    print('[validation ranker]', chosen, flush=True)
    return chosen, grid


def geometry_matches(data, evaluator, dimensions, model, rule, fit, geometries):
    infos, base, alternative, cameras, ids, _ = data
    matches = {geometry: [] for geometry in geometries}
    for index, (info, original, alternate, camera) in enumerate(zip(infos, base, alternative, cameras, strict=True), 1):
        path = ranking.DATA / 'training/velodyne' / f'{ids[index - 1]}.bin'
        points = np.fromfile(path, dtype=np.float32).reshape(-1, 4)
        union, indices, scores, _, descriptors = ranking.rank_pedestrian_proposals(
            original, alternate, points, camera, model, rule)
        prepared = ranking.resize_pedestrians(union, info, dimensions, (0., 0., 1.))
        detection_scores = prepared['score'].astype(float)
        detection_scores[indices] = scores
        active = indices[scores >= 0.]
        centers = {}
        if len(active):
            features = ranking.with_camera_features(descriptors, union, camera)[scores >= 0.]
            for blend in {geometry[0] for geometry in geometries}:
                boxes = ranking.correct_pedestrian_boxes(union, active, prepared, features, *fit[:2], blend)
                centers[blend] = ranking.projected_camera_row(prepared, active, boxes, info)
        gt = ranking.camera_boxes(info['annos'])
        gt_data = np.column_stack((gt['bbox'], gt['alpha']))
        for geometry in geometries:
            center, surface, projection_iou = geometry
            row = centers.get(center, prepared)
            if len(active):
                row, _ = ranking.apply_surface(row, active, points, camera, info, (surface, .18, projection_iou))
            matches[geometry].append(ranking.make_match(row, gt, gt_data, detection_scores, evaluator))
        if index % 300 == 0 or index == len(ids):
            print(f'[fusion] {index}/{len(ids)} frames', flush=True)
    return matches


def counts_at(matches, evaluator, threshold):
    stats = evaluator['compute_statistics_jit']
    totals = np.sum([stats(*match, threshold, True)[:3] for match, _ in matches], axis=0)
    result = ranking.summary(totals)
    result['f1'] = 2 * result['tp'] / max(1, 2 * result['tp'] + result['fp'] + result['fn'])
    return result


def choose_geometry(data, evaluator, dimensions, chosen, fit, reference):
    model = ranking.restore(RANKERS[chosen['ranker']])
    rule = chosen['rule']
    rules = [BASE_GEOMETRY, (.30, .25, .70), (1., .25, .70),
             (.60, .50, .70), (.60, .25, .55), (.60, .25, .80)]
    matches = geometry_matches(data, evaluator, dimensions, model, rule, fit, rules)
    grid = [
        {'geometry': geometry, 'metrics': ranking.summarize(rows, evaluator, rule['score_threshold'])}
        for geometry, rows in matches.items()
    ]
    winner = max(grid, key=lambda row: (row['metrics']['3d_ap_r40_percent'], row['metrics']['f1']))
    thresholds = sorted({rule['score_threshold'], *map(float, PEDESTRIAN_THRESHOLDS)})
    rows = matches[winner['geometry']]
    operating_points = [{'threshold': cutoff, 'metrics': counts_at(rows, evaluator, cutoff)}
                        for cutoff in thresholds]
    preferred = [row for row in operating_points
                 if all(row['metrics'][key] <= reference[key] for key in ('fp', 'fn'))]
    selected = max(preferred or operating_points, key=lambda row: (row['metrics']['f0_5'], -row['metrics']['fp']))
    policy = {**rule, 'score_threshold': selected['threshold']}
    result = {**selected['metrics'], '3d_ap_r40_percent': winner['metrics']['3d_ap_r40_percent']}
    return winner['geometry'], policy, result, grid, operating_points


def select_cyclist(data, evaluator, policies, reference):
    base = policies['Cyclist']
    grid = []
    for threshold in sorted({base['threshold'], *map(float, CYCLIST_THRESHOLDS)}):
        policy = {**base, 'threshold': threshold}
        metric = operating_point(data['Cyclist'][0.], 'Cyclist', policy['camera_weight'], threshold,
                                 evaluator, joint={**policies, 'Cyclist': policy})
        grid.append({'policy': policy, 'metrics': metric})
    preferred = [row for row in grid if row['metrics']['precision'] >= MIN_PRECISION]
    both = [row for row in preferred if all(row['metrics'][key] <= reference[key] for key in ('fp', 'fn'))]
    if both or preferred:
        selected = max(both or preferred, key=lambda row: (row['metrics']['f1'], -row['metrics']['fp']))
    else:
        selected = max(grid, key=lambda row: (row['metrics']['f0_5'], -row['metrics']['fp']))
    return selected, grid


def split_balance(split, split_hash):
    path = OUTPUT / f'{split}_{BASELINE}.pkl'
    data, evaluator, frames, digest = prepare(split, path, {'Car': {0.}, 'Cyclist': {0.}})
    if frames != FRAME_COUNTS[split] or digest != split_hash:
        raise ValueError('Unexpected objects in balance replay')
    return data, evaluator


def balance_metrics(data, evaluator, policies, category):
    policy = policies[category]
    return operating_point(data[category][0.], category, policy['camera_weight'], policy['threshold'],
                           evaluator, rank=True, joint=policies)


def inputs():
    paths = [CHECKPOINT, WEIGHTS, MODEL_CONFIG, MODEL / 'depth_ranking.json', MODEL / 'robust_box_fit.json',
             MODEL / 'pedestrian_surface_fit.json', CAMERA / 'balance_v2.json',
             Path(__file__).resolve(), Path(ranking.__file__).resolve(), *RANKERS.values()]
    return {str(path.relative_to(ROOT)): fingerprint(path) for path in paths}


def validate():
    if (OUTPUT / 'validation_selection.json').exists():
        raise ValueError('Validation parameters are already locked')
    data = load_batch2('val')
    _, _, _, _, ids, hashes = data
    evaluator = matcher()
    dimensions = ranking.training_dimensions(ids)
    rank_rule = read(MODEL / 'depth_ranking.json')['selected_on_validation']
    baseline = read(MODEL / 'pedestrian_surface_fit.json')['validation']['candidate']
    fit = ranking.restore_box_fit(read(MODEL / 'robust_box_fit.json'))
    chosen, rank_grid = choose_ranker(data, evaluator, rank_rule, dimensions)
    geometry, rule, pedestrian, geometry_grid, threshold_grid = choose_geometry(
        data, evaluator, dimensions, chosen, fit, baseline)
    balanced, balance_evaluator = split_balance('val', hashes['primary_predictions_sha256'])
    old = read(CAMERA / 'balance_v2.json')
    selected, cyclist_grid = select_cyclist(balanced, balance_evaluator, old['policies'],
                                           old['validation_selection']['Cyclist']['balanced'])
    policies = {**old['policies'], 'Cyclist': selected['policy']}
    candidate = {'Pedestrian': pedestrian, **{
        category: balance_metrics(balanced, balance_evaluator, policies, category)
        for category in ('Car', 'Cyclist')
    }}
    result = {'frames': len(ids), 'inputs': hashes, 'files_sha256': inputs(),
              'selected': {'ranker': chosen['ranker'], 'rule': rule, 'geometry': geometry,
                           'balance_policies': policies},
              'selection': {'ranker_and_geometry': 'Maximum validation 3D AP_R40, ties by F1.',
                            'pedestrian_display': 'Best F0.5 among thresholds meeting the old FP and FN if possible.',
                            'cyclist_display': 'Prefer meeting old FP and FN and precision >= 0.80, then maximize F1. Use F0.5 if precision floor cannot be met.'},
              'candidate': candidate, 'baseline': {'Pedestrian': baseline, **{
                  category: old['validation_selection'][category]['balanced'] for category in ('Car', 'Cyclist')
              }},
              'grids': {'ranker': rank_grid, 'geometry': geometry_grid, 'pedestrian_display': threshold_grid,
                        'cyclist_display': cyclist_grid}}
    write(OUTPUT / 'validation_selection.json', result)
    print('[locked validation]', json.dumps({'selected': result['selected'], 'metrics': candidate}), flush=True)


def evaluate_holdout():
    locked_path = OUTPUT / 'validation_selection.json'
    locked = read(locked_path)
    if locked['files_sha256'] != inputs():
        raise ValueError('Model or evaluation inputs changed after validation')
    data = load_batch2('holdout')
    _, _, _, _, ids, hashes = data
    val_ids = set((ranking.DATA / 'ImageSets/val.txt').read_text().split())
    if val_ids.intersection(ids):
        raise ValueError('Holdout and validation overlap')
    selected = locked['selected']
    fit = ranking.restore_box_fit(read(MODEL / 'robust_box_fit.json'))
    model = ranking.restore(RANKERS[selected['ranker']])
    evaluator = matcher()
    geometry = tuple(selected['geometry'])
    held = geometry_matches(data, evaluator, ranking.training_dimensions(ids), model, selected['rule'], fit, [geometry])
    pedestrian = ranking.summarize(held[geometry], evaluator, selected['rule']['score_threshold'])
    balanced, balance_evaluator = split_balance('holdout', hashes['primary_predictions_sha256'])
    candidate = {'Pedestrian': pedestrian, **{
        category: balance_metrics(balanced, balance_evaluator, selected['balance_policies'], category)
        for category in ('Car', 'Cyclist')
    }}
    old = read(CAMERA / 'balance_v2.json')['holdout']
    baseline = {'Pedestrian': read(MODEL / 'pedestrian_surface_fit.json')['holdout']['candidate'],
                **{category: old[category]['balanced'] for category in ('Car', 'Cyclist')}}
    delta = {category: {key: current[key] - baseline[category][key] for key in ('3d_ap_r40_percent', 'fp', 'fn')}
             for category, current in candidate.items()}
    report = {'frames': len(ids), 'inputs': hashes, 'validation_selection_sha256': fingerprint(locked_path),
              'difficulty': 'KITTI Moderate', 'iou_3d': {'Car': .70, 'Pedestrian': .50, 'Cyclist': .50},
              'baseline': baseline, 'candidate': candidate, 'candidate_minus_baseline': delta,
              'user_reference_pedestrian_ap_r40_percent': 52.57,
              'candidate_minus_user_reference_pp': pedestrian['3d_ap_r40_percent'] - 52.57}
    write(OUTPUT / 'holdout_comparison.json', report)
    print(json.dumps(report, indent=2), flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('stage', choices=('collect-val', 'validate', 'collect-holdout', 'evaluate-holdout'))
    args = parser.parse_args()
    torch.set_num_threads(4)
    cv2.setNumThreads(1)
    OUTPUT.mkdir(exist_ok=True)
    if args.stage == 'collect-val':
        collect('val')
    elif args.stage == 'validate':
        validate()
    elif args.stage == 'collect-holdout':
        if not (OUTPUT / 'validation_selection.json').is_file():
            parser.error('Lock parameters on validation before collecting holdout proposals')
        collect('holdout')
    else:
        if (OUTPUT / 'holdout_comparison.json').exists():
            parser.error('The locked configuration has already been evaluated on holdout')
        evaluate_holdout()


if __name__ == '__main__':
    main()
