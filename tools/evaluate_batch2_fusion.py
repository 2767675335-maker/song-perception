#!/usr/bin/env python3
"""Calibrate KITTI fusion with configurable PointPillars and camera inputs."""
import argparse
from dataclasses import dataclass
from itertools import product
import json
from pathlib import Path
import pickle

import cv2
import numba
import numpy as np
import torch
import yaml

from audit_pedestrian_recall import threshold_grid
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
FUSION_CAMERA_SCORE_FLOOR = .10
RANKERS = {'published': MODEL / 'refiner.pt', 'iou_classifier': MODEL / 'quality_classifier.pt'}
BASE_GEOMETRY = (0.60, 0.25, 0.70)
PEDESTRIAN_THRESHOLDS = np.arange(65, 156, 2.5).round(1) / 100
CYCLIST_THRESHOLDS = np.arange(45, 116, 2.5).round(1) / 100


@dataclass(frozen=True)
class FusionInputs:
    output: Path
    checkpoint: Path
    model_config: Path
    camera_weights: Path
    camera_imgsz: int
    camera_val: Path
    camera_holdout: Path | None
    center: Path
    rankers: dict
    model_config_dependencies: tuple = ()
    device: str = 'cpu'
    size_prior_hwl: tuple = ranking.LENGTH_ONLY_PRIOR
    pedestrian_fp_budget: int | None = None

    def camera_path(self, split):
        path = self.camera_val if split == 'val' else self.camera_holdout
        if path is None or not path.is_file():
            raise ValueError(f'Provide the camera predictions for {split}')
        return path


LEGACY = FusionInputs(OUTPUT, CHECKPOINT, MODEL_CONFIG, WEIGHTS, 768, CAMERA/'val.json',
                      CAMERA/'holdout.json', MODEL/'robust_box_fit.json', RANKERS)


def read(path):
    return json.loads(path.read_text())


def write(path, report):
    with path.open('x') as stream:
        json.dump(report, stream, indent=2, allow_nan=False)
        stream.write('\n')


def collect(split, config=LEGACY):
    if any((config.output / f'{split}_{label}.pkl').exists() for label in (BASELINE, ALTERNATIVE)):
        raise ValueError(f'Proposals already exist for {split}')
    if config is not LEGACY:
        if config.device == 'cuda' and not torch.cuda.is_available():
            raise ValueError('Run proposal collection in a terminal with CUDA access')
        model, datasets = setup(config.checkpoint, (split,), config.model_config, config.device)
        rows, _ = infer(model, datasets[split], split, {key: RULES[key] for key in (BASELINE, ALTERNATIVE)})
        save_proposals(config, split, rows, {})
        return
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
    save_proposals(config, split, rows, {
        'primary_reference_sha256': fingerprint(reference),
        'primary_reference_mismatches': mismatches,
    })


def lidar_inputs(config):
    return {str(path.relative_to(ROOT)): fingerprint(path)
            for path in (config.checkpoint, config.model_config, *config.model_config_dependencies)}


def save_proposals(config, split, rows, reference):
    for label, predictions in rows.items():
        with (config.output / f'{split}_{label}.pkl').open('xb') as stream:
            pickle.dump(predictions, stream, protocol=pickle.HIGHEST_PROTOCOL)
    write(config.output / f'{split}_proposals.json', {
        **reference, 'checkpoint_sha256': fingerprint(config.checkpoint), 'lidar_inputs_sha256': lidar_inputs(config),
        'predictions_sha256': {
            label: fingerprint(config.output / f'{split}_{label}.pkl') for label in (BASELINE, ALTERNATIVE)
        },
    })


def load_batch2(split, config=LEGACY):
    main = config.output / f'{split}_{BASELINE}.pkl'
    info, base, ids, base_hash = ranking.load_split(split, main)
    alternative_path = config.output / f'{split}_{ALTERNATIVE}.pkl'
    _, alternative, _, alt_hash = ranking.load_split(split, alternative_path)
    camera_path = config.camera_path(split)
    camera = read(camera_path)
    if (len(ids) != FRAME_COUNTS[split] or list(camera['frames']) != ids
            or camera['weights_sha256'] != fingerprint(config.camera_weights) or camera['imgsz'] != config.camera_imgsz
            or camera.get('split', split) != split):
        raise ValueError('Unexpected camera inputs or split')
    cache = read(config.output / f'{split}_proposals.json')
    if (cache['checkpoint_sha256'] != fingerprint(config.checkpoint)
            or (config is not LEGACY and cache.get('lidar_inputs_sha256') != lidar_inputs(config))
            or cache['predictions_sha256'] != {BASELINE: base_hash, ALTERNATIVE: alt_hash}):
        raise ValueError('Unexpected PointPillars proposals')
    frames = list(camera['frames'].values())
    if config is not LEGACY:
        if camera.get('confidence_floor', FUSION_CAMERA_SCORE_FLOOR) > FUSION_CAMERA_SCORE_FLOOR:
            raise ValueError('Camera cache omits scores used by fusion')
        frames = [[box for box in frame if box['score'] >= FUSION_CAMERA_SCORE_FLOOR] for frame in frames]
    return info, base, alternative, frames, ids, {
        'primary_predictions_sha256': base_hash, 'alternate_predictions_sha256': alt_hash,
        'camera_predictions_sha256': fingerprint(camera_path),
        'split_sha256': fingerprint(ranking.DATA / 'ImageSets' / f'{split}.txt'),
    }


def matcher():
    evaluator = ranking.functions()
    for key in ('image_box_overlap', 'compute_statistics_jit'):
        evaluator[key] = numba.njit(evaluator[key])
    return evaluator


def choose_ranker(data, evaluator, original_rule, dimensions, rankers=RANKERS, *,
                  size_prior_hwl=ranking.LENGTH_ONLY_PRIOR):
    infos, base, alternative, camera, _, _ = data
    union = [ranking.merge_frame(a, b) for a, b in zip(base, alternative, strict=True)]
    descriptors = ranking.dataset_features(union)
    grid = []
    for name, path in rankers.items():
        model = ranking.restore(path)
        _, prepared = ranking.evaluated_frames(infos, base, union, camera, descriptors,
                                               model, dimensions, evaluator, (0.,),
                                               size_prior_hwl=size_prior_hwl)
        for camera_weight, quality_weight, shift in product((.75, 1.), (.80, 1.05, 1.30), (-.30, 0., .30)):
            policy = {**original_rule, 'camera_weight': camera_weight, 'quality_weight': quality_weight,
                      'depth_quality_shift': shift}
            matches = [ranking.rerank(row, camera_weight, quality_weight, 0., 0., shift) for row in prepared[0.]]
            result = ranking.summarize(matches, evaluator, original_rule['score_threshold'])
            grid.append({'ranker': name, 'rule': policy, 'metrics': result})
    chosen = max(grid, key=lambda row: (row['metrics']['3d_ap_r40_percent'], row['metrics']['f1']))
    print('[validation ranker]', chosen, flush=True)
    return chosen, grid


def geometry_matches(data, evaluator, dimensions, model, rule, fit, geometries, ranked_rows=None, *,
                     size_priors=None):
    if ranked_rows is not None and len(geometries) != 1:
        raise ValueError('Export requires one locked geometry')
    size_priors = size_priors or dict.fromkeys(geometries, ranking.LENGTH_ONLY_PRIOR)
    infos, base, alternative, cameras, ids, _ = data
    matches = {geometry: [] for geometry in geometries}
    for index, (info, original, alternate, camera) in enumerate(zip(infos, base, alternative, cameras, strict=True), 1):
        path = ranking.DATA / 'training/velodyne' / f'{ids[index - 1]}.bin'
        points = np.fromfile(path, dtype=np.float32).reshape(-1, 4)
        union, indices, scores, _, descriptors = ranking.rank_pedestrian_proposals(
            original, alternate, points, camera, model, rule)
        detection_scores = union['score'].astype(float)
        detection_scores[indices] = scores
        active = indices[scores >= 0.]
        centers = {}
        if len(active):
            features = ranking.with_camera_features(descriptors, union, camera)[scores >= 0.]
        for key in {(geometry[0], size_priors[geometry]) for geometry in geometries}:
            blend, prior = key
            prepared = ranking.resize_pedestrians(union, info, dimensions, prior) if any(prior) else union
            if len(active):
                boxes = ranking.correct_pedestrian_boxes(union, active, prepared, features, *fit[:2], blend)
                prepared = ranking.projected_camera_row(prepared, active, boxes, info)
            centers[key] = prepared
        gt = ranking.camera_boxes(info['annos'])
        gt_data = np.column_stack((gt['bbox'], gt['alpha']))
        for geometry in geometries:
            center, surface, projection_iou = geometry[:3]
            row = centers[center, size_priors[geometry]]
            if len(active):
                row, _ = ranking.apply_surface(row, active, points, camera, info, (surface, .18, projection_iou))
            matches[geometry].append(ranking.make_match(row, gt, gt_data, detection_scores, evaluator))
            if ranked_rows is not None:
                ranked_rows.append({**row, 'score': detection_scores.copy()})
        if index % 300 == 0 or index == len(ids):
            print(f'[fusion] {index}/{len(ids)} frames', flush=True)
    return matches


def replay_batch2_validation(output):
    locked = read(OUTPUT / 'validation_selection.json')
    data = load_batch2('val')
    _, _, _, _, ids, hashes = data
    if hashes != locked['inputs']:
        raise ValueError('Validation predictions differ from the batch-2 selection')
    selected = locked['selected']
    weights = RANKERS[selected['ranker']]
    center = MODEL / 'robust_box_fit.json'
    for path in (weights, center):
        if fingerprint(path) != locked['files_sha256'][str(path.relative_to(ROOT))]:
            raise ValueError(f'Unexpected model artifact {path}')
    geometry = tuple(selected['geometry'])
    evaluator = matcher()
    rows = []
    matches = geometry_matches(data, evaluator, ranking.training_dimensions(ids), ranking.restore(weights),
                               selected['rule'], ranking.restore_box_fit(read(center)), [geometry], rows)
    actual = ranking.summarize(matches[geometry], evaluator, selected['rule']['score_threshold'])
    if actual != locked['candidate']['Pedestrian']:
        raise ValueError(f'Validation replay differs from the locked metrics: {actual}')
    with output.open('xb') as stream:
        pickle.dump(rows, stream, protocol=pickle.HIGHEST_PROTOCOL)
    print('[validation replay]', actual, flush=True)


def counts_at(matches, evaluator, threshold):
    stats = evaluator['compute_statistics_jit']
    totals = np.sum([stats(*match, threshold, True)[:3] for match, _ in matches], axis=0)
    result = ranking.summary(totals)
    result['f1'] = 2 * result['tp'] / max(1, 2 * result['tp'] + result['fp'] + result['fn'])
    return result


def choose_geometry(data, evaluator, dimensions, chosen, fit, reference, rankers=RANKERS, *,
                    size_prior_hwl=ranking.LENGTH_ONLY_PRIOR, pedestrian_fp_budget=None):
    model = ranking.restore(rankers[chosen['ranker']])
    rule = chosen['rule']
    rules = [BASE_GEOMETRY, (.30, .25, .70), (1., .25, .70),
             (.60, .50, .70), (.60, .25, .55), (.60, .25, .80)]
    matches = geometry_matches(data, evaluator, dimensions, model, rule, fit, rules,
                               size_priors=dict.fromkeys(rules, size_prior_hwl))
    grid = [
        {'geometry': geometry, 'metrics': ranking.summarize(rows, evaluator, rule['score_threshold'])}
        for geometry, rows in matches.items()
    ]
    winner = max(grid, key=lambda row: (row['metrics']['3d_ap_r40_percent'], row['metrics']['f1']))
    thresholds = sorted({rule['score_threshold'], *map(float, PEDESTRIAN_THRESHOLDS)})
    rows = matches[winner['geometry']]
    operating_points = [{'threshold': cutoff, 'metrics': counts_at(rows, evaluator, cutoff)}
                        for cutoff in thresholds]
    if pedestrian_fp_budget is None:
        preferred = [row for row in operating_points
                     if all(row['metrics'][key] <= reference[key] for key in ('fp', 'fn'))]
        selected = max(preferred or operating_points, key=lambda row: (row['metrics']['f0_5'], -row['metrics']['fp']))
    else:
        exact = threshold_grid(rows, evaluator['compute_statistics_jit'], 0.)
        cutoff, _ = max(((cutoff, metrics) for cutoff, metrics in exact.items()
                         if cutoff >= 0. and metrics['fp'] <= pedestrian_fp_budget),
                        key=lambda row: (row[1]['recall'], -row[1]['fp'], row[0]))
        selected = {'threshold': cutoff, 'metrics': counts_at(rows, evaluator, cutoff)}
        if selected not in operating_points:
            operating_points.append(selected)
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


def split_balance(split, split_hash, config=LEGACY):
    path = config.output / f'{split}_{BASELINE}.pkl'
    floor = FUSION_CAMERA_SCORE_FLOOR if config is not LEGACY else None
    data, evaluator, frames, digest = prepare(split, path, {'Car': {0.}, 'Cyclist': {0.}}, config.camera_path(split),
                                             camera_score_floor=floor)
    if frames != FRAME_COUNTS[split] or digest != split_hash:
        raise ValueError('Unexpected objects in balance replay')
    return data, evaluator


def balance_metrics(data, evaluator, policies, category):
    policy = policies[category]
    return operating_point(data[category][0.], category, policy['camera_weight'], policy['threshold'],
                           evaluator, rank=True, joint=policies)


def inputs(config=LEGACY):
    paths = [config.camera_weights, MODEL / 'depth_ranking.json', config.center,
             MODEL / 'pedestrian_surface_fit.json', CAMERA / 'balance_v2.json',
             Path(__file__).resolve(), Path(ranking.__file__).resolve(), *config.rankers.values()]
    if config is not LEGACY:
        paths.extend((config.camera_path('val'), config.output/'val_proposals.json',
                      ranking.DATA/'ImageSets/val.txt'))
    return {**lidar_inputs(config), **{str(path.relative_to(ROOT)): fingerprint(path) for path in paths}}


def validate(config=LEGACY):
    if (config.output / 'validation_selection.json').exists():
        raise ValueError('Validation parameters are already locked')
    data = load_batch2('val', config)
    _, _, _, _, ids, hashes = data
    evaluator = matcher()
    dimensions = ranking.training_dimensions(ids)
    rank_rule = read(MODEL / 'depth_ranking.json')['selected_on_validation']
    baseline = read(MODEL / 'pedestrian_surface_fit.json')['validation']['candidate']
    fit_report = read(config.center)
    if config is not LEGACY:
        trained = fit_report['files_sha256']
        required = {**lidar_inputs(config), **{
            str(path.relative_to(ROOT)): fingerprint(path) for path in config.rankers.values()
        }}
        if (fit_report['split'] != 'train' or fit_report['camera_imgsz'] != config.camera_imgsz
                or fit_report['camera_weights_sha256'] != fingerprint(config.camera_weights)
                or any(trained.get(path) != expected for path, expected in required.items())):
            raise ValueError('Refiner and center fit must be trained on this LiDAR and camera combination')
        if tuple(fit_report.get('size_prior_hwl', ranking.LENGTH_ONLY_PRIOR)) != config.size_prior_hwl:
            raise ValueError('Refiner training and fusion must use the same size prior')
    fit = ranking.restore_box_fit(fit_report)
    chosen, rank_grid = choose_ranker(data, evaluator, rank_rule, dimensions, config.rankers,
                                     size_prior_hwl=config.size_prior_hwl)
    geometry, rule, pedestrian, geometry_grid, threshold_grid = choose_geometry(
        data, evaluator, dimensions, chosen, fit, baseline, config.rankers, size_prior_hwl=config.size_prior_hwl,
        pedestrian_fp_budget=config.pedestrian_fp_budget)
    balanced, balance_evaluator = split_balance('val', hashes['primary_predictions_sha256'], config)
    old = read(CAMERA / 'balance_v2.json')
    selected, cyclist_grid = select_cyclist(balanced, balance_evaluator, old['policies'],
                                           old['validation_selection']['Cyclist']['balanced'])
    policies = {**old['policies'], 'Cyclist': selected['policy']}
    candidate = {'Pedestrian': pedestrian, **{
        category: balance_metrics(balanced, balance_evaluator, policies, category)
        for category in ('Car', 'Cyclist')
    }}
    result = {'frames': len(ids), 'inputs': hashes, 'files_sha256': inputs(config),
              'selected': {'ranker': chosen['ranker'], 'rule': rule, 'geometry': geometry,
                           'size_prior_hwl': config.size_prior_hwl,
                           'balance_policies': policies},
              'selection': {'ranker_and_geometry': 'Maximum validation 3D AP_R40, ties by F1.',
                            'pedestrian_display': 'Best F0.5 among thresholds meeting the old FP and FN if possible.',
                            'cyclist_display': 'Prefer meeting old FP and FN and precision >= 0.80, then maximize F1. Use F0.5 if precision floor cannot be met.'},
              'candidate': candidate, 'baseline': {'Pedestrian': baseline, **{
                  category: old['validation_selection'][category]['balanced'] for category in ('Car', 'Cyclist')
              }},
              'grids': {'ranker': rank_grid, 'geometry': geometry_grid, 'pedestrian_display': threshold_grid,
                        'cyclist_display': cyclist_grid}}
    if config.pedestrian_fp_budget is not None:
        result['selection']['pedestrian_display'] = 'Maximum Val recall within the fixed FP budget, ties by fewer FP.'
        result['selection']['pedestrian_fp_budget'] = config.pedestrian_fp_budget
    if config is not LEGACY:
        rows = []
        matches = geometry_matches(data, evaluator, dimensions, ranking.restore(config.rankers[chosen['ranker']]),
                                   rule, fit, [geometry], rows, size_priors={geometry: config.size_prior_hwl})
        if ranking.summarize(matches[geometry], evaluator, rule['score_threshold']) != pedestrian:
            raise ValueError('Selected validation geometry did not reproduce')
        result['ranked_predictions_sha256'] = save_ranked(config, 'val', rows)
    write(config.output / 'validation_selection.json', result)
    print('[locked validation]', json.dumps({'selected': result['selected'], 'metrics': candidate}), flush=True)


def evaluate_holdout(config=LEGACY):
    locked_path = config.output / 'validation_selection.json'
    locked = read(locked_path)
    if locked['files_sha256'] != inputs(config):
        raise ValueError('Model or evaluation inputs changed after validation')
    data = load_batch2('holdout', config)
    _, _, _, _, ids, hashes = data
    val_ids = set((ranking.DATA / 'ImageSets/val.txt').read_text().split())
    if val_ids.intersection(ids):
        raise ValueError('Holdout and validation overlap')
    selected = locked['selected']
    fit = ranking.restore_box_fit(read(config.center))
    model = ranking.restore(config.rankers[selected['ranker']])
    evaluator = matcher()
    geometry = tuple(selected['geometry'])
    size_prior = tuple(selected.get('size_prior_hwl', ranking.LENGTH_ONLY_PRIOR))
    rows = [] if config is not LEGACY else None
    held = geometry_matches(data, evaluator, ranking.training_dimensions(ids), model, selected['rule'],
                            fit, [geometry], rows, size_priors={geometry: size_prior})
    pedestrian = ranking.summarize(held[geometry], evaluator, selected['rule']['score_threshold'])
    balanced, balance_evaluator = split_balance('holdout', hashes['primary_predictions_sha256'], config)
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
              'baseline': baseline, 'candidate': candidate, 'candidate_minus_baseline': delta}
    if rows is not None:
        report['ranked_predictions_sha256'] = save_ranked(config, 'holdout', rows)
    write(config.output / 'holdout_comparison.json', report)
    print(json.dumps(report, indent=2), flush=True)


def save_ranked(config, split, rows):
    path = config.output/f'{split}_ranked.pkl'
    with path.open('xb') as stream:
        pickle.dump(rows, stream, protocol=pickle.HIGHEST_PROTOCOL)
    return fingerprint(path)


def config_files(path):
    """Find the inherited OpenPCDet configs using the same working directory as training."""
    dependencies = set()
    pending = [path]
    while pending:
        current = pending.pop()
        stack = [yaml.safe_load(current.read_text())]
        while stack:
            node = stack.pop()
            if not isinstance(node, dict):
                continue
            if '_BASE_CONFIG_' in node:
                inherited = (ROOT/'external/OpenPCDet/tools'/node['_BASE_CONFIG_']).resolve()
                if ROOT not in inherited.parents:
                    raise ValueError(f'Inherited model configuration is outside Song: {inherited}')
                if inherited != path and inherited not in dependencies:
                    dependencies.add(inherited)
                    pending.append(inherited)
            stack.extend(node.values())
    return tuple(sorted(dependencies))


def custom_inputs(args):
    if ranking.OUT not in args.output.resolve().parents:
        raise ValueError('Use an experiment directory under Song/outputs/three_class')
    checkpoint, config, weights, val, holdout = (
        path.resolve() if path else None for path in
        (args.checkpoint, args.model_config, args.camera_weights, args.camera_val, args.camera_holdout)
    )
    if not all((checkpoint, config, weights, val, args.imgsz)):
        raise ValueError('Specify --checkpoint, --model-config, --camera-weights, --camera-val and --imgsz')
    if args.imgsz <= 0 or args.imgsz % 32:
        raise ValueError('The camera input size must be a positive multiple of 32')
    output = args.output.resolve()
    if any(path is not None and ROOT not in path.parents
           for path in (checkpoint, config, weights, val, holdout)):
        raise ValueError('Keep all model and prediction files inside Song')
    if not all(path.is_file() for path in (checkpoint, config, weights)):
        raise ValueError('Provide completed LiDAR and camera checkpoints and a matching model configuration')
    dependencies = config_files(config)
    return FusionInputs(output, checkpoint, config, weights, args.imgsz, val, holdout,
                        output/'scheme_b_center_fit.json', {'retrained': output/'scheme_b_refiner.pt'},
                        dependencies, args.device, ranking.SCHEME_B_SIZE_PRIOR, args.pedestrian_fp_budget)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('stage', choices=('replay-batch2-val', 'collect-val', 'validate', 'collect-holdout', 'evaluate-holdout'))
    parser.add_argument('--output', type=Path, help='Custom run folder, or ranked pickle for replay-batch2-val')
    for option in ('checkpoint', 'model-config', 'camera-weights', 'camera-val', 'camera-holdout'):
        parser.add_argument(f'--{option}', type=Path)
    parser.add_argument('--imgsz', type=int)
    parser.add_argument('--pedestrian-fp-budget', type=int, help='Strict maximum validation pedestrian false positives')
    parser.add_argument('--device', choices=('cpu', 'cuda'), default='cpu', help='LiDAR proposal collection device')
    args = parser.parse_args()
    if args.pedestrian_fp_budget is not None and (not args.output or args.pedestrian_fp_budget < 0):
        parser.error('An FP budget needs a custom experiment directory and must be nonnegative')
    torch.set_num_threads(4)
    cv2.setNumThreads(1)
    if args.stage == 'replay-batch2-val':
        if not args.output or ranking.OUT not in args.output.resolve().parents or args.output.exists():
            parser.error('Specify a new ranked pickle under Song/outputs/three_class')
        replay_batch2_validation(args.output)
        return
    if not args.output and any((args.checkpoint, args.model_config, args.camera_weights, args.camera_val,
                               args.camera_holdout, args.imgsz, args.device != 'cpu')):
        parser.error('Custom model inputs require a new --output experiment directory')
    config = custom_inputs(args) if args.output else LEGACY
    config.output.mkdir(exist_ok=True)
    if args.stage == 'collect-val':
        collect('val', config)
    elif args.stage == 'validate':
        validate(config)
    elif args.stage == 'collect-holdout':
        locked = config.output / 'validation_selection.json'
        if not locked.is_file() or read(locked)['files_sha256'] != inputs(config):
            parser.error('Lock parameters on validation with the same inputs before collecting holdout proposals')
        collect('holdout', config)
    else:
        if (config.output / 'holdout_comparison.json').exists():
            parser.error('The locked configuration has already been evaluated on holdout')
        evaluate_holdout(config)


if __name__ == '__main__':
    main()
