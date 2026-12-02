#!/usr/bin/env python3
"""Compare length and width priors inside the locked fusion pipeline on KITTI validation."""
import argparse
from itertools import product
from pathlib import Path

import cv2
import torch

import evaluate_batch2_fusion as fusion
import evaluate_pedestrian_refinement as ranking


def evaluate(config):
    locked = fusion.read(config.output / 'validation_selection.json')
    data = fusion.load_batch2('val', config)
    _, _, _, _, ids, hashes = data
    if hashes != locked['inputs']:
        raise ValueError('Validation inputs differ from the locked fusion evaluation')
    policy = locked['selected']
    center_path = config.center
    ranker_path = config.rankers[policy['ranker']]
    for path in (center_path, ranker_path):
        if fusion.fingerprint(path) != locked['files_sha256'][str(path.relative_to(fusion.ROOT))]:
            raise ValueError(f'Fusion artifact changed after validation: {path}')

    geometry = tuple(policy['geometry'])
    baseline_prior = tuple(policy.get('size_prior_hwl', ranking.LENGTH_ONLY_PRIOR))
    evaluator = fusion.matcher()
    dimensions = ranking.training_dimensions(ids)
    variants = [(*geometry, length, width) for length, width in product((1., .5, 0.), repeat=2)]
    size_priors = {variant: (baseline_prior[0], variant[4], variant[3]) for variant in variants}
    matches = fusion.geometry_matches(data, evaluator, dimensions, ranking.restore(ranker_path),
                                      policy['rule'], ranking.restore_box_fit(fusion.read(center_path)),
                                      variants, size_priors=size_priors)
    cutoff = policy['rule']['score_threshold']
    results = []
    for variant in variants:
        counts = ranking.summarize(matches[variant], evaluator, cutoff)
        results.append({'length_blend': variant[3], 'width_blend': variant[4], **counts})
    baseline = next(row for row in results if (row['width_blend'], row['length_blend']) == baseline_prior[1:])
    if any(baseline[key] != value for key, value in locked['candidate']['Pedestrian'].items()):
        raise ValueError(f'Size-prior baseline failed to reproduce the original fusion metrics: {baseline}')
    return {'split': 'val', 'frames': len(ids), 'inputs': hashes, 'difficulty': 'KITTI Moderate',
            'validation_selection_sha256': fusion.fingerprint(config.output / 'validation_selection.json'),
            'height_prior_blend': baseline_prior[0], 'cutoff': cutoff, 'validation_fp_budget': baseline['fp'],
            'prior_dimensions_hwl_m': dimensions.tolist(), 'baseline': baseline, 'variants': results}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--report', type=Path, required=True)
    parser.add_argument('--output', type=Path, help='Custom fusion run folder')
    for option in ('checkpoint', 'model-config', 'camera-weights', 'camera-val'):
        parser.add_argument(f'--{option}', type=Path)
    parser.add_argument('--imgsz', type=int)
    args = parser.parse_args()
    if ranking.OUT not in args.report.resolve().parents or args.report.exists():
        parser.error('Use a new report path under Song/outputs/three_class')
    if args.output is None and any((args.checkpoint, args.model_config, args.camera_weights, args.camera_val, args.imgsz)):
        parser.error('Custom model inputs require --output')
    args.camera_holdout = None
    args.device = 'cpu'
    config = fusion.custom_inputs(args) if args.output else fusion.LEGACY
    torch.set_num_threads(4)
    cv2.setNumThreads(1)
    fusion.write(args.report, evaluate(config))


if __name__ == '__main__':
    main()
