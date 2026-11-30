#!/usr/bin/env python3
"""Select a depth adjustment on KITTI validation, then check the holdout."""
import argparse
import json
from pathlib import Path

import numba
import numpy as np
import torch

import evaluate_pedestrian_refinement as ranking

MODEL = ranking.OUT/'pedestrian_refinement_v1/fit_camera_adjusted'
SHIFTS = (-.30, .0, .30)


def evaluate_split(split, shifts, source, model, evaluator, threshold):
    infos, base, union, camera, ids, hashes = ranking.load_evaluation(split, source)
    dimensions = ranking.training_dimensions(ids)
    _, prepared = ranking.evaluated_frames(infos, base, union, camera,
                                           ranking.dataset_features(union), model, dimensions, evaluator, (0.,))
    # R11 uses the same interpolated precision curve as R40.
    evaluator_r11 = {**evaluator, 'get_mAP_R40': lambda curve: float(curve[::4].mean()*100)}
    results = {}
    for shift in shifts:
        ranked = [ranking.rerank(frame, 1., 1.05, 0., 0., shift) for frame in prepared[0.]]
        metric = ranking.summarize(ranked, evaluator, threshold)
        metric['3d_ap_r11_percent'] = ranking.summarize(ranked, evaluator_r11, threshold)['3d_ap_r40_percent']
        results[shift] = metric
    return {'frames': len(ids), 'inputs': hashes}, results


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', required=True, type=Path)
    args = parser.parse_args()
    output = args.output.resolve()
    if ranking.OUT not in output.parents or output.exists():
        parser.error('Use a new output file under Song/outputs/three_class')
    torch.set_num_threads(4)
    original = json.loads((MODEL/'report.json').read_text())
    weights = MODEL/'refiner.pt'
    if ranking.sha256(weights) != original['checkpoint_sha256']:
        raise ValueError('Unexpected ranking checkpoint')
    model = ranking.restore(weights)
    source_path = ranking.SOURCE/'comparison.json'
    source = json.loads(source_path.read_text())
    evaluator = ranking.functions()
    evaluator['image_box_overlap'] = numba.njit(evaluator['image_box_overlap'])
    evaluator['compute_statistics_jit'] = numba.njit(evaluator['compute_statistics_jit'])
    threshold = round(original['selected_on_validation']['score_threshold'], 6)
    validation, grid = evaluate_split('val', SHIFTS, source, model, evaluator, threshold)
    selected = max(SHIFTS, key=lambda shift: grid[shift]['3d_ap_r40_percent'])
    holdout, held = evaluate_split('holdout', tuple(dict.fromkeys((0., selected))), source, model, evaluator, threshold)
    for section, item, baseline in (('validation', validation, grid[0.]), ('holdout', holdout, held[0.])):
        reference = original[section]
        if item['inputs'] != reference['inputs'] or any(
                baseline[key] != reference['candidate'][key] for key in ('tp', 'fp', 'fn', '3d_ap_r40_percent')):
            raise ValueError(f'Failed to reproduce {section} baseline')
    report = {'checkpoint_sha256': original['checkpoint_sha256'],
              'prior_report_sha256': ranking.sha256(MODEL/'report.json'),
              'nms_report_sha256': ranking.sha256(source_path),
              'selected_on_validation': {**original['selected_on_validation'], 'score_threshold': threshold,
                                         'depth_quality_shift': selected},
              'validation_grid': [{'depth_quality_shift': key, **value} for key, value in grid.items()],
              'validation': {**validation, 'baseline': grid[0.], 'candidate': grid[selected]},
              'holdout': {**holdout, 'baseline': held[0.], 'candidate': held[selected]},
              'evaluation': 'KITTI Moderate, 3D IoU 0.50, same cached candidate pool and display cutoff.',
              'scope': 'Previously used development holdout, drive-isolated from training and validation.'}
    with output.open('x') as stream:
        json.dump(report, stream, indent=2)
        stream.write('\n')
    print(json.dumps({key: report[key] for key in ('selected_on_validation', 'validation', 'holdout')}, indent=2))


if __name__ == '__main__':
    main()
