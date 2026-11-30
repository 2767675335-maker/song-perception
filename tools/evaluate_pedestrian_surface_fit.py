#!/usr/bin/env python3
"""Evaluate foreground-point center corrections on the published pedestrian detections."""
import argparse
from collections import Counter
from itertools import product
import json
from pathlib import Path

import cv2
import numba
import numpy as np
import torch

from analyze_vehicle_errors import traced_matcher
import evaluate_pedestrian_refinement as ranking
from refine_camera_guided_geometry import guided, target_changes


BASE = (0., 0., 0.)
POLICIES = (BASE, *product((.25, .50), (.18, .30), (.55, .70, .80)))


def apply_geometry(row, indices, points, camera, info, policy):
    if len(policy) != 6:
        return ranking.apply_surface(row, indices, points, camera, info, policy[:3], policy[3:] or None)
    revised, shifted = ranking.apply_surface(row, indices, points, camera, info, policy[:3])
    _, blend, radius = policy[3:]
    matched, _ = ranking.matched_camera_boxes(revised, indices, camera, policy[2])
    boxes = ranking.ground_aligned_pedestrian_boxes(revised['boxes_lidar'][matched], points, blend, radius)
    changed = np.any(boxes != revised['boxes_lidar'][matched], axis=1)
    if changed.any():
        revised = ranking.projected_camera_row(revised, matched[changed], boxes[changed], info)
    return revised, np.union1d(shifted, matched[changed])


def evaluate(split, policies, expected, nms, model, box_fit, rank_rule, evaluator, surface_reference=None):
    infos, base, _, cameras, ids, fingerprints = ranking.load_evaluation(split, nms)
    _, alternatives, _, _ = ranking.load_split(split, ranking.SOURCE/f'{split}_{nms["selected_alternative"]}.pkl')
    if expected['inputs'] != fingerprints:
        raise ValueError(f'Split inputs differ for {split}')
    dimensions = ranking.training_dimensions(ids)
    matches = {policy: [] for policy in policies}
    changed = Counter()
    cutoff = rank_rule['score_threshold']
    tracer = traced_matcher()
    cases = []
    for i, (info, original, alternate, camera) in enumerate(zip(infos, base, alternatives, cameras, strict=True), 1):
        frame = original['frame_id']
        point_file = ranking.DATA/'training/velodyne'/f'{frame}.bin'
        points = np.fromfile(point_file, dtype=np.float32).reshape(-1, 4)
        row, pedestrians, scores, _ = ranking.refined_pedestrian_frame(
            original, alternate, points, camera, model, rank_rule, info, dimensions, box_fit)
        ground_truth = ranking.camera_boxes(info['annos'])
        target_data = np.column_stack((ground_truth['bbox'], ground_truth['alpha']))
        detection_scores = row['score'].astype(float)
        detection_scores[pedestrians] = scores
        reference, eligible = ranking.make_match(row, ground_truth, target_data, detection_scores, evaluator)
        matches[BASE].append((reference, eligible))
        for policy in policies[1:]:
            revised, indices = apply_geometry(row, pedestrians[scores >= 0.], points, camera, info, policy)
            match = reference
            if len(indices):
                boxes = ranking.camera_boxes(revised)
                overlap = reference[0].copy()
                overlap[indices] = ranking.overlaps({key: boxes[key][indices] for key in ('name', 'boxes')}, ground_truth)
                data = reference[2].copy()
                data[indices, :5] = np.column_stack((revised['bbox'][indices], revised['alpha'][indices]))
                flags = reference[4].copy()
                flags[indices] = (abs(data[indices, 3]-data[indices, 1]) < 25).astype(int)
                match = (overlap, reference[1], data, reference[3], flags, *reference[5:])
                changed[policy] += len(indices)
                if split == 'holdout':
                    if any(not np.array_equal(row[key][row['name'] != ranking.PED], revised[key][row['name'] != ranking.PED])
                           for key in ('boxes_lidar', 'bbox', 'score')):
                        raise ValueError('Surface adjustment changed a non-pedestrian row')
                    regained, lost = target_changes(reference, match, tracer, cutoff)
                    if regained or lost:
                        cases.append({'frame': frame, 'policy': describe(policy),
                                      'matched_after': regained, 'lost_after': lost})
            matches[policy].append((match, eligible))
        if i % 300 == 0 or i == len(ids):
            print(f'[{split}] {i}/{len(ids)}', flush=True)
    values = {policy: {**ranking.summarize(items, evaluator, cutoff), 'adjusted_boxes': changed[policy]}
              for policy, items in matches.items()}
    if any(values[BASE][key] != value for key, value in expected['candidate'].items()):
        raise ValueError(f'Failed to reproduce the published result on {split}')
    if surface_reference is not None:
        reference_policy, reference_metrics = surface_reference
        if values[reference_policy] != reference_metrics:
            raise ValueError(f'Failed to reproduce the surface fit on {split}')
    return {'frames': len(ids), 'inputs': fingerprints, 'changed_matches': cases}, values


def describe(policy):
    fields = ('blend', 'front_offset_m', 'min_projection_iou')
    if len(policy) == 5:
        fields += ('size_blend', 'foot_blend')
    if len(policy) == 6:
        fields += ('method', 'ground_blend', 'ground_radius_m')
    return dict(zip(fields, policy, strict=True))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path, required=True)
    methods = parser.add_mutually_exclusive_group()
    methods.add_argument('--silhouette', action='store_true', help='Compare size and foot position corrections')
    methods.add_argument('--ground', action='store_true', help='Compare ground height alignment')
    args = parser.parse_args()
    path = args.output.resolve()
    if guided.OUT not in path.parents or path.exists():
        parser.error('Use a new file under Song/outputs/three_class')
    torch.set_num_threads(4)
    cv2.setNumThreads(1)
    evaluator = ranking.functions()
    for name in ('image_box_overlap', 'compute_statistics_jit'):
        evaluator[name] = numba.njit(evaluator[name])
    fit_path = guided.MODEL/'robust_box_fit.json'
    depth_path = guided.MODEL/'depth_ranking.json'
    fit_report = json.loads(fit_path.read_text())
    depth = json.loads(depth_path.read_text())
    nms_path = ranking.SOURCE/'comparison.json'
    weights = guided.MODEL/'refiner.pt'
    if (ranking.sha256(depth_path) != fit_report['prior_report_sha256']
            or ranking.sha256(nms_path) != depth['nms_report_sha256']
            or ranking.sha256(weights) != depth['checkpoint_sha256']):
        raise ValueError('Published input fingerprints differ')
    nms = json.loads(nms_path.read_text())
    common = (nms, ranking.restore(weights), ranking.restore_box_fit(fit_report), depth['selected_on_validation'], evaluator)
    policies = POLICIES
    reference_policy = BASE
    surface_report = None
    if args.silhouette or args.ground:
        surface_path = guided.MODEL/'pedestrian_surface_fit.json'
        surface_report = json.loads(surface_path.read_text())
        if surface_report['published_center_fit_sha256'] != ranking.sha256(fit_path):
            raise ValueError('Published surface fit differs from the center fit')
        reference_policy = tuple(surface_report['selected_rule'][key]
                                 for key in ('blend', 'front_offset_m', 'min_projection_iou'))
        if args.ground:
            policies = (BASE, reference_policy,
                        *((.25, .18, overlap, 'ground', blend, radius)
                          for overlap, blend, radius in product((.55, .70), (.25, .50, .75), (.9, 1.4))))
        else:
            policies = (BASE, reference_policy,
                        *((blend, .18, overlap, size, foot)
                          for blend, overlap, (size, foot) in product((.25, .50), (.65, .70, .80),
                                                                      ((.35, 0.), (.60, 0.), (0., .25), (.35, .25)))))

    def assess(split, rules, section):
        check = (reference_policy, surface_report[section]['candidate']) if surface_report else None
        return evaluate(split, rules, fit_report[section], *common, surface_reference=check)

    validation, val = assess('val', policies, 'validation')
    feasible = [policy for policy in policies[1:] if val[policy]['fp'] <= val[reference_policy]['fp']
                and val[policy]['fn'] <= val[reference_policy]['fn']]
    selected = max(feasible or policies[1:], key=lambda policy: (val[policy]['3d_ap_r40_percent'], val[policy]['tp']))
    print(f'[validation] {selected}: {val[selected]}', flush=True)
    holdout, held = assess('holdout', tuple(dict.fromkeys((BASE, reference_policy, selected))), 'holdout')
    result = {'schema': 'song_pedestrian_surface_fit_v1', 'published_center_fit_sha256': ranking.sha256(fit_path),
              'selected_rule': describe(selected), 'cutoff': depth['selected_on_validation']['score_threshold'],
              'validation': {**validation, 'baseline': val[BASE], 'candidate': val[selected],
                             'grid': [{**describe(key), **value} for key, value in val.items()]},
              'holdout': {**holdout, 'baseline': held[BASE], 'candidate': held[selected]}}
    if surface_report:
        result['schema'] = 'song_pedestrian_ground_fit_v1' if args.ground else 'song_pedestrian_silhouette_fit_v1'
        result['published_surface_fit_sha256'] = ranking.sha256(surface_path)
        result['validation']['published'] = val[reference_policy]
        result['holdout']['published'] = held[reference_policy]
    with path.open('x') as stream:
        json.dump(result, stream, indent=2, allow_nan=False)
        stream.write('\n')
    print(f'[holdout] {held[selected]}', flush=True)


if __name__ == '__main__':
    main()
