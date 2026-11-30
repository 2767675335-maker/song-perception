#!/usr/bin/env python3
"""Measure and correct localization errors in camera-guided pedestrian proposals."""
import argparse
from itertools import product
import json
from pathlib import Path

import cv2
import numba
import numpy as np
import torch

import evaluate_camera_guided_pedestrians as guided
import evaluate_pedestrian_refinement as ranking
from analyze_vehicle_errors import traced_matcher


BASELINE = (0., 0., 1.)
POLICIES = tuple(product((0., .50, 1.), (0., .50), (1., .95, .90)))
CONSENSUS_POLICIES = (BASELINE, *product(('consensus',), (.50, 1.), (0., .50, 1.), (1., .95, .90)))
SURFACE_POLICIES = (BASELINE, *product(('surface',), (.50, 1.), (.18, .30), (1., .90, .85)))
SURFACE_BASELINE = ('surface', .50, .18, 1.)
SILHOUETTE_POLICIES = (BASELINE, SURFACE_BASELINE,
                       *product(('silhouette',), (.50, .85, 1.), (.0, .35, .70), (.0, .25)))
RESELECTION_POLICIES = (BASELINE, SURFACE_BASELINE,
                        *product(('reselect',), (0., .35, .70), (0., .25, .50)))
LATERAL_POLICIES = (BASELINE, SURFACE_BASELINE,
                    *product(('lateral',), (.75, 1.), (.10, .15, .20), (.18, .30)))


def revised_boxes(row, indices, camera_boxes, calib, policy):
    """Blend the image-plane residual at the LiDAR depth and resize about the feet."""
    from pcdet.utils.box_utils import boxes3d_lidar_to_kitti_camera

    horizontal, vertical, size = policy
    boxes = row['boxes_lidar'][indices].copy()
    camera = boxes3d_lidar_to_kitti_camera(boxes.copy(), calib)
    projection = row['bbox'][indices]
    residual_x = (camera_boxes[:, [0, 2]].mean(axis=1) - projection[:, [0, 2]].mean(axis=1))
    residual_y = camera_boxes[:, 3] - projection[:, 3]
    old_bottom = camera[:, :3]
    new_bottom = old_bottom.copy()
    new_bottom[:, 0] += horizontal*np.clip(residual_x*camera[:, 2]/calib.fu, -.35, .35)
    new_bottom[:, 1] += vertical*np.clip(residual_y*camera[:, 2]/calib.fv, -.25, .25)
    boxes[:, :3] += calib.rect_to_lidar(new_bottom) - calib.rect_to_lidar(old_bottom)
    boxes[:, 2] += boxes[:, 5]*(size-1.)/2.
    boxes[:, 3:6] *= size
    return boxes


def consensus_boxes(row, indices, camera_indices, camera_boxes, calib, added, policy):
    _, consensus, horizontal, size = policy
    _, _, iou, _, scores, _, depths, _, _ = added
    corrected = revised_boxes(row, indices, camera_boxes, calib, (horizontal, 0., size))
    centers = row['boxes_lidar'][:, :3]
    for offset, (proposal, image) in enumerate(zip(indices, camera_indices, strict=True)):
        neighbors = ((iou[:, image] >= .45) & (abs(depths-depths[proposal]) <= .45)
                     & (np.linalg.norm(centers-centers[proposal], axis=1) <= .55))
        weights = np.exp(6.*(scores[neighbors, image]-scores[proposal, image]))
        consensus_center = np.average(centers[neighbors], axis=0, weights=weights)
        corrected[offset, :3] += consensus*(consensus_center-centers[proposal])
    return corrected


def target_changes(original, revised, tracer, cutoff):
    compute = tracer['compute_statistics_jit']
    statuses = []
    for match in (original, revised):
        tracer['trace'].clear()
        compute(*match, cutoff, True)
        statuses.append({target for kind, target, _ in tracer['trace'] if kind == 'TP'})
    return sorted(statuses[1]-statuses[0]), sorted(statuses[0]-statuses[1])


def original_failure(row, truth, matrix, eligible):
    valid = np.flatnonzero(eligible)
    if len(valid) == 0 or matrix[valid].max() <= .10 or matrix[valid].max() > .50:
        return None
    target = valid[np.argmax(matrix[valid])]
    box, label = row.copy(), truth[target]
    counterfactuals = []
    for fields in (slice(3, 6), slice(0, 3), slice(6, 7)):
        substitute = box.copy()
        substitute[fields] = label[fields]
        counterfactuals.append(float(ranking.overlaps(
            {'name': [ranking.PED], 'boxes': substitute[None, :]},
            {'name': [ranking.PED], 'boxes': label[None, :]})[0, 0]))
    return {'target': int(target), 'original_iou': float(matrix[target]), 'replace_center_iou': counterfactuals[0],
            'replace_size_iou': counterfactuals[1], 'replace_yaw_iou': counterfactuals[2]}


def evaluate_split(split, cache, fit_report, proposal_report, nms, model, fit, rank_rule, evaluator, policies):
    section = 'validation' if split == 'val' else split
    proposal_rule = tuple(proposal_report['selected_rule'][key] for key in guided.FIELDS)
    cutoff = rank_rule['score_threshold']
    trace = traced_matcher()
    changes = {}

    def inspect(frame, info, geometry, points, camera, original, eligible, added):
        selected = {}
        combined, = guided.apply_rule([(original, eligible, added)], proposal_rule, selected_proposals=selected)
        if not selected:
            return
        indices, camera_indices = selected[0]
        full_match, _ = combined
        first = len(original[2])
        camera_boxes = np.asarray([item['bbox'] for item in camera])[camera_indices]
        calib = ranking.module.Calibration(str(ranking.DATA/'training/calib'/f'{frame}.txt'))
        gt = ranking.camera_boxes(info['annos'])
        camera_row = ranking.camera_boxes(geometry)
        trace['trace'].clear()
        trace['compute_statistics_jit'](*full_match, cutoff, True)
        false_positives = {idx for kind, _, idx in trace['trace'] if kind == 'FP'}
        failures = {}
        for offset, index in enumerate(indices):
            slot = first+offset
            if slot in false_positives:
                failure = original_failure(camera_row['boxes'][index], gt['boxes'], full_match[0][slot], original[3] == 0)
                if failure is not None:
                    failures[slot] = failure
        alternatives = {BASELINE: full_match}
        for policy in policies:
            if policy == BASELINE:
                continue
            current_indices, current_camera = indices, camera_indices
            current_match = full_match
            if policy[0] == 'reselect':
                _, image_weight, consensus_weight = policy

                def priority(extra, pairs, scores):
                    _, _, overlap, _, _, _, depths, _, vertical_span = extra
                    proposal, image = pairs.T
                    depth_agreement = np.abs(depths[proposal, None]-depths[None, :]) <= .30
                    votes = (depth_agreement * (overlap[:, image].T >= .55)).sum(axis=1)
                    return (scores + image_weight*overlap[proposal, image]
                            + consensus_weight*np.log1p(votes)/3.
                            + .10*np.minimum(vertical_span[proposal], .80))

                reselection = {}
                alternative, = guided.apply_rule([(original, eligible, added)], proposal_rule,
                                                 selected_proposals=reselection, pair_priority=priority)
                current_match, _ = alternative
                current_indices, current_camera = reselection[0]
            current_boxes = np.asarray([item['bbox'] for item in camera])[current_camera]
            if policy[0] == 'silhouette':
                boxes = ranking.camera_scaled_pedestrian_boxes(
                    geometry, indices, camera_boxes, calib, points, info['image']['image_shape'], *policy[1:])
            elif policy[0] == 'lateral':
                _, gain, minimum, offset = policy
                boxes = ranking.surface_boxes(geometry, indices, camera_boxes, calib, points,
                                              (.50, offset, 1.), lateral_blend=gain, min_ray_shift=minimum)
            elif policy[0] in ('surface', 'reselect'):
                surface = SURFACE_BASELINE[1:] if policy[0] == 'reselect' else policy[1:]
                boxes = ranking.surface_boxes(geometry, current_indices, current_boxes, calib, points, surface)
            elif policy[0] == 'consensus':
                boxes = consensus_boxes(geometry, indices, camera_indices, camera_boxes, calib, added, policy)
            else:
                boxes = revised_boxes(geometry, indices, camera_boxes, calib, policy)
            projected = ranking.projected_camera_row(geometry, current_indices, boxes, info)
            transformed = ranking.camera_boxes(projected)
            matches = current_match[0].copy()
            matches[first:] = ranking.overlaps({key: transformed[key][current_indices] for key in ('name', 'boxes')}, gt)
            data = current_match[2].copy()
            data[first:, :5] = np.column_stack((projected['bbox'][current_indices], projected['alpha'][current_indices]))
            flags = current_match[4].copy()
            flags[first:] = (abs(data[first:, 3]-data[first:, 1]) < 25).astype(int)
            alternatives[policy] = (matches, full_match[1], data, full_match[3], flags, *full_match[5:])
        changes[frame] = (alternatives, failures)

    frames, metadata = guided.prepare(split, cache, fit_report[section], nms, model, fit, rank_rule, evaluator, inspect)
    ids = (ranking.DATA/'ImageSets'/f'{split}.txt').read_text().split()
    original = ranking.summarize([(match, eligible) for match, eligible, _ in frames], evaluator, cutoff)
    if original != fit_report[section]['candidate'] or metadata['inputs'] != proposal_report[section]['inputs']:
        raise ValueError(f'Published baseline or proposal inputs did not reproduce for {split}')
    results = {}
    for policy in policies:
        outcomes, case_rows = [], []
        recovered, lost, crossed = 0, 0, 0
        for frame, (match, eligible, _) in zip(ids, frames, strict=True):
            if frame in changes:
                alternatives, failures = changes[frame]
                first_added = len(match[2])
                match = alternatives[policy]
                recovered_ids, lost_ids = target_changes(alternatives[BASELINE], match, trace, cutoff)
                recovered += len(recovered_ids)
                lost += len(lost_ids)
                for slot, row in failures.items():
                    if policy[0] == 'reselect':
                        visible = match[2][first_added:, -1] >= cutoff
                        iou = float(match[0][first_added:, row['target']][visible].max(initial=0.))
                    else:
                        iou = float(match[0][slot, row['target']])
                    crossed += iou > .50
                    case_rows.append({'frame': frame, **row, 'revised_iou': iou,
                                      'additional_target_matched': row['target'] in recovered_ids})
            outcomes.append((match, eligible))
        results[policy] = {**ranking.summarize(outcomes, evaluator, cutoff),
                           'formerly_low_iou_boxes_crossing_threshold': int(crossed),
                           'recovered_targets_vs_unmodified_additions': recovered,
                           'lost_targets_vs_unmodified_additions': lost,
                           'cases': case_rows}
    reference = proposal_report[section]['candidate']
    if any(results[BASELINE][key] != value for key, value in reference.items()):
        raise ValueError(f'Existing camera-guided additions did not reproduce for {split}')
    return {**metadata, 'published': original}, results


def encode_policy(policy):
    if policy[0] == 'lateral':
        return dict(zip(('method', 'lateral_blend', 'minimum_ray_shift_m', 'front_offset_m'), policy, strict=True))
    if policy[0] == 'reselect':
        return dict(zip(('method', 'image_weight', 'depth_consensus_weight'), policy, strict=True))
    if policy[0] == 'silhouette':
        return dict(zip(('method', 'surface_blend', 'size_blend', 'foot_blend'), policy, strict=True))
    if policy[0] == 'surface':
        return dict(zip(('method', 'surface_blend', 'front_offset_m', 'size_factor'), policy, strict=True))
    if policy[0] == 'consensus':
        return dict(zip(('method', 'consensus_blend', 'camera_horizontal_blend', 'size_factor'), policy, strict=True))
    return dict(zip(('camera_horizontal_blend', 'camera_vertical_blend', 'size_factor'), policy, strict=True))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path, required=True)
    methods = parser.add_mutually_exclusive_group()
    methods.add_argument('--consensus', action='store_true', help='Fit the box center from nearby proposals as well')
    methods.add_argument('--surface', action='store_true', help='Fit the box center from foreground LiDAR points')
    methods.add_argument('--silhouette', action='store_true', help='Fit center and adapt box size using camera projection')
    methods.add_argument('--reselect', action='store_true', help='Reselect 3D boxes using image and depth agreement')
    methods.add_argument('--lateral', action='store_true', help='Use separate depth and lateral correction gains')
    args = parser.parse_args()
    path = args.output.resolve()
    if guided.OUT not in path.parents or path.exists():
        parser.error('Use a new file below Song/outputs/three_class')
    torch.set_num_threads(4)
    cv2.setNumThreads(1)
    evaluator = ranking.functions()
    for name in ('image_box_overlap', 'compute_statistics_jit'):
        evaluator[name] = numba.njit(evaluator[name])
    fit_file = guided.MODEL/'robust_box_fit.json'
    depth_file = guided.MODEL/'depth_ranking.json'
    proposal_file = guided.MODEL/'camera_guided_proposals.json'
    proposal = json.loads(proposal_file.read_text())
    fit = json.loads(fit_file.read_text())
    depth = json.loads(depth_file.read_text())
    nms_file = ranking.SOURCE/'comparison.json'
    weights = guided.MODEL/'refiner.pt'
    if (ranking.sha256(fit_file) != proposal['published_center_fit_sha256']
            or ranking.sha256(depth_file) != fit['prior_report_sha256']
            or ranking.sha256(nms_file) != depth['nms_report_sha256']
            or ranking.sha256(weights) != depth['checkpoint_sha256']):
        raise ValueError('Published input fingerprints differ')
    model = ranking.restore(weights)
    fit_parameters = ranking.restore_box_fit(fit)
    nms = json.loads(nms_file.read_text())
    common = (fit, proposal, nms, model, fit_parameters, depth['selected_on_validation'], evaluator)
    if args.lateral:
        policies = LATERAL_POLICIES
    elif args.reselect:
        policies = RESELECTION_POLICIES
    elif args.silhouette:
        policies = SILHOUETTE_POLICIES
    elif args.surface:
        policies = SURFACE_POLICIES
    elif args.consensus:
        policies = CONSENSUS_POLICIES
    else:
        policies = POLICIES
    validation, trial = evaluate_split('val', guided.MODEL.parent/'camera_guided_val.pkl', *common, policies)
    selected = max(policies, key=lambda policy: (trial[policy]['3d_ap_r40_percent'], -trial[policy]['fp']))
    print(f'[validation] {selected}: {trial[selected]["3d_ap_r40_percent"]:.3f}, '
          f'FP {trial[selected]["fp"]}, FN {trial[selected]["fn"]}', flush=True)
    foreground_reference = args.silhouette or args.reselect or args.lateral
    comparison = (BASELINE, SURFACE_BASELINE, selected) if foreground_reference else (BASELINE, selected)
    holdout, held = evaluate_split('holdout', guided.MODEL.parent/'camera_guided_holdout.pkl', *common,
                                   tuple(dict.fromkeys(comparison)))
    output = {'schema': 'song_camera_guided_geometry_v1', 'iou_3d': .50, 'difficulty': 'KITTI Moderate',
              'proposal_rule_sha256': ranking.sha256(proposal_file), 'selected_rule': encode_policy(selected),
              'validation': {**validation, 'uncorrected_additions': trial[BASELINE], 'candidate': trial[selected],
                             'grid': [{**encode_policy(policy), **{k: v for k, v in scores.items() if k != 'cases'}}
                                      for policy, scores in trial.items()]},
              'holdout': {**holdout, 'uncorrected_additions': held[BASELINE], 'candidate': held[selected]}}
    if foreground_reference:
        for section, scores in (('validation', trial), ('holdout', held)):
            output[section]['foreground_reference'] = scores[SURFACE_BASELINE]
    with path.open('x') as stream:
        json.dump(output, stream, indent=2, allow_nan=False)
        stream.write('\n')
    print(f'[holdout] {held[selected]["3d_ap_r40_percent"]:.3f}, FP {held[selected]["fp"]}, FN {held[selected]["fn"]}', flush=True)


if __name__ == '__main__':
    main()
