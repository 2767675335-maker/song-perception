#!/usr/bin/env python3
"""Audit KITTI pedestrian misses and lock a validation-selected display threshold."""
import argparse
from collections import Counter, defaultdict
import hashlib
import json
from pathlib import Path

import numba
import numpy as np

from analyze_vehicle_errors import traced_matcher
import evaluate_pedestrian_refinement as ranking


IOU = .50
REASONS = ('localization', 'qualified_candidate', 'no_overlapping_candidate')
SPLITS = {'val': 1218, 'holdout': 986}


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def read_rows(split, path):
    infos, rows, ids, sha = ranking.load_split(split, path)
    if len(ids) != SPLITS[split]:
        raise ValueError(f'Expected {SPLITS[split]} {split} frames')
    return infos, rows, ids, sha


def frame_matches(infos, predictions, evaluator):
    matches = []
    for info, row in zip(infos, predictions, strict=True):
        gt = ranking.camera_boxes(info['annos'])
        # The exported ranking encodes removed rows with negative scores.
        scores = np.asarray(row['score'])
        if not np.isfinite(scores).all():
            raise ValueError(f'Non-finite ranking scores in {row["frame_id"]}')
        keep = scores >= 0.
        active = {key: value[keep] for key, value in row.items() if key != 'frame_id'}
        gt_data = np.column_stack((gt['bbox'], gt['alpha']))
        match = ranking.make_match(active, gt, gt_data, active['score'].astype(float), evaluator)
        matches.append(match)
    return matches


def metrics(counts):
    tp, fp, fn = map(int, counts)
    return {'tp': tp, 'fp': fp, 'fn': fn, 'recall': tp / max(tp + fn, 1),
            'precision': tp / max(tp + fp, 1)}


def require_baseline(stats, path):
    if path is None:
        return
    reference = json.loads(path.read_text())
    expected = reference['candidate']['Pedestrian']
    if (any(stats[key] != expected[key] for key in ('tp', 'fp', 'fn'))
            or not np.isclose(stats['ap_r40_percent'], expected['3d_ap_r40_percent'], rtol=0., atol=1e-8)):
        raise ValueError(f'Final metrics differ from the reference: {stats}')


def at_threshold(matches, compute, cutoff):
    total = np.zeros(3, dtype=np.int64)
    for match, _ in matches:
        total += compute(*match, cutoff, True)[:3]
    return metrics(total)


def full_ap(matches, evaluator):
    return ranking.ap_r40([match for match, _ in matches], sum(count for _, count in matches), evaluator)


def bin_depth(depth):
    if depth < 20:
        return '<20 m'
    return '20–40 m' if depth < 40 else '≥40 m'


def stage_iou(rows, gt, indexes, evaluator):
    targets = {key: gt[key][indexes] for key in ('name', 'boxes')}
    result = {}
    for stage, row in rows.items():
        dt = ranking.camera_boxes(row)
        same = dt['name'] == ranking.PED
        _, _, ignore, _ = evaluator['clean_data'](gt, dt, ranking.PED_ID, 1)
        boxes = dt['boxes'][same]
        eligible = np.asarray(ignore, dtype=int)[same] == 0
        radius = np.hypot(boxes[:, 1], boxes[:, 2]) * .5
        best = np.zeros((2, len(indexes)))
        for column, target in enumerate(targets['boxes']):
            target_radius = np.hypot(target[1], target[2]) * .5
            distance = np.hypot(boxes[:, 3] - target[3], boxes[:, 5] - target[5])
            nearby = distance <= (radius + target_radius + 1.e-4)
            prediction = {'name': dt['name'][same][nearby], 'boxes': boxes[nearby]}
            label = {key: targets[key][column:column + 1] for key in targets}
            overlap = ranking.overlaps(prediction, label)[:, 0]
            best[:, column] = (overlap.max(initial=0.), overlap[eligible[nearby]].max(initial=0.))
        result[stage] = best
    return result


def explain(misses, overlaps, match, cutoff):
    for column, target in enumerate(misses):
        stages = {key: {'any_3d_iou': float(pair[0][column]),
                        'eligible_3d_iou': float(pair[1][column])}
                  for key, pair in overlaps.items()}
        best_geometry = max(value['any_3d_iou'] for value in stages.values())
        best_eligible = max(value['eligible_3d_iou'] for value in stages.values())
        final_iou = match[0][:, target]
        eligible = match[4] == 0
        ranked = float(final_iou[eligible].max(initial=0.))
        if best_geometry > IOU:
            reason = 'qualified_candidate'
            if best_eligible <= IOU:
                detail = 'kitti_ignored_geometry'
            elif np.any(eligible & (match[2][:, -1] >= cutoff) & (final_iou > IOU)):
                detail = 'visible_but_unassigned'
            elif ranked > IOU:
                detail = 'below_display_cutoff'
            elif stages.get('before_fusion_filter', {}).get('eligible_3d_iou', 0.) > IOU:
                detail = 'lost_during_fusion_filter_or_geometry'
            elif stages.get('after_nms', {}).get('eligible_3d_iou', 0.) > IOU:
                detail = 'lost_after_detector_nms'
            elif ('after_nms' in stages
                  and stages.get('before_score_and_nms', {}).get('eligible_3d_iou', 0.) > IOU):
                detail = 'lost_during_detector_score_filter_or_nms'
            else:
                detail = 'lost_before_display_ranking'
        elif best_geometry > 0.:
            reason = 'localization'
            detail = 'iou_at_or_below_0.50'
        else:
            reason, detail = 'no_overlapping_candidate', 'zero_3d_overlap_in_exported_stages'
        yield target, reason, detail, stages


def audit(args, evaluator):
    infos, final, ids, prediction_sha = read_rows(args.split, args.final)
    paths = {}
    if args.pre_score:
        paths['before_score_and_nms'] = args.pre_score
    if args.post_nms:
        paths['after_nms'] = args.post_nms
    if args.pre_fusion_filter:
        paths['before_fusion_filter'] = args.pre_fusion_filter
    caches = {name: read_rows(args.split, path)[1] for name, path in paths.items()}
    matches = frame_matches(infos, final, evaluator)
    compute = evaluator['compute_statistics_jit']
    stats = {**at_threshold(matches, compute, args.cutoff), 'ap_r40_percent': full_ap(matches, evaluator)}
    require_baseline(stats, args.reference)
    tracer = traced_matcher()
    totals = Counter()
    details = Counter()
    groups = defaultdict(Counter)
    cases = []
    for i, (info, row, (match, _)) in enumerate(zip(infos, final, matches, strict=True)):
        gt = ranking.camera_boxes(info['annos'])
        tracer['trace'].clear()
        counts = tracer['compute_statistics_jit'](*match, args.cutoff, True)[:3]
        traced = Counter(kind for kind, _, _ in tracer['trace'])
        if tuple(traced[key] for key in ('TP', 'FP', 'FN')) != counts:
            raise ValueError(f'Incomplete assignment trace for {ids[i]}')
        misses = [target for kind, target, _ in tracer['trace'] if kind == 'FN']
        by_target = {}
        if misses:
            stages = {name: rows[i] for name, rows in caches.items()}
            stages['final_ranked'] = row
            overlaps = stage_iou(stages, gt, misses, evaluator)
            by_target = {target: (reason, detail, values)
                         for target, reason, detail, values in explain(misses, overlaps, match, args.cutoff)}
        for kind, target, _ in tracer['trace']:
            if kind not in ('TP', 'FN'):
                continue
            depth = float(gt['location'][target, 2])
            occ = int(gt['occluded'][target])
            distance = bin_depth(depth)
            bins = [groups['depth', distance], groups['occlusion', str(occ)],
                    groups['depth_and_occlusion', f'{distance} | {occ}']]
            for group in bins:
                group[kind.lower()] += 1
            if kind == 'FN':
                reason, detail, values = by_target[target]
                totals[reason] += 1
                details[detail] += 1
                for group in bins:
                    group[reason] += 1
                cases.append({'frame': ids[i], 'target_index': target, 'depth_m': depth,
                              'occlusion': occ, 'reason': reason, 'detail': detail, 'stages': values})
    if sum(totals.values()) != stats['fn']:
        raise ValueError('Per-object matches differ from aggregate KITTI counts')
    return {'split': args.split, 'frames': len(ids), 'cutoff': args.cutoff, 'baseline': stats,
            'has_pre_score_candidates': bool(args.pre_score),
            'scope': 'No candidate means zero 3D overlap in the supplied exports. The qualified group '
                     'can include KITTI-ignored boxes or assignment contention. Depth is KITTI camera z.',
            'inputs_sha256': {'final': prediction_sha, **{name: digest(path) for name, path in paths.items()}},
            'reason_counts': {name: totals[name] for name in REASONS},
            'detail_counts': dict(sorted(details.items())),
            'groups': [{'group': field, 'bin': label, 'tp': count['tp'], 'fn': count['fn'],
                        'recall': count['tp'] / (count['tp'] + count['fn']),
                        **{name: count[name] for name in REASONS}}
                       for (field, label), count in sorted(groups.items())], 'misses': cases}


def threshold_grid(matches, compute, baseline):
    """Sweep exact score boundaries by recomputing only affected frames."""
    events = defaultdict(list)
    current = []
    for index, (match, _) in enumerate(matches):
        valid = match[4] != -1
        for score in np.unique(match[2][valid, -1]):
            events[float(score)].append(index)
        current.append(np.asarray(compute(*match, np.inf, True)[:3], dtype=np.int64))
    total = np.sum(current, axis=0)
    grid = {}
    events[baseline]
    # Include the cutoff just above the highest score, which displays no boxes.
    events[float(np.nextafter(max(events), np.inf))]
    for cutoff, indexes in sorted(events.items(), reverse=True):
        for index in indexes:
            updated = np.asarray(compute(*matches[index][0], cutoff, True)[:3], dtype=np.int64)
            total += updated - current[index]
            current[index] = updated
        grid[cutoff] = metrics(total)
    return grid


def select(args, evaluator):
    infos, rows, ids, sha = read_rows('val', args.final)
    matches = frame_matches(infos, rows, evaluator)
    compute = evaluator['compute_statistics_jit']
    grid = threshold_grid(matches, compute, args.cutoff)
    original = grid[args.cutoff]
    ap = full_ap(matches, evaluator)
    require_baseline({**original, 'ap_r40_percent': ap}, args.reference)
    budget = original['fp']
    if args.budget_from:
        baseline = json.loads(args.budget_from.read_text())
        if baseline['frames'] != len(ids) or baseline.get('split', 'val') != 'val':
            raise ValueError('The false-positive budget must come from the validation split')
        budget = baseline['candidate']['Pedestrian']['fp']
    result = [{'label': 'published', 'cutoff': args.cutoff, **original, 'ap_r40_percent': ap}]
    used = {(original['tp'], original['fp'], original['fn'])}
    for ratio in (1., .95, .85):
        point_budget = int(budget * ratio)
        eligible = [(cutoff, point) for cutoff, point in grid.items() if point['fp'] <= point_budget]
        if eligible:
            cutoff, point = max(eligible, key=lambda row: (row[1]['tp'], -row[1]['fp'], row[0]))
            counts = (point['tp'], point['fp'], point['fn'])
            if counts not in used:
                result.append({'label': f'{ratio:.0%} of baseline validation FP', 'cutoff': cutoff,
                               'validation_fp_budget': point_budget, **point, 'ap_r40_percent': ap})
                used.add(counts)
    winner = max((point for point in result if point['fp'] <= budget), key=lambda point: (point['tp'], -point['fp']))
    return {'split': 'val', 'frames': len(ids), 'inputs_sha256': {'final': sha},
            'ap_r40_percent': ap, 'validation_fp_budget': budget,
            'budget_reference_sha256': digest(args.budget_from) if args.budget_from else None,
            'selection': 'Maximize validation recall within the baseline '
                         'validation false-positive count. Ties favor fewer false positives.',
            'operating_points': result, 'selected': winner}


def holdout(args, evaluator):
    locked = json.loads(args.selection.read_text())
    if locked['split'] != 'val' or locked['frames'] != SPLITS['val']:
        raise ValueError('A validation selection report is required')
    if locked['selected']['fp'] > locked.get('validation_fp_budget', locked['operating_points'][0]['fp']):
        raise ValueError('The selected cutoff exceeds the validation false-positive budget')
    infos, rows, ids, sha = read_rows('holdout', args.final)
    matches = frame_matches(infos, rows, evaluator)
    compute = evaluator['compute_statistics_jit']
    base_cutoff = next(row['cutoff'] for row in locked['operating_points'] if row['label'] == 'published')
    ap = full_ap(matches, evaluator)
    baseline = {**at_threshold(matches, compute, base_cutoff), 'ap_r40_percent': ap}
    require_baseline(baseline, args.reference)
    cutoff = float(locked['selected']['cutoff'])
    candidate = {**at_threshold(matches, compute, cutoff), 'ap_r40_percent': ap}
    gain = (candidate['recall'] - baseline['recall']) * 100
    return {'split': 'holdout', 'frames': len(ids), 'inputs_sha256': {'final': sha,
            'validation_selection': digest(args.selection)}, 'cutoff': cutoff, 'baseline': baseline,
            'candidate': candidate, 'recall_gain_percentage_points': gain,
            'evaluation': 'Reporting only. The cutoff and false-positive budget are set on validation.',
            'car_cyclist_scope': 'Same detections and score ranking. Only the pedestrian display cutoff changes.'}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    stages = parser.add_subparsers(dest='stage', required=True)
    for name in ('audit', 'select', 'holdout'):
        stage = stages.add_parser(name)
        stage.add_argument('--final', type=Path, required=True, help='Full OpenPCDet-style ranked prediction pickle')
        stage.add_argument('--output', type=Path, required=True)
        stage.add_argument('--reference', type=Path, help='Existing same-split fusion report for replay verification')
        if name != 'holdout':
            stage.add_argument('--cutoff', type=float, required=True, help='Published pedestrian display threshold')
        if name == 'audit':
            stage.add_argument('--split', choices=SPLITS, default='val')
            stage.add_argument('--pre-score', type=Path)
            stage.add_argument('--post-nms', type=Path)
            stage.add_argument('--pre-fusion-filter', type=Path)
        if name == 'holdout':
            stage.add_argument('--selection', type=Path, required=True)
        if name == 'select':
            stage.add_argument('--budget-from', type=Path, help='Separate baseline validation fusion report')
    args = parser.parse_args()
    if ranking.ROOT not in args.output.resolve().parents or args.output.exists():
        parser.error('Use a new output path under Song')
    if args.stage != 'holdout' and not np.isfinite(args.cutoff):
        parser.error('The display threshold must be finite')
    if args.stage == 'audit' and not any((args.pre_score, args.post_nms, args.pre_fusion_filter)):
        parser.error('Supply at least one earlier candidate stage')
    evaluator = ranking.functions()
    for key in ('image_box_overlap', 'compute_statistics_jit'):
        evaluator[key] = numba.njit(evaluator[key])
    report = {'audit': audit, 'select': select, 'holdout': holdout}[args.stage](args, evaluator)
    with args.output.open('x', encoding='utf-8') as stream:
        json.dump(report, stream, ensure_ascii=False, indent=2, allow_nan=False)
        stream.write('\n')
    print(args.output)


if __name__ == '__main__':
    main()
