"""Learn to rank lane and paint-ridge proposals with a drive-disjoint test."""
import argparse
from collections import Counter
from hashlib import sha256
import json
from pathlib import Path
from tempfile import TemporaryDirectory

import cv2
import numpy as np
import torch
from ultralytics import YOLO

from audit_lane_ceiling import expanded_variants
from evaluate_lane_candidate_ranking import FEATURES, family, features, fit, probabilities
from evaluate_lane_holdout import (MIN_OVERLAP, ROOT, SIZE, digest, dump, lane_matches, lane_overlaps,
                                   match_counts, metrics, rasterize)
from evaluate_lane_paint_ridges import paint_ridges
from evaluate_lane_release import REPORTS
from evaluate_clrernet_vehicle_mask import VEHICLES, mask_vehicles
from prepare_pointpainting_labels import DEFAULT_SEG_WEIGHTS
from run_clrernet_cpu import WEIGHTS, load_model
from train_visible_lane_segments import read_road_group


BASELINE = 'original_short_gap_snap_support_75'
THRESHOLDS = (.30, .40, .50, .55, .60, .65, .70, .75, .80)
FEATURE_NAMES = (*FEATURES, 'clr_confidence', 'ridge_strength', 'baseline_vote', 'baseline_support',
                 'combined_model_and_ridge', 'local_saturation', 'scene_luminance')
CONTEXT = slice(len(FEATURES) + 1, len(FEATURE_NAMES))
ROAD_FEATURES = ('vanishing_residual', 'vanishing_consensus', 'neighbor_dashes',
                 'upper_dash_support', 'lower_dash_support', 'perspective_length',
                 'transverse_neighbors')


def vanishing_point(points, confidence):
    """Use confident curves to propose the road direction and score global consensus."""
    origin = points[:, 0]
    vectors = points[:, 1] - origin
    length = np.linalg.norm(vectors, axis=1).clip(min=1.)
    directions = vectors / length[:, None]
    normals = np.column_stack((-directions[:, 1], directions[:, 0]))
    valid = np.flatnonzero((np.abs(vectors[:, 1]) >= 15) & (confidence >= .30))
    order = sorted(valid, key=lambda i: confidence[i] * min(float(length[i]), 95), reverse=True)[:24]
    hypotheses = []
    for position, left in enumerate(order):
        for right in order[position+1:]:
            basis = normals[[left, right]]
            if abs(np.linalg.det(basis)) < .24:
                continue
            uv = np.linalg.solve(basis, (basis * origin[[left, right]]).sum(axis=1))
            if 120 <= uv[0] <= 840 and 160 <= uv[1] <= 395:
                hypotheses.append(uv)
    prior = np.array([SIZE[0]/2, SIZE[1]*.51])
    if not hypotheses:
        return prior, 0.
    grid = np.asarray(hypotheses)
    separation = np.abs(grid @ normals[order].T - (normals[order] * origin[order]).sum(axis=1))
    weights = confidence[order] * np.minimum(length[order], 95.)
    support = np.exp(-.5*(separation/17.)**2) @ weights
    support *= np.exp(-.5 * np.square((grid-prior)/[370., 124.]).sum(axis=1))
    best = int(np.argmax(support))
    return grid[best], float(support[best]/weights.sum())


def road_context(lines, confidence, strength):
    """Measure projected heading and repeated-dash support without using labels."""
    if not lines:
        return np.empty((0, len(ROAD_FEATURES)))
    points = np.asarray([[line[0], line[-1]] for line in lines], dtype=float)
    midpoints = points.mean(axis=1)
    chord = points[:, 1] - points[:, 0]
    lengths = np.linalg.norm(chord, axis=1).clip(min=1.)
    tangent = chord / lengths[:, None]
    normal = tangent[:, ::-1] * [-1., 1.]
    center, confidence_at_center = vanishing_point(points, confidence)
    residual = np.abs(((center-midpoints)*normal).sum(axis=1))
    gaps = midpoints[None, :, :] - midpoints[:, None, :]
    distance = np.linalg.norm(gaps, axis=2).clip(min=1.)
    alongside = np.abs((gaps * normal[:, None]).sum(axis=2))
    similarity = np.abs(tangent @ tangent.T)
    pointing = (alongside <= np.minimum(19, 5+distance*.10)) & (similarity >= .93)
    candidate_gap = (distance > np.maximum(18., (lengths[:, None]+lengths[None, :])*.52)) & (distance < 160)
    plausible = ((confidence[None, :] >= .35) | (strength[None, :] >= 11.))
    linked = pointing & candidate_gap & plausible
    # Count separated neighbors by spatial bins so overlapping predictions cast one vote.
    buckets = (midpoints / [24., 18.]).astype(int)
    total, upper, lower = [], [], []
    for i, neighbors in enumerate(linked):
        positions = np.flatnonzero(neighbors)
        total.append(len(np.unique(buckets[positions], axis=0)))
        upper.append(bool(np.any(midpoints[positions, 1] < midpoints[i, 1]-14)))
        lower.append(bool(np.any(midpoints[positions, 1] > midpoints[i, 1]+14)))
    crosswise = (similarity > .94) & (alongside >= 15.) & (alongside < 82.)
    crosswise &= (np.abs((gaps*tangent[:, None]).sum(axis=2)) <= 20.) & plausible
    sideways = np.count_nonzero(crosswise, axis=1).clip(max=8)
    scale = np.maximum(28., midpoints[:, 1]-center[1])
    return np.column_stack((np.log1p(residual), np.full(len(lines), confidence_at_center),
                            np.log1p(total), upper, lower, lengths/scale, sideways))


def proposals(model, segmenter, classes, row, include_road=False):
    image = row['pixels']
    vehicle_mask, _ = mask_vehicles(segmenter, image, classes)
    sources = expanded_variants(model, segmenter, classes, image, True, vehicle_mask=vehicle_mask)
    sources['independent_ridge'] = paint_ridges(image, vehicle_mask)
    candidates, baseline = {}, []
    for name, group in sources.items():
        for line in group:
            masks = rasterize([line['points']])
            if not masks:
                continue
            mask, = masks
            key = sha256(mask.tobytes()).digest()
            item = candidates.setdefault(key, {'line': line, 'mask': mask, 'families': set(),
                                               'confidence': 0., 'ridge': 0., 'baseline': False})
            item['families'].add(family(name))
            item['confidence'] = max(item['confidence'], line.get('confidence', 0.))
            item['ridge'] = max(item['ridge'], line.get('ridge_strength', 0.))
            if name == BASELINE:
                item['baseline'] = True
                baseline.append(mask)
    pool = list(candidates.values())
    color = cv2.cvtColor(image, cv2.COLOR_BGR2HLS).astype(np.float32)
    lightness = np.ascontiguousarray(color[:, :, 1])
    scene_brightness = float(np.median(lightness[280:490, 200:760]))
    masks = [item['mask'] for item in pool]
    support = lane_overlaps(masks, baseline).max(axis=1) if baseline else np.zeros(len(pool))
    descriptors = []
    for item, agreement in zip(pool, support, strict=True):
        saturation = color[:, :, 2][item['mask'] > 0].mean()
        descriptors.append([*features(item['line'], lightness, item['families']), item['confidence'],
                            item['ridge'], item['baseline'], agreement,
                            bool(item['ridge'] and item['confidence']), saturation, scene_brightness])
    overlaps = lane_overlaps(masks, masks)
    suppression = (overlaps >= .65) & (overlaps.T >= .65)
    lines = [item['line']['points'] for item in pool]
    matrix = np.asarray(descriptors).reshape(-1, len(FEATURE_NAMES))
    if include_road:
        matrix = np.column_stack((matrix, road_context(lines, np.asarray([item['confidence'] for item in pool]),
                                                       np.asarray([item['ridge'] for item in pool]))))
    coverage = np.minimum(lane_overlaps(masks, row['reference']), lane_overlaps(row['reference'], masks).T)
    return {'frame': row['frame'], 'clip': row['clip'], 'lighting': row['lighting'],
            'features': matrix, 'match_coverage': coverage,
            'hits': coverage >= MIN_OVERLAP, 'suppression': suppression,
            'lines': lines, 'baseline': baseline}


def count_at_threshold(row, chances, threshold, protect_baseline):
    accepted = []
    if protect_baseline:
        # Retain the fixed model output while testing novel additions only.
        accepted.extend(np.flatnonzero(row['features'][:, FEATURE_NAMES.index('baseline_vote')]).tolist())
    for index in np.argsort(-chances, kind='stable'):
        if chances[index] < threshold:
            break
        if index in accepted or row['suppression'][index, accepted].any():
            continue
        accepted.append(int(index))
    return accepted, match_counts(row['hits'][accepted])


def measure(rows, scores, threshold, protect_baseline=False, include_frames=False):
    totals = {lighting: Counter(tp=0, fp=0, fn=0) for lighting in sorted({row['lighting'] for row in rows})}
    frames = {}
    for row, chances in zip(rows, scores, strict=True):
        chosen, counts = count_at_threshold(row, chances, threshold, protect_baseline)
        totals[row['lighting']].update(counts)
        if include_frames:
            frames[row['frame']] = {'metrics': counts, 'candidate_count': len(chances),
                                    'predictions': [row['lines'][i] for i in chosen]}
    return {name: metrics(total) for name, total in totals.items()}, frames


def criterion(trial):
    scores = [value['f1'] or 0 for value in trial['metrics'].values()]
    return min(scores), sum(scores), -sum(value['fp'] for value in trial['metrics'].values())


def fit_validate(train, include_road=False):
    methods, trials = {}, []
    scores = {}
    configurations = [('visual_only', CONTEXT.start, False, False),
                      ('ridge_and_context', CONTEXT.stop, False, False),
                      ('add_to_baseline', CONTEXT.stop, True, False)]
    if include_road:
        width = CONTEXT.stop + len(ROAD_FEATURES)
        configurations.extend([('road_geometry', width, False, False),
                               ('road_geometry_segment_balance', width, False, True)])
    for method, columns, protect, balance_segments in configurations:
        valid = []
        for penalty in (.015, .08, .40):
            key = columns, penalty, balance_segments
            if key not in scores:
                folds = {clip: fit([row for row in train if row['clip'] != clip], penalty, columns,
                                  balance_segments=balance_segments)
                         for clip in {row['clip'] for row in train}}
                scores[key] = [probabilities(row, folds[row['clip']]) for row in train]
            for threshold in THRESHOLDS:
                totals, _ = measure(train, scores[key], threshold, protect)
                valid.append({'method': method, 'penalty': penalty, 'threshold': threshold, 'metrics': totals})
        selection = max(valid, key=criterion)
        methods[method] = (selection, fit(train, selection['penalty'], columns,
                                          balance_segments=balance_segments), protect)
        trials.extend(valid)
    return methods, trials


def baseline_counts(rows, annotated):
    totals = {lighting: Counter() for lighting in sorted({row['lighting'] for row in rows})}
    truth = {row['frame']: row['reference'] for row in annotated}
    for row in rows:
        totals[row['lighting']].update(match_counts(lane_matches(row['baseline'], truth[row['frame']])))
    return {name: metrics(total) for name, total in totals.items()}


def evaluate_methods(final, test, methods):
    results = {}
    for name, (selected, weights, protect) in methods.items():
        scores = [probabilities(row, weights) for row in final]
        measured, frames = measure(final, scores, selected['threshold'], protect, include_frames=True)
        results[name] = {'selected': selected, 'weights': [value.tolist() for value in weights],
                         'protect_baseline': protect, 'held_out_metrics': measured, 'frames': frames}
    ceiling = {lighting: Counter(tp=0, fp=0, fn=0) for lighting in {row['lighting'] for row in final}}
    for row in final:
        measured = match_counts(row['hits'])
        ceiling[row['lighting']].update(tp=measured['tp'], fn=measured['fn'])
    return {'baseline': baseline_counts(final, test), 'results': results,
            'candidate_ceiling_assuming_zero_false_positives': {name: metrics(ceiling[name]) for name in sorted(ceiling)}}


def collect(rows, model, segmenter, classes, stage, include_road):
    generated = []
    for row in rows:
        generated.append(proposals(model, segmenter, classes, row, include_road))
        print(f'Collected {stage} proposals {row["frame"]}', flush=True)
    return generated


def load_frozen(path, feature_names):
    report = json.loads(path.read_bytes())
    if (report['feature_names'] != list(feature_names) or report['clr_weights_sha256'] != digest(WEIGHTS)
            or report['vehicle_weights_sha256'] != digest(DEFAULT_SEG_WEIGHTS)):
        raise ValueError('Saved ranking model does not match features or source checkpoints')
    return {name: (result['selected'], tuple(np.asarray(value) for value in result['weights']),
                   result['protect_baseline']) for name, result in report['results'].items()}, report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--train', required=True, type=Path)
    parser.add_argument('--train-more', nargs='+', type=Path, default=[])
    parser.add_argument('--test', required=True, type=Path)
    parser.add_argument('--road-context', action='store_true')
    parser.add_argument('--output', required=True, type=Path)
    parser.add_argument('--frozen', type=Path, help='Reuse frozen thresholds and weights without refitting')
    args = parser.parse_args()
    train_path, test_path, output = (path.resolve() for path in (args.train, args.test, args.output))
    additions = [path.resolve() for path in args.train_more]
    if not all(path.is_relative_to(ROOT) for path in (train_path, test_path, *additions)) or output.parent != REPORTS or output.exists():
        parser.error('Use Song data and a new road_training output')
    train, test = (read_road_group(path) for path in (train_path, test_path))
    train.extend(row for path in additions for row in read_road_group(path))
    for field in ('frame', 'source_sha256', 'image_sha256'):
        if len({row[field] for row in train}) != len(train):
            raise ValueError(f'Training duplicates {field}')
    for field in ('clip', 'source_sha256', 'image_sha256'):
        if {row[field] for row in train} & {row[field] for row in test}:
            raise ValueError(f'Training and test share {field}')
    torch.set_num_threads(4)
    cv2.setNumThreads(2)
    model, _ = load_model()
    segmenter = YOLO(str(DEFAULT_SEG_WEIGHTS))
    classes = [index for index, name in segmenter.names.items() if name in VEHICLES]
    if {segmenter.names[i] for i in classes} != VEHICLES:
        raise ValueError('Unexpected segmentation classes')
    train_hashes = {f'training_{name}_sha256': digest(train_path/f'{name}.json')
                    for name in ('manifest', 'annotations')}
    if additions:
        train_hashes['additional_training_sets'] = {
            str(path.relative_to(ROOT)): {name: digest(path/f'{name}.json') for name in ('manifest', 'annotations')}
            for path in additions}
    feature_names = (*FEATURE_NAMES, *ROAD_FEATURES) if args.road_context else FEATURE_NAMES
    if args.frozen is None:
        methods, trials = fit_validate(collect(train, model, segmenter, classes, 'training', args.road_context),
                                       args.road_context)
        test_scope = 'Previously benchmarked clips excluded from ranker training and parameter selection.'
        extra = {'trials': trials}
    else:
        frozen = args.frozen.resolve()
        if not frozen.is_relative_to(REPORTS):
            parser.error('Use a frozen report under road_training')
        methods, previous = load_frozen(frozen, feature_names)
        if any(previous.get(key) != value for key, value in train_hashes.items()):
            raise ValueError('Training data do not match the report used to freeze the ranking model')
        test_scope = 'Single reviewer traced additional frames before inference. Results are grouped by lighting.'
        extra = {'frozen_report_sha256': digest(frozen)}
    final = collect(test, model, segmenter, classes, 'held-out', args.road_context)
    compared = evaluate_methods(final, test, methods)
    report = {'feature_names': feature_names, **train_hashes,
              'test_manifest_sha256': digest(test_path/'manifest.json'),
              'test_annotations_sha256': digest(test_path/'annotations.json'),
              'clr_weights_sha256': digest(WEIGHTS), 'vehicle_weights_sha256': digest(DEFAULT_SEG_WEIGHTS),
              'selection': 'Leave-one-clip-out training only. Thresholds maximize the lower day/night F1.',
              'test_scope': test_scope, **extra, **compared}
    with TemporaryDirectory(dir=REPORTS) as directory:
        stage = Path(directory)/output.name
        stage.mkdir()
        (stage/'report.json').write_text(dump(report))
        if output.exists():
            raise FileExistsError(output)
        stage.rename(output)
    print(dump({'baseline': compared['baseline'],
                **{key: value['held_out_metrics'] for key, value in compared['results'].items()}}), end='')


if __name__ == '__main__':
    main()
