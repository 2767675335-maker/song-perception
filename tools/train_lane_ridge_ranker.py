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
from evaluate_lane_holdout import ROOT, digest, dump, lane_matches, lane_overlaps, match_counts, metrics, rasterize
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


def proposals(model, segmenter, classes, row):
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
    return {'frame': row['frame'], 'clip': row['clip'], 'lighting': row['lighting'],
            'features': np.asarray(descriptors).reshape(-1, len(FEATURE_NAMES)),
            'hits': lane_matches(masks, row['reference']), 'suppression': suppression,
            'lines': [item['line']['points'] for item in pool], 'baseline': baseline}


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


def fit_validate(train):
    methods, trials = {}, []
    scores = {}
    for method, columns, protect in (('visual_only', CONTEXT.start, False),
                                     ('ridge_and_context', CONTEXT.stop, False),
                                     ('add_to_baseline', CONTEXT.stop, True)):
        valid = []
        for penalty in (.015, .08, .40):
            key = columns, penalty
            if key not in scores:
                folds = {clip: fit([row for row in train if row['clip'] != clip], penalty, columns)
                         for clip in {row['clip'] for row in train}}
                scores[key] = [probabilities(row, folds[row['clip']]) for row in train]
            for threshold in THRESHOLDS:
                totals, _ = measure(train, scores[key], threshold, protect)
                valid.append({'method': method, 'penalty': penalty, 'threshold': threshold, 'metrics': totals})
        selection = max(valid, key=criterion)
        methods[method] = (selection, fit(train, selection['penalty'], columns), protect)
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
    return {'baseline': baseline_counts(final, test), 'results': results}


def collect(rows, model, segmenter, classes, stage):
    generated = []
    for row in rows:
        generated.append(proposals(model, segmenter, classes, row))
        print(f'Collected {stage} proposals {row["frame"]}', flush=True)
    return generated


def load_frozen(path):
    report = json.loads(path.read_bytes())
    if (report['feature_names'] != list(FEATURE_NAMES) or report['clr_weights_sha256'] != digest(WEIGHTS)
            or report['vehicle_weights_sha256'] != digest(DEFAULT_SEG_WEIGHTS)):
        raise ValueError('Saved ranking model does not match features or source checkpoints')
    return {name: (result['selected'], tuple(np.asarray(value) for value in result['weights']),
                   result['protect_baseline']) for name, result in report['results'].items()}, report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--train', required=True, type=Path)
    parser.add_argument('--test', required=True, type=Path)
    parser.add_argument('--output', required=True, type=Path)
    parser.add_argument('--frozen', type=Path, help='Reuse frozen thresholds and weights without refitting')
    args = parser.parse_args()
    train_path, test_path, output = (path.resolve() for path in (args.train, args.test, args.output))
    if not all(path.is_relative_to(ROOT) for path in (train_path, test_path)) or output.parent != REPORTS or output.exists():
        parser.error('Use Song data and a new road_training output')
    train, test = (read_road_group(path) for path in (train_path, test_path))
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
    if args.frozen is None:
        methods, trials = fit_validate(collect(train, model, segmenter, classes, 'training'))
        test_scope = 'Previously benchmarked clips excluded from ranker training and parameter selection.'
        extra = {'trials': trials}
    else:
        frozen = args.frozen.resolve()
        if not frozen.is_relative_to(REPORTS):
            parser.error('Use a frozen report under road_training')
        methods, previous = load_frozen(frozen)
        if any(previous.get(key) != value for key, value in train_hashes.items()):
            raise ValueError('Training data do not match the report used to freeze the ranking model')
        test_scope = 'Single reviewer traced additional frames before inference. Results are grouped by lighting.'
        extra = {'frozen_report_sha256': digest(frozen)}
    final = collect(test, model, segmenter, classes, 'held-out')
    compared = evaluate_methods(final, test, methods)
    report = {'feature_names': FEATURE_NAMES, **train_hashes,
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
