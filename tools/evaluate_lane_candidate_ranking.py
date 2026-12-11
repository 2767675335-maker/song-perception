"""Train a lane candidate ranker with drive-isolated development folds."""
import argparse
from collections import Counter
import json
from pathlib import Path
from tempfile import TemporaryDirectory

import cv2
import numpy as np
from scipy.optimize import minimize
from scipy.special import expit
import torch
from ultralytics import YOLO

from audit_lane_ceiling import expanded_variants, light_profiles
from evaluate_clrernet_vehicle_mask import VEHICLES
from evaluate_lane_holdout import (
    OUTPUT as DEVELOPMENT, SIZE, digest, dump, lane_matches, lane_overlaps, match_counts, metrics, rasterize,
    read_manifest,
)
from evaluate_lane_release import REPORTS, TARGET_F1
from prepare_pointpainting_labels import DEFAULT_SEG_WEIGHTS
from run_clrernet_cpu import WEIGHTS, load_model


FEATURES = ('paint_fraction', 'median_contrast', 'upper_quartile_contrast', 'length_log',
            'vertical_fraction', 'horizontal_position', 'bottom_position', 'ambiguity_fraction',
            'network_vote_count', 'default_network_vote')
REGULARIZATION = (.03, .15, .50)
THRESHOLDS = tuple(np.arange(.2, .81, .05).round(2))
SUPPRESSION_OVERLAP = .70


def features(line, lightness, families):
    points = np.asarray(line['points'], np.float32)
    _, profile = light_profiles(points, lightness)
    center = profile[:, 9:14].max(axis=1)
    shoulders = np.maximum(profile[:, 1:6].mean(axis=1), profile[:, 17:22].mean(axis=1))
    contrast = center - shoulders
    x, y = points.T
    length = np.linalg.norm(np.diff(points, axis=0), axis=1).sum()
    return [np.mean(contrast >= 8), np.median(contrast), np.quantile(contrast, .75), np.log1p(length),
            np.ptp(y) / length, abs(x.mean() / SIZE[0] - .5), y.max() / SIZE[1],
            np.mean(abs(profile[:, 1:6].mean(axis=1) - profile[:, 17:22].mean(axis=1)) >= 20),
            len(families), 'original' in families]


def family(name):
    return name.split('_gap')[0] if '_gap' in name else name.partition('_')[0]


def prepare_rows(folder, entries, label_path, manifest, model, segmenter, classes, camera_views):
    labels = json.loads(label_path.read_bytes())
    if (labels['manifest_sha256'] != manifest
            or {entry['frame'] for entry in entries} != labels['frames'].keys()):
        raise ValueError('Label manifest mismatch')
    rows = []
    for entry in entries:
        frame = entry['frame']
        path = folder / entry['image']
        label = labels['frames'][frame]
        if label['reviewed'] is not True or digest(path) != entry['image_sha256']:
            raise ValueError(f'Unverified frame: {frame}')
        image = cv2.imread(str(path))
        lightness = cv2.cvtColor(image, cv2.COLOR_BGR2HLS)[:, :, 1].astype(np.float32)
        pool = {}
        for name, lines in expanded_variants(model, segmenter, classes, image, camera_views).items():
            for line in lines:
                masks = rasterize([line['points']])
                if masks:
                    mask, = masks
                    key = np.flatnonzero(mask).tobytes()
                    _, _, sources = pool.setdefault(key, (line, mask, {}))
                    source = family(name)
                    sources[source] = max(sources.get(source, 0.), line.get('confidence', 0.))
        candidates = list(pool.values())
        feature_rows = np.asarray([features(line, lightness, votes) + [max(votes.values())]
                                   for line, _, votes in candidates])
        masks = [mask for _, mask, _ in candidates]
        reference = rasterize(label['lines'])
        hits = lane_matches(masks, reference)
        overlaps = lane_overlaps(masks, masks)
        rows.append({'frame': frame, 'drive': entry.get('drive', entry.get('clip')), 'hits': hits,
                     'features': feature_rows.reshape(-1, len(FEATURES) + 1), 'overlaps': overlaps})
    return rows


def instance_weights(row):
    hits = row['hits']
    quality = np.square(row['match_coverage'] * hits)
    per_segment = quality / quality.sum(axis=0, keepdims=True).clip(min=1e-8)
    positive = per_segment.sum(axis=1)
    negatives = ~hits.any(axis=1)
    negative = negatives / max(1, np.count_nonzero(negatives))
    return positive, negative


def fit(rows, penalty, columns, *, balance_segments=False):
    x = np.concatenate([row['features'][:, :columns] for row in rows])
    labels = np.concatenate([row['hits'].any(axis=1).astype(float) for row in rows])
    if set(labels) != {0., 1.}:
        raise ValueError('Ranker training requires both positive and negative candidates')
    center, scale = x.mean(axis=0), x.std(axis=0)
    scale[scale < .000001] = 1.
    scaled = np.column_stack((np.ones(len(x)), (x - center) / scale))
    if balance_segments:
        positive, negative = (np.concatenate(values) for values in zip(*(instance_weights(row) for row in rows)))
        weights = .5 * (positive / positive.sum() + negative / negative.sum())
    else:
        weights = np.where(labels == 1, .5 / labels.sum(), .5 / (1 - labels).sum())

    def objective(coefs):
        logits = scaled @ coefs
        error = np.logaddexp(0, logits) - labels * logits
        reg = np.r_[0., coefs[1:]] * penalty
        return (weights @ error + .5 * (reg @ coefs),
                scaled.T @ (weights * (expit(logits) - labels)) + reg)

    optimized = minimize(objective, np.zeros(scaled.shape[1]), jac=True, method='L-BFGS-B')
    if not optimized.success:
        raise ValueError(f'Ranker fit failed: {optimized.message}')
    return center, scale, optimized.x


def probabilities(row, ranker):
    center, scale, coefs = ranker
    return expit(coefs[0] + ((row['features'][:, :len(center)] - center) / scale) @ coefs[1:])


def evaluate(rows, scores, threshold):
    result, total = {}, Counter()
    for row, probability in zip(rows, scores, strict=True):
        kept = []
        for index in np.argsort(-probability, kind='stable'):
            if probability[index] < threshold:
                break
            if kept and np.any(row['overlaps'][index, kept] >= SUPPRESSION_OVERLAP):
                continue
            kept.append(int(index))
        counts = match_counts(row['hits'][kept])
        result[row['frame']] = {'metrics': counts, 'candidates': len(probability), 'selected': kept}
        total.update(counts)
    return {'metrics': metrics(total), 'frames': result}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', required=True, type=Path)
    parser.add_argument('--camera-views', action='store_true')
    args = parser.parse_args()
    output = args.output.resolve()
    if output.parent != REPORTS or output.exists():
        parser.error('Use a new road_training output directory')
    torch.set_num_threads(4)
    cv2.setNumThreads(2)
    model, _ = load_model()
    segmenter = YOLO(str(DEFAULT_SEG_WEIGHTS))
    classes = [index for index, name in segmenter.names.items() if name in VEHICLES]
    if {segmenter.names[index] for index in classes} != VEHICLES:
        raise ValueError('Unexpected vehicle segmentation classes')
    entries, manifest = read_manifest()
    dev_labels = DEVELOPMENT / 'annotations_assistant_audit_v2.json'
    development = prepare_rows(DEVELOPMENT / 'blind', entries, dev_labels, manifest, model, segmenter,
                               classes, args.camera_views)
    trials = []
    columns_by_method = {'original_features': len(FEATURES), 'with_clrernet_confidence': len(FEATURES) + 1}
    selected, models = {}, {}
    for method, columns in columns_by_method.items():
        for penalty in REGULARIZATION:
            folds = {drive: fit([row for row in development if row['drive'] != drive], penalty, columns)
                     for drive in {row['drive'] for row in development}}
            scores = [probabilities(row, folds[row['drive']]) for row in development]
            for threshold in THRESHOLDS:
                trial = evaluate(development, scores, threshold)
                trials.append({'method': method, 'penalty': penalty, 'threshold': threshold, **trial['metrics']})
        selected[method] = max((trial for trial in trials if trial['method'] == method),
                               key=lambda trial: (trial['f1'], trial['tp'], -trial['fp']))
        models[method] = fit(development, selected[method]['penalty'], columns)
    print(dump(selected), end='', flush=True)
    checks = {}
    for lighting in ('day', 'night'):
        folder = REPORTS / f'lane_release_{lighting}_roads'
        manifest_path = folder / 'manifest.json'
        labels = folder / 'annotations.json'
        manifest_data = json.loads(manifest_path.read_bytes())
        rows = prepare_rows(folder, manifest_data['frames'], labels, digest(manifest_path), model, segmenter,
                            classes, args.camera_views)
        results = {method: evaluate(rows, [probabilities(row, fitted) for row in rows], selected[method]['threshold'])
                   for method, fitted in models.items()}
        checks[lighting] = {'methods': results, 'manifest_sha256': digest(manifest_path),
                            'annotations_sha256': digest(labels)}
    report = {'target_f1': TARGET_F1, 'features': (*FEATURES, 'maximum_clrernet_confidence'),
              'additional_camera_views': args.camera_views, 'duplicate_overlap': SUPPRESSION_OVERLAP,
              'models': {method: [value.tolist() for value in fitted] for method, fitted in models.items()},
              'development_trials': trials,
              'selected_on_development': selected, 'road_samples': checks,
              'development_manifest_sha256': manifest, 'development_labels_sha256': digest(dev_labels),
              'weights_sha256': digest(WEIGHTS), 'vehicle_weights_sha256': digest(DEFAULT_SEG_WEIGHTS),
              'scope': 'Development cross-validation holds out entire drives. Day/night are previously used comparisons.'}
    with TemporaryDirectory(dir=REPORTS) as stage:
        folder = Path(stage) / output.name
        folder.mkdir()
        (folder / 'report.json').write_text(dump(report))
        if output.exists():
            raise FileExistsError(output)
        folder.rename(output)
    print(dump({lighting: {method: row['metrics'] for method, row in check['methods'].items()}
                for lighting, check in checks.items()}), end='')


if __name__ == '__main__':
    main()
