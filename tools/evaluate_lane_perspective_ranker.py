"""Fit a paint-candidate ranker on older routes and score fixed diagnostic groups."""
from collections import Counter, defaultdict
import json

import cv2
import numpy as np

from evaluate_lane_candidate_ranking import FEATURES, features, fit, probabilities
from evaluate_lane_holdout import MIN_OVERLAP, ROOT, digest, dump, lane_overlaps, match_counts, metrics, rasterize
from evaluate_lane_perspective_paint import (
    DATASETS, HORIZONS, OUTPUT as PAINT_REPORT, RANKER_DEVELOPMENT, load_group, paint_candidates,
)
from evaluate_lane_release import REPORTS
from train_lane_ridge_ranker import ROAD_FEATURES, road_context


OUTPUT = REPORTS / 'lane_perspective_ranker_1211.json'
SOURCES = ('clrernet', 'clrernet_road_focus')
EXTRA_FEATURES = ('paint_response', 'full_overlap', 'focus_overlap', 'full_output')
PENALTIES = (.05, .30)
CUTOFFS = (.50, .60, .70, .80, .90)


def candidates(row, previous, paint):
    lightness = cv2.cvtColor(row['pixels'], cv2.COLOR_BGR2HLS)[:, :, 1].astype(np.float32)
    pools = {source: previous[source] for source in SOURCES} | {'paint': paint}
    unique = {}
    for source, predictions in pools.items():
        for line in predictions:
            masks = rasterize([line['points']])
            if not masks:
                continue
            mask, = masks
            key = np.flatnonzero(mask).tobytes()
            item = unique.setdefault(key, {'line': line, 'mask': mask, 'sources': set(),
                                           'response': 0., 'confidence': 0.})
            item['sources'].add('original' if source == 'clrernet' else source)
            item['response'] = max(item['response'], line.get('paint_score', 0.))
            item['confidence'] = max(item['confidence'], line.get('confidence', 0.))
    items = list(unique.values())
    masks = [item['mask'] for item in items]
    overlap = lane_overlaps(masks, masks)
    baseline = np.array(['original' in item['sources'] for item in items], dtype=bool)
    focused = np.array(['clrernet_road_focus' in item['sources'] for item in items], dtype=bool)
    agreement = [overlap[:, group].max(axis=1, initial=0.) for group in (baseline, focused)]
    appearance = np.asarray([features(item['line'], lightness, item['sources']) for item in items])
    strength = np.asarray([item['response'] for item in items])
    confidence = np.asarray([item['confidence'] for item in items])
    lines = [item['line']['points'] for item in items]
    geometry = road_context(lines, confidence, strength)
    descriptors = np.column_stack((appearance.reshape(len(items), len(FEATURES)), strength,
                                   *agreement, baseline, geometry))
    truth = row['reference']
    coverage = np.minimum(lane_overlaps(masks, truth), lane_overlaps(truth, masks).T)
    return {'frame': row['frame'], 'clip': row['clip'], 'lighting': row['lighting'],
            'lines': lines, 'features': descriptors, 'hits': coverage >= MIN_OVERLAP, 'match_coverage': coverage,
            'suppression': (overlap >= .60) & (overlap.T >= .60), 'baseline': np.flatnonzero(baseline)}


def prepare(group, archived=None):
    for row, previous in load_group(group):
        if archived is None:
            paint = [line for horizon in HORIZONS for line in paint_candidates(row['pixels'], horizon, 6)]
        else:
            paint = archived['frames'][row['frame']]['wide_candidates']
        yield candidates(row, previous, paint)


def measure(rows, score_rows, cutoff, preserve, record=False):
    totals = defaultdict(Counter)
    frames = {}
    for row, scores in zip(rows, score_rows, strict=True):
        chosen = row['baseline'].tolist() if preserve else []
        for index in np.argsort(-scores, kind='stable'):
            if scores[index] < cutoff:
                break
            if index in chosen or row['suppression'][index, chosen].any():
                continue
            chosen.append(int(index))
        counts = match_counts(row['hits'][chosen])
        totals[row['lighting']].update(counts)
        if record:
            frames[row['frame']] = {'counts': counts, 'chosen': [row['lines'][i] for i in chosen]}
    return {'metrics': {group: metrics(counts) for group, counts in totals.items()}, 'frames': frames}


def rank(result):
    metrics_by_light = result['metrics']
    rates = [metrics_by_light[light]['f1'] for light in ('day', 'night')]
    return min(rates), sum(rates), -sum(values['fp'] for values in metrics_by_light.values())


def main():
    if OUTPUT.exists():
        raise FileExistsError(OUTPUT)
    cv2.setNumThreads(2)
    trial_source = json.loads(PAINT_REPORT.read_bytes())
    sets = DATASETS | RANKER_DEVELOPMENT
    inputs = {}
    for group, (data_name, report_name) in sets.items():
        dataset = ROOT / 'data/processed' / data_name
        fingerprint = {'manifest': digest(dataset / 'manifest.json'),
                       'annotations': digest(dataset / 'annotations.json'),
                       'baseline': digest(REPORTS / report_name / 'report.json')}
        if group in DATASETS and trial_source['inputs'][group] != fingerprint:
            raise ValueError(f'Paint report fingerprint mismatch: {group}')
        inputs[group] = fingerprint
    development = [row for group in ('development', *RANKER_DEVELOPMENT) for row in prepare(group)]
    baseline = measure(development, [np.full(len(row['lines']), -np.inf) for row in development], 1., True)
    clips = {row['clip'] for row in development}
    features_count = len(FEATURES) + len(EXTRA_FEATURES) + len(ROAD_FEATURES)
    trials = []
    for penalty in PENALTIES:
        folds = {clip: fit([row for row in development if row['clip'] != clip], penalty, features_count,
                          balance_segments=True) for clip in sorted(clips)}
        scores = [probabilities(row, folds[row['clip']]) for row in development]
        for cutoff in CUTOFFS:
            for preserve in (True, False):
                result = measure(development, scores, cutoff, preserve)
                trials.append({'penalty': penalty, 'cutoff': cutoff, 'preserve_baseline': preserve,
                               'metrics': result['metrics']})
    best = max(trials, key=rank)
    parameters = fit(development, best['penalty'], features_count, balance_segments=True)
    diagnostics = {}
    for group, trial in trial_source['diagnostics'].items():
        rows = list(prepare(group, trial))
        if any(row['clip'] in clips for row in rows):
            raise ValueError(f'Ranker development shares routes with {group}')
        scores = [probabilities(row, parameters) for row in rows]
        diagnostics[group] = {'baseline': trial['metrics'],
                              'ranked': measure(rows, scores, best['cutoff'], best['preserve_baseline'], True)}
    report = {'scope': 'Leave-one-clip-out selection on older groups. Diagnostic replays.',
              'paint_report_sha256': digest(PAINT_REPORT), 'inputs': inputs,
              'features': (*FEATURES, *EXTRA_FEATURES, *ROAD_FEATURES),
              'development_baseline': baseline['metrics'], 'selection': best,
              'beats_development_baseline': rank(best) > rank(baseline), 'trials': trials,
              'parameters': [value.tolist() for value in parameters], 'diagnostics': diagnostics}
    with OUTPUT.open('x') as stream:
        stream.write(dump(report))
    print(dump({'development_baseline': baseline['metrics'], 'selection': best,
                'diagnostics': {group: result['ranked']['metrics']
                                for group, result in diagnostics.items()}}), end='')


if __name__ == '__main__':
    main()
