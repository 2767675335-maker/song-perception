"""Test perspective-scaled paint segmentation on frozen lane-detection outputs."""
from collections import Counter, defaultdict
import json

import cv2
import numpy as np

from evaluate_lane_ground_motion import union
from evaluate_lane_holdout import ROOT, SIZE, digest, dump, lane_matches, match_counts, metrics, rasterize
from evaluate_lane_release import REPORTS
from train_visible_lane_segments import read_road_group


DATASETS = {
    'development': ('lane_style_blind_1210', 'lane_focus_development_1211'),
    'kitti_six_drives': ('lane_day_kitti_six_drives_1211', 'lane_day_kitti_six_drives_1211'),
    'night': ('lane_night_queue_1211', 'lane_night_queue_eval_1211'),
    'crosscamera': ('lane_crosscamera_blind_1210', 'lane_focus_crosscamera_1211'),
}
RANKER_DEVELOPMENT = {
    'development_first': ('lane_f1_blind_1210', 'lane_blind_eval_1210'),
    'development_reserve': ('lane_f1_blind_reserve_1210', 'lane_blind_reserve_eval_1210'),
}
THRESHOLDS = (6, 10, 16, 24)
HORIZONS = (200, 240)
OUTPUT = REPORTS / 'lane_perspective_paint_1211.json'


def paint_candidates(image, horizon, cutoff):
    """Detect elongated paint components in coordinates with row-dependent width."""
    lightness = cv2.cvtColor(image, cv2.COLOR_BGR2HLS)[:, :, 1].astype(np.float32)
    top = max(260, horizon + 35)
    y, u = np.mgrid[top:SIZE[1], -1250:1251].astype(np.float32)
    scale = (y - horizon) / 230.
    x = SIZE[0] / 2 + u * scale
    view = cv2.remap(lightness, x, y, cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)
    view = cv2.GaussianBlur(view, (3, 3), 0)
    kernels = [cv2.getStructuringElement(cv2.MORPH_RECT, (width, 1)) for width in (7, 15, 25)]
    response = np.maximum.reduce([cv2.morphologyEx(view, cv2.MORPH_TOPHAT, kernel) - width * .12
                                  for width, kernel in zip((7, 15, 25), kernels, strict=True)])
    support = ((response >= cutoff) & (x >= 12) & (x < SIZE[0] - 12)).astype(np.uint8)
    support = cv2.morphologyEx(support, cv2.MORPH_OPEN, np.ones((5, 1), np.uint8))
    count, labels, stats, _ = cv2.connectedComponentsWithStats(support)
    candidates = []
    for index in range(1, count):
        left, first_row, width, height, area = stats[index]
        if height < 10 or area < 24 or width > 2.5 * height:
            continue
        labels_roi = labels[first_row:first_row + height, left:left + width]
        row_ids = np.arange(height)
        centers = []
        strengths = []
        for row in row_ids:
            columns = np.flatnonzero(labels_roi[row] == index) + left
            weights = response[first_row + row, columns]
            centers.append(np.average(columns, weights=weights))
            strengths.append(weights.max())
        image_y = first_row + row_ids + top
        image_x = SIZE[0] / 2 + (np.asarray(centers) - 1250) * (image_y - horizon) / 230.
        points = np.column_stack((image_x, image_y))
        # Robust line fitting rejects components formed by branches of a surface seam.
        direction_x, direction_y, origin_x, origin_y = cv2.fitLine(
            points.astype(np.float32), cv2.DIST_HUBER, 0, .01, .01).ravel()
        residual = abs((image_x - origin_x) * direction_y - (image_y - origin_y) * direction_x)
        if np.quantile(residual, .8) > 3.5 or abs(direction_y) < .35:
            continue
        span_y = image_y[[0, -1]]
        span_x = origin_x + (span_y - origin_y) * direction_x / direction_y
        line = np.column_stack((span_x, span_y)).clip(0, np.asarray(SIZE) - 1)
        if np.linalg.norm(line[1] - line[0]) >= 16:
            candidates.append({'points': line.tolist(), 'paint_score': float(np.median(strengths)),
                               'horizon': horizon})
    return candidates


def load_group(group):
    data_name, report_name = (DATASETS | RANKER_DEVELOPMENT)[group]
    data = ROOT / 'data/processed' / data_name
    report = REPORTS / report_name / 'report.json'
    archived = json.loads(report.read_bytes())
    if any(archived[f'{name}_sha256'] != digest(data / f'{name}.json')
           for name in ('manifest', 'annotations')):
        raise ValueError(f'Image or reference mismatch: {data_name}')
    for row in read_road_group(data):
        if row['lighting'] in ('day', 'night'):
            frame = archived['groups'][row['lighting']]['frames'][row['frame']]
            yield row, frame['predictions']


def compare(group, thresholds, audit=False):
    totals = defaultdict(lambda: defaultdict(Counter))
    frames = {}
    for row, previous in load_group(group):
        reference = row['reference']
        baseline = previous['clrernet']
        variants = {'baseline': baseline}
        for threshold in thresholds:
            candidates = [line for horizon in HORIZONS
                          for line in paint_candidates(row['pixels'], horizon, threshold)]
            candidates.sort(key=lambda item: item['paint_score'], reverse=True)
            variants[f'top_hat_{threshold}'] = union(baseline, candidates)
        scores = {name: match_counts(lane_matches(rasterize(line['points'] for line in lines), reference))
                  for name, lines in variants.items()}
        if audit:
            pool = [line for lines in previous.values() for line in lines]
            added = [line for horizon in HORIZONS
                     for line in paint_candidates(row['pixels'], horizon, min(THRESHOLDS))]
            coverage = {}
            for name, lines in (('previous_pool', pool), ('expanded_pool', pool + added)):
                hits = lane_matches(rasterize(line['points'] for line in lines), reference)
                coverage[name] = (np.flatnonzero(hits.any(axis=0)) + 1).tolist()
                scores[name] = {**match_counts(hits), 'fp': 0}
            frames[row['frame']] = {'lighting': row['lighting'], 'scores': scores,
                                    'matched_reference_indices': coverage, 'predictions': variants,
                                    'wide_candidates': added}
        for name, score in scores.items():
            totals[row['lighting']][name].update(score)
    return {'metrics': {light: {mode: metrics(score) for mode, score in modes.items()}
                        for light, modes in totals.items()}, 'frames': frames}


def main():
    cv2.setNumThreads(2)
    development = compare('development', THRESHOLDS)['metrics']

    def rank(threshold):
        rates = [development[light][f'top_hat_{threshold}']['f1'] for light in ('day', 'night')]
        return min(rates), sum(rates), threshold

    selected = max(THRESHOLDS, key=rank)
    diagnostics = {group: compare(group, (selected,), audit=True)
                   for group in DATASETS if group != 'development'}
    inputs = {}
    for group, (data_name, report_name) in DATASETS.items():
        data = ROOT / 'data/processed' / data_name
        inputs[group] = {name: digest(path) for name, path in {
            'manifest': data / 'manifest.json', 'annotations': data / 'annotations.json',
            'baseline': REPORTS / report_name / 'report.json'}.items()}
    report = {'scope': 'Development-only threshold selection and previously evaluated diagnostics.',
              'inputs': inputs, 'selected_threshold': selected, 'horizons': HORIZONS,
              'development': development, 'diagnostics': diagnostics}
    with OUTPUT.open('x') as stream:
        stream.write(dump(report))
    print(dump({'threshold': selected, 'development': development,
                'diagnostics': {name: value['metrics'] for name, value in diagnostics.items()}}), end='')


if __name__ == '__main__':
    main()
