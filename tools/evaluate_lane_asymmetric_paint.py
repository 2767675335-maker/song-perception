"""Compare symmetric and asymmetric paint evidence along cached OpenLane curves."""
from collections import Counter, defaultdict
import json

import cv2
import numpy as np

from evaluate_lane_ground_motion import union
from evaluate_lane_holdout import ROOT, counts, digest, dump, lane_matches, match_counts, metrics, rasterize
from evaluate_lane_release import REPORTS
from train_visible_lane_segments import read_road_group


SOURCE = REPORTS / 'lane_openlane_scnn_1211'
DATASETS = {
    'development': ('lane_style_blind_1210', 'lane_focus_development_1211'),
    'day': ('lane_day_kitti_reserve_1211', 'lane_day_kitti_eval_1211'),
    'night': ('lane_night_queue_1211', 'lane_night_queue_eval_1211'),
    'crosscamera': ('lane_crosscamera_blind_1210', 'lane_focus_crosscamera_1211'),
}
THRESHOLDS = (4, 8, 12, 16)
SIDE_PENALTIES = {'symmetric': 1., 'asymmetric': .35}


def profiles(curve, lightness):
    points = np.asarray(curve['points'], dtype=np.float32)
    distance = np.r_[0., np.linalg.norm(np.diff(points, axis=0), axis=1).cumsum()]
    if distance[-1] < 16.:
        return
    locations = np.arange(0., distance[-1] + .01, 2.)
    centers = np.column_stack([np.interp(locations, distance, axis) for axis in points.T])
    smooth = cv2.blur(centers, (1, 7))
    tangent = np.gradient(smooth, axis=0)
    normal = (tangent[:, ::-1] * [-1., 1.]) / np.maximum(
        np.linalg.norm(tangent, axis=1, keepdims=True), .01)
    offsets = np.arange(-25, 26)
    coordinates = centers[:, None] + normal[:, None] * offsets[None, :, None]
    x, y = coordinates.astype(np.float32).transpose(2, 0, 1)
    values = cv2.remap(lightness, x, y, cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)
    return centers, normal, values


def find_fragments(traces, side_penalty, threshold):
    lane_offsets = np.arange(-12, 13, 2)
    center_index = lane_offsets + 25
    fragments = []
    for centers, normal, trace in traces:
        center = (trace[:, center_index - 1] + trace[:, center_index]
                  + trace[:, center_index + 1]) / 3.
        responses = []
        for radius in (4, 7, 11):
            left = (trace[:, center_index - radius - 1] + trace[:, center_index - radius]) / 2.
            right = (trace[:, center_index + radius] + trace[:, center_index + radius + 1]) / 2.
            responses.append(center - (left + right) / 2. - side_penalty * abs(left - right) / 2.)
        score = cv2.blur(np.maximum.reduce(responses), (1, 5)) - .12 * abs(lane_offsets)
        # Each fragment uses a single lateral offset, preserving the inferred curve shape.
        for offset, column in zip(lane_offsets, score.T, strict=True):
            indices = np.flatnonzero(column >= threshold)
            for run in np.split(indices, np.flatnonzero(np.diff(indices) > 1) + 1):
                if len(run) >= 9:
                    points = (centers[run] + offset * normal[run]).clip(0, (959, 539))
                    fragments.append({'points': points.tolist(), 'offset_px': int(offset),
                                      'paint_score': float(column[run].mean())})
    return sorted(fragments, key=lambda line: line['paint_score'], reverse=True)


def prepare(group, model, tracking):
    dataset_name, archive_name = DATASETS[group]
    dataset = ROOT / 'data/processed' / dataset_name
    archive_path = REPORTS / archive_name / 'report.json'
    archived = json.loads(archive_path.read_bytes())
    raw = model['datasets'][dataset_name]
    tracked = tracking['results'][group]
    if tracked['archive_sha256'] != digest(archive_path):
        raise ValueError(f'Row-tracking source changed: {archive_path}')
    for key in ('manifest', 'annotations'):
        expected = digest(dataset / f'{key}.json')
        if any(item[f'{key}_sha256'] != expected for item in (archived, raw)):
            raise ValueError(f'Image or annotation archive differs: {dataset}')
    rows = [row for row in read_road_group(dataset) if row['lighting'] in ('day', 'night')]
    if {row['frame'] for row in rows} != set(tracked['frames']):
        raise ValueError(f'Row-tracking frame set differs: {dataset}')
    for row in rows:
        lighting, frame = row['lighting'], row['frame']
        predictions = archived['groups'][lighting]['frames'][frame]['predictions']
        tracked_frame = tracked['frames'][frame]
        previous = tracked_frame['rows']['rows_0.60_8_1']
        baseline = union(predictions['clrernet_road_focus'], previous)
        measured = counts(rasterize(line['points'] for line in baseline), row['reference'])
        if measured != tracked_frame['metrics']['focus_plus_rows_0.60_8_1']:
            raise ValueError(f'Row-tracking baseline changed: {frame}')
        curves = raw['frames'][frame]['predictions']['paint_0.40']
        lightness = cv2.cvtColor(row['pixels'], cv2.COLOR_BGR2HLS)[:, :, 1].astype(np.float32)
        traces = [trace for curve in curves if (trace := profiles(curve, lightness)) is not None]
        yield row, baseline, predictions['segmentation_head'], traces


def compare(rows, choices, audit=False):
    totals = defaultdict(lambda: defaultdict(Counter))
    frames = {}
    for row, baseline, segmentation, traces in rows:
        frame = row['frame']
        reference = row['reference']
        variants = {'baseline': baseline}
        for mode, thresholds in choices.items():
            for threshold in thresholds:
                candidates = find_fragments(traces, SIDE_PENALTIES[mode], threshold)
                variants[f'{mode}_{threshold}'] = union(baseline, candidates)
        results = {name: counts(rasterize(line['points'] for line in lines), reference)
                   for name, lines in variants.items()}
        if audit:
            old_pool = baseline + segmentation
            new_pool = old_pool + [line for mode in choices for line in
                                   find_fragments(traces, SIDE_PENALTIES[mode], min(THRESHOLDS))]
            coverage = {}
            for name, pool in (('old_pool', old_pool), ('expanded_pool', new_pool)):
                hits = lane_matches(rasterize(line['points'] for line in pool), reference)
                coverage[name] = (np.flatnonzero(hits.any(axis=0)) + 1).tolist()
                results[name] = {**match_counts(hits), 'fp': 0}
            frames[frame] = {'lighting': row['lighting'], 'counts': results,
                             'candidate_coverage': coverage, 'predictions': variants}
        for name, measured in results.items():
            totals[row['lighting']][name].update(measured)
    return {'metrics': {group: {name: metrics(values) for name, values in variants.items()}
                        for group, variants in totals.items()}, 'frames': frames}


def main():
    cv2.setNumThreads(2)
    model_path = SOURCE / 'report.json'
    track_path = SOURCE / 'row_tracking.json'
    model, tracking = [json.loads(path.read_bytes()) for path in (model_path, track_path)]
    if tracking['model_report_sha256'] != digest(model_path):
        raise ValueError('Row-tracking report refers to a different OpenLane source')
    development = compare(prepare('development', model, tracking),
                          {mode: THRESHOLDS for mode in SIDE_PENALTIES})
    selected = {}
    for mode in SIDE_PENALTIES:
        def rank(threshold):
            scores = [development['metrics'][lighting][f'{mode}_{threshold}']['f1']
                      for lighting in ('day', 'night')]
            return min(scores), sum(scores), threshold

        selected[mode] = max(THRESHOLDS, key=rank)
    locked = {mode: (threshold,) for mode, threshold in selected.items()}
    results = {group: compare(prepare(group, model, tracking), locked, audit=True)
               for group in ('day', 'night', 'crosscamera')}
    report = {'scope': 'Previously evaluated routes. Candidate pools assume label-guided matching.',
              'model_sha256': digest(model_path), 'tracking_sha256': digest(track_path),
              'shoulder_penalties': SIDE_PENALTIES, 'thresholds': THRESHOLDS,
              'selected': selected, 'development': development['metrics'], 'results': results}
    with (SOURCE / 'asymmetric_paint.json').open('x') as stream:
        stream.write(dump(report))
    print(dump({'selected': selected, 'development': development['metrics'],
                'results': {name: result['metrics'] for name, result in results.items()}}), end='')


if __name__ == '__main__':
    main()
