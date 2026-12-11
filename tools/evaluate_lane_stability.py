"""Score frame accuracy, missed tracks and compensated lane jitter in Song clips."""
import argparse
from collections import Counter, defaultdict
from itertools import groupby, pairwise
import json
from pathlib import Path

import cv2
import numpy as np
from scipy.optimize import linear_sum_assignment
from ultralytics import YOLO

from evaluate_clrernet_vehicle_mask import VEHICLES, mask_vehicles
from evaluate_lane_ground_motion import (
    ground_homography, lightness, project_points, raster_lines, transformed_lines, trim, union,
)
from evaluate_lane_holdout import MIN_OVERLAP, ROOT, digest, dump, lane_overlaps, metrics
from prepare_pointpainting_labels import DEFAULT_SEG_WEIGHTS
from train_visible_lane_segments import read_road_group


MAX_RECOVERY_GAP_NS = 150_000_000
RECOVERY_SOURCE = 'clrernet_road_focus'
RECOVERY_METHOD = 'clrernet_road_focus_previous_frame'
RECOVERY_CONTROLS = ('previous_frame_loose_paint', 'previous_frame_warp_only')
RECOVERY_PAINT = {RECOVERY_METHOD: (8, .75, 4), RECOVERY_CONTROLS[0]: (6, .52, 4)}
FULL_CONFIRMATION = 'current_full_confirmed_by_previous'


def add_previous_frame_recovery(sequence, alignments, masks, methods):
    """Supplement the current frame with freshly confirmed paint from its predecessor."""
    for name in methods:
        sequence[0]['predictions'][name] = sequence[0]['predictions'][RECOVERY_SOURCE]
    for i, (matrix, _) in enumerate(alignments, 1):
        previous, current = sequence[i-1:i+1]
        current_lines = current['predictions'][RECOVERY_SOURCE]
        elapsed = current['timestamp_ns'] - previous['timestamp_ns']
        if matrix is None or elapsed > MAX_RECOVERY_GAP_NS:
            current['predictions'].update(dict.fromkeys(methods, current_lines))
            continue
        warped = transformed_lines(previous['predictions'][RECOVERY_SOURCE], matrix)
        evidence = lightness(current['pixels'])
        for name in methods:
            if name == FULL_CONFIRMATION:
                previous_masks = [mask for _, mask in raster_lines(warped)]
                direct = raster_lines(current['predictions']['clrernet'])
                # Require current-frame geometry, using the warped prediction only for confirmation.
                coverage = lane_overlaps([mask for _, mask in direct], previous_masks)
                supported = [line for (line, _), hit in zip(direct, (coverage >= .5).any(axis=1), strict=True)
                             if hit]
            elif name in RECOVERY_PAINT:
                supported = trim(warped, evidence, masks[i], *RECOVERY_PAINT[name])
            else:
                supported = warped
            current['predictions'][name] = union(current_lines, supported)


def match_tracks(lines, reference, track_ids):
    candidates = raster_lines(lines)
    masks = [mask for _, mask in candidates]
    coverage = np.minimum(lane_overlaps(masks, reference), lane_overlaps(reference, masks).T)
    valid = coverage >= MIN_OVERLAP
    # Each eligible match outweighs the sum of tie-breaking overlap scores.
    weight = valid * (coverage + min(valid.shape) + 1)
    indices, targets = linear_sum_assignment(weight, maximize=True)
    matched = {track_ids[j]: candidates[i][0]['points'] for i, j in zip(indices, targets, strict=True)
               if valid[i, j]}
    return matched, {'tp': len(matched), 'fp': len(candidates) - len(matched),
                     'fn': len(reference) - len(matched)}


def displacement(previous, current):
    """Median lateral displacement over shared image rows for two polylines."""
    def sorted_xy(points):
        points = np.asarray(points)
        ys, indices = np.unique(points[:, 1], return_inverse=True)
        xs = np.bincount(indices, weights=points[:, 0]) / np.bincount(indices)
        return ys, xs

    y0, x0 = sorted_xy(previous)
    y1, x1 = sorted_xy(current)
    rows = np.arange(np.ceil(max(y0[0], y1[0])), np.floor(min(y0[-1], y1[-1])) + 1)
    if len(rows) < 10:
        return None
    return float(np.median(np.abs(np.interp(rows, y0, x0) - np.interp(rows, y1, x1))))


def track_availability(sequence, assigned):
    visible = {key for frame in sequence for key in frame['tracks']}
    longest = flickers = switches = opportunities = 0
    for key in visible:
        # A missing reference breaks the run. It is never counted as a miss.
        states = [key in matched if key in frame['tracks'] else None
                  for frame, matched in zip(sequence, assigned, strict=True)]
        for available, group in groupby(states, key=lambda value: value is not None):
            if not available:
                continue
            run = list(group)
            opportunities += len(run) - 1
            switches += sum(left != right for left, right in pairwise(run))
            spans = [(value, len(list(values))) for value, values in groupby(run)]
            longest = max([longest] + [length for value, length in spans if not value])
            flickers += sum(not value for value, _ in spans[1:-1])
    return {'visible_tracks': len(visible), 'adjacent_visible_pairs': opportunities,
            'state_switches': switches, 'internal_miss_runs': flickers, 'longest_miss_run': longest}


def score_sequence(sequence, methods, vehicle_model, vehicle_classes):
    frames = {}
    masks = [mask_vehicles(vehicle_model, frame['pixels'], vehicle_classes)[0] for frame in sequence]
    alignments = []
    for (previous, current), (old_mask, new_mask) in zip(pairwise(sequence), pairwise(masks), strict=True):
        gray = [cv2.cvtColor(frame['pixels'], cv2.COLOR_BGR2GRAY) for frame in (previous, current)]
        transform, details = ground_homography(gray[1], gray[0], old_mask | new_mask)
        alignments.append((transform, {'previous': previous['frame'], 'current': current['frame'],
                                      **details}))
    if RECOVERY_METHOD in methods:
        add_previous_frame_recovery(sequence, alignments, masks,
                                    [name for name in methods
                                     if name in (RECOVERY_METHOD, *RECOVERY_CONTROLS, FULL_CONFIRMATION)])
    result = {}
    for method in methods:
        assigned, totals = [], Counter()
        for row in sequence:
            matched, measured = match_tracks(row['predictions'][method], row['reference'], list(row['tracks']))
            totals.update(measured)
            assigned.append(matched)
            frames.setdefault(row['frame'], {})[method] = {'matched_tracks': sorted(matched), **measured}
        jitter = []
        for i, (transform, details) in enumerate(alignments):
            if transform is None:
                continue
            previous, current = assigned[i:i+2]
            for key in sorted(previous.keys() & current.keys()):
                shift = displacement(project_points(previous[key], transform), current[key])
                reference_shift = displacement(project_points(sequence[i]['tracks'][key], transform),
                                               sequence[i+1]['tracks'][key])
                if shift is not None and reference_shift is not None:
                    jitter.append({'current': details['current'], 'track': key,
                                   'prediction_px': shift, 'reference_px': reference_shift})
        values = [entry['prediction_px'] for entry in jitter]
        result[method] = {**metrics(totals), **track_availability(sequence, assigned),
                          'jitter_pairs': len(values),
                          'jitter_median_px': float(np.median(values)) if values else None,
                          'jitter_p90_px': float(np.percentile(values, 90)) if values else None,
                          'jitter': jitter}
    # Compare the same track-frame pairs to avoid favoring methods that miss
    # the tracks which are hardest to localize.
    by_pair = {method: {(entry['current'], entry['track']): entry for entry in row['jitter']}
               for method, row in result.items()}
    common = sorted(set.intersection(*(set(pairs) for pairs in by_pair.values())))
    paired_jitter = {'pairs': len(common), 'median_px': {
        method: float(np.median([pairs[key]['prediction_px'] for key in common])) if common else None
        for method, pairs in by_pair.items()}}
    return {'methods': result, 'paired_jitter': paired_jitter,
            'alignments': [details for _, details in alignments], 'frames': frames}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--data', type=Path, required=True)
    parser.add_argument('--predictions', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--previous-frame-recovery', action='store_true',
                        help='Include fixed motion-aligned, paint-checked recovery from one earlier frame.')
    parser.add_argument('--recovery-controls', action='store_true',
                        help='Also score loose paint and warp-only controls for the recovery experiment.')
    args = parser.parse_args()
    paths = (args.data, args.predictions, args.output)
    if not all(path.resolve().is_relative_to(ROOT) for path in paths) or args.output.exists():
        parser.error('Use Song project inputs and a new output file.')
    cv2.setNumThreads(2)
    archive = json.loads(args.predictions.read_bytes())
    for name in ('manifest', 'annotations'):
        if archive[f'{name}_sha256'] != digest(args.data/f'{name}.json'):
            raise ValueError('The annotation and prediction inputs differ.')
    labels = json.loads((args.data/'annotations.json').read_bytes())['frames']
    groups = defaultdict(list)
    methods = ('clrernet', 'clrernet_road_focus', 'segmentation_head')
    if args.previous_frame_recovery or args.recovery_controls:
        methods += (RECOVERY_METHOD,)
    if args.recovery_controls:
        methods += (*RECOVERY_CONTROLS, FULL_CONFIRMATION)
    for row in read_road_group(args.data):
        frame = row['frame']
        ids = labels[frame]['track_ids']
        if len(ids) != len(row['reference']) or len(set(ids)) != len(ids):
            raise ValueError(f'Invalid track annotations in {frame}.')
        row['tracks'] = dict(zip(ids, row['lines'], strict=True))
        row['predictions'] = archive['groups'][row['lighting']]['frames'][frame]['predictions']
        groups[row['sequence']].append(row)
    vehicle = YOLO(str(DEFAULT_SEG_WEIGHTS))
    classes = [index for index, name in vehicle.names.items() if name in VEHICLES]
    results = {}
    for key, sequence in groups.items():
        sequence.sort(key=lambda row: row['timestamp_ns'])
        times = np.asarray([row['timestamp_ns'] for row in sequence], dtype=np.int64)
        if len({row['clip'] for row in sequence}) != 1 or np.any(np.diff(times) <= 0):
            raise ValueError(f'Invalid capture order in {key}.')
        results[key] = score_sequence(sequence, methods, vehicle, classes)
        results[key]['frame_interval_ms'] = (np.diff(times)/1e6).tolist()
    payload = {'scope': 'Diagnostic visible segment stability on annotated short windows.',
               'vehicle_weights_sha256': digest(DEFAULT_SEG_WEIGHTS),
               'predictions_sha256': digest(args.predictions), 'results': results}
    if RECOVERY_METHOD in methods:
        payload['previous_frame_recovery'] = {'source': RECOVERY_SOURCE, 'maximum_interval_ms': 150,
                                              'paint_rules': {name: RECOVERY_PAINT[name]
                                                              for name in methods if name in RECOVERY_PAINT},
                                              'warp_only_control': args.recovery_controls,
                                              'current_full_confirmation_overlap': .5 if args.recovery_controls else None}
    with args.output.open('x') as stream:
        stream.write(dump(payload))
    for key, group in results.items():
        print(key, [{name: row[name] for name in ('f1','state_switches','internal_miss_runs',
               'jitter_pairs','jitter_median_px','jitter_p90_px')} for row in group['methods'].values()])


if __name__ == '__main__':
    main()
