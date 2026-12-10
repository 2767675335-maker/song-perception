#!/usr/bin/env python3
"""Measure whether visible paint can constrain CLRerNet lane extensions."""
import argparse
from hashlib import sha256
import json
from pathlib import Path

import cv2
import numpy as np

from evaluate_clrernet_sample import REPORTS, evaluate_lines, load_groups


SOURCE = REPORTS / 'lane_clrernet_dla34_comparison/report.json'
DEVELOPMENT = 'august_crossclip'
CHECK = 'november_bev_visible'
VARIANTS = {
    'trim_8': (8, 14),
    'trim_14': (14, 14),
    'trim_20': (20, 14),
    'split_8': (8, 8),
    'split_14': (14, 8),
    'split_20': (20, 8),
}


def supported_fragments(line, lightness, threshold, maximum_gap):
    xy = np.asarray(line['points'], dtype=float)
    distance = np.r_[0., np.linalg.norm(np.diff(xy, axis=0), axis=1).cumsum()]
    if distance[-1] < 16:
        return []
    offsets = np.arange(0., distance[-1] + .01, 2.)
    points = np.column_stack([np.interp(offsets, distance, axis) for axis in xy.T])
    direction = np.gradient(points, axis=0)
    normal = direction[:, ::-1] * [-1, 1]
    normal /= np.maximum(np.linalg.norm(normal, axis=1, keepdims=True), .01)
    coordinates = points[:, None] + normal[:, None] * np.arange(-12, 13)[None, :, None]
    x, y = coordinates.transpose(2, 0, 1).astype(np.float32)
    profile = cv2.remap(lightness, x, y, cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)
    # Search a few pixels around the estimate, then compare both sides of
    # the same crest. A curb edge often has only one darker side.
    contrasts = []
    for centre in (9, 12, 15):
        ridge = profile[:, centre - 1:centre + 2].max(axis=1)
        left = np.median(profile[:, centre - 8:centre - 4], axis=1)
        right = np.median(profile[:, centre + 5:centre + 9], axis=1)
        contrasts.append(ridge - np.maximum(left, right))
    hits = np.flatnonzero(np.max(contrasts, axis=0) >= threshold)
    runs = np.split(hits, np.flatnonzero(np.diff(hits) > maximum_gap) + 1)
    return [{**line, 'points': points[run[0]:run[-1] + 1].tolist()}
            for run in runs if len(run) >= 5 and run[-1] - run[0] >= 8
            and len(run) / (run[-1] - run[0] + 1) >= .33]


def evaluate_group(samples, original, variants):
    rows = []
    for baseline, (frame, image, paint, negatives, digest) in zip(original, samples, strict=True):
        if (baseline['frame'], baseline['source_sha256']) != (frame, digest):
            raise ValueError(f'Frame or image fingerprint mismatch: {frame}')
        model, geometry = baseline['model_lines'], baseline['geometry_lines']
        lightness = cv2.cvtColor(image, cv2.COLOR_BGR2HLS)[:, :, 1].astype(np.float32)
        predictions = {'geometry': geometry, 'clrernet': model, 'untrimmed_union': geometry + model}
        for name, (threshold, maximum_gap) in variants.items():
            fragments = [fragment for line in model
                         for fragment in supported_fragments(line, lightness, threshold, maximum_gap)]
            predictions[name] = geometry + fragments
        rows.append({'frame': frame, 'source_sha256': digest, 'predictions': predictions,
                     'clrernet_per_lane': [evaluate_lines([line], paint, negatives) for line in model],
                     'metrics': {name: evaluate_lines(lines, paint, negatives)
                                 for name, lines in predictions.items()}})
    totals = {name: {key: sum(row['metrics'][name][key] for row in rows) for key in metrics}
              for name, metrics in rows[0]['metrics'].items()}
    return {'frames': rows, 'totals': totals}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    output = args.output.resolve()
    if output.parent != REPORTS or output.exists():
        parser.error('Use a new output directly under outputs/road_training')
    cv2.setNumThreads(2)
    groups = load_groups()
    payload = SOURCE.read_bytes()
    previous = json.loads(payload)['groups']
    development = evaluate_group(groups[DEVELOPMENT], previous[DEVELOPMENT]['frames'], VARIANTS)
    totals = development['totals']
    selected = max((name for name in ('geometry', *VARIANTS)
                    if totals[name]['interference_covered'] <= totals['geometry']['interference_covered']),
                   key=lambda name: (totals[name]['paint_covered'], name == 'geometry'))
    locked = {} if selected == 'geometry' else {selected: VARIANTS[selected]}
    check = evaluate_group(groups[CHECK], previous[CHECK]['frames'], locked)
    report = {'source_sha256': sha256(payload).hexdigest(), 'selected_on_august': selected,
              'variants': VARIANTS, 'tolerance_pixels': 8,
              'scope': 'Sparse references on two previously used development clips.',
              'groups': {DEVELOPMENT: development, CHECK: check}}
    output.mkdir()
    (output / 'report.json').write_text(json.dumps(report, indent=2) + '\n')
    print(json.dumps({'selected': selected, DEVELOPMENT: totals, CHECK: check['totals']}, indent=2))


if __name__ == '__main__':
    main()
