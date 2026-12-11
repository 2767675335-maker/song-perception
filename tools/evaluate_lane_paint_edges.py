"""Measure visible paint candidates formed by pairing opposite edges."""
import argparse
from collections import Counter, defaultdict
import json
from pathlib import Path

import cv2
import numpy as np

from evaluate_lane_holdout import ROOT, counts, digest, dump, lane_overlaps, metrics, rasterize
from evaluate_lane_release import REPORTS
from train_visible_lane_segments import read_road_group


def paint_edges(image):
    top = 265
    lab = cv2.cvtColor(image, cv2.COLOR_BGR2LAB)
    luminance = lab[:, :, 0].astype(np.float32)
    chroma = lab[:, :, 2].astype(np.float32)
    # Yellow paint can be locally darker than asphalt in luminance alone.
    view = np.clip(luminance + .65*np.maximum(0., chroma-128.), 0, 255)
    edges = cv2.createLineSegmentDetector(cv2.LSD_REFINE_STD).detect(view[top:].astype(np.uint8))[0]
    if edges is None:
        return []
    points = edges.reshape(-1, 2, 2) + np.array((0, top))
    difference = points[:, 1] - points[:, 0]
    lengths = np.linalg.norm(difference, axis=1)
    order = np.argsort(-lengths[lengths >= 16], kind='stable')[:400]
    points = points[lengths >= 16][order]
    lengths = lengths[lengths >= 16][order]
    difference = points[:, 1]-points[:, 0]
    tangents = difference/lengths[:, None]
    normals = tangents[:, ::-1]*[-1., 1.]
    directions = tangents @ tangents.T
    midpoints = points.mean(axis=1)
    offsets = midpoints[None, :, :] - midpoints[:, None, :]
    separation = np.abs(np.einsum('ijk,ik->ij', offsets, normals))
    pairs = np.triu((directions < -.97) & (separation >= 2.) & (separation <= 19.), 1)
    candidates = []
    for left, right in zip(*np.nonzero(pairs), strict=True):
        origin = midpoints[left]
        tangent, normal = tangents[left], normals[left]
        projected = (points[right]-origin) @ tangent
        start = max(-lengths[left]/2, projected.min())
        end = min(lengths[left]/2, projected.max())
        length = end-start
        width = separation[left, right]
        if length < max(16., width*3.) or length < .52*min(lengths[left], lengths[right]):
            continue
        values = np.linspace(start, end, num=max(8, round(length/3.)))
        centerline = origin + values[:, None]*tangent + .5*np.dot(offsets[left, right], normal)*normal
        margin = width*.5 + 2.
        profiles = centerline[:, None] + np.asarray([-margin, 0., margin])[None, :, None]*normal
        x, y = profiles.astype(np.float32).transpose(2, 0, 1)
        low, center, high = cv2.remap(view, x, y, cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE).T
        contrast = center - np.maximum(low, high)
        score = float(np.quantile(contrast, .25))
        if score >= 3.:
            candidates.append((score, centerline[[0, -1]].tolist()))
    return sorted(candidates, key=lambda item: item[0], reverse=True)


def add_edges(baseline, candidates, threshold):
    chosen = list(baseline)
    masks = rasterize(baseline)
    for confidence, points in candidates:
        if confidence < threshold:
            break
        line = rasterize([points])
        if line and not (lane_overlaps(line, masks) >= .55).any():
            chosen.append(points)
            masks.extend(line)
    return chosen


def prepare(data, baseline_path):
    archived = json.loads(baseline_path.read_bytes())
    if any(archived.get(f'{key}_sha256') != digest(data/f'{key}.json') for key in ('manifest', 'annotations')):
        raise ValueError('Baseline refers to different images or labels')
    rows = read_road_group(data)
    for row in rows:
        item = archived['groups'][row['lighting']]['frames'][row['frame']]
        row['baseline'] = [line['points'] for line in item['predictions']['clrernet']]
        row['edges'] = paint_edges(row['pixels'])
    return rows


def evaluate(rows, threshold):
    totals = defaultdict(lambda: defaultdict(Counter))
    frames = {}
    for row in rows:
        baseline = row['baseline']
        predictions = {'baseline': baseline, 'paired_edges': add_edges([], row['edges'], threshold),
                       'baseline_plus_edges': add_edges(baseline, row['edges'], threshold)}
        truth = row['reference']
        result = {name: counts(rasterize(lines), truth) for name, lines in predictions.items()}
        pool = counts(rasterize(baseline+[x[1] for x in row['edges']]), truth)
        result['edge_pool_ceiling'] = {**pool, 'fp': 0}
        for name, values in result.items():
            totals[row['lighting']][name].update(values)
        frames[row['frame']] = {'counts': result, 'predictions': predictions, 'edge_candidates': len(row['edges'])}
    return {name: {key: metrics(value) for key, value in group.items()} for name, group in totals.items()}, frames


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    output = args.output.resolve()
    if output.parent != REPORTS or output.exists():
        parser.error('Use a new output under Song/outputs/road_training')
    cv2.setNumThreads(2)
    root = ROOT/'data/processed'
    dev_data = root/'lane_style_blind_1210'
    test_data = root/'lane_crosscamera_blind_1210'
    dev_archive = REPORTS/'lane_adapted_new_clips_1210/report.json'
    test_archive = REPORTS/'lane_adapted_crosscamera_1210/report.json'
    dev = prepare(dev_data, dev_archive)
    trials = []
    for threshold in (5., 9., 14., 20., 28., 40.):
        summary, _ = evaluate(dev, threshold)
        rates = [item['baseline_plus_edges']['f1'] for item in summary.values()]
        trials.append({'threshold': threshold, 'summary': summary, 'criterion': [min(rates), sum(rates)]})
    choice = max(trials, key=lambda trial: (*trial['criterion'], trial['threshold']))
    test = prepare(test_data, test_archive)
    if {row['clip'] for row in dev} & {row['clip'] for row in test}:
        raise ValueError('Development and diagnostic data share a clip')
    summary, frames = evaluate(test, choice['threshold'])
    output.mkdir()
    (output/'report.json').write_text(dump({'scope': 'Diagnostic clips previously evaluated by other models.',
        'development_baseline_sha256': digest(dev_archive), 'diagnostic_baseline_sha256': digest(test_archive),
        'selected': choice, 'trials': trials, 'metrics': summary, 'frames': frames}))
    print(dump(summary), end='')


if __name__ == '__main__':
    main()
