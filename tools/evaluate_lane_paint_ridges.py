"""Evaluate multiscale paint ridges as independent visible-marking candidates."""
import argparse
from collections import Counter, defaultdict
import json
from pathlib import Path
from tempfile import TemporaryDirectory

import cv2
import numpy as np
import torch
from ultralytics import YOLO

from audit_lane_ceiling import expanded_variants
from evaluate_clrernet_vehicle_mask import VEHICLES, mask_vehicles
from evaluate_lane_holdout import MIN_LENGTH, ROOT, SIZE, digest, dump, lane_matches, match_counts, metrics, rasterize
from evaluate_lane_release import REPORTS
from prepare_pointpainting_labels import DEFAULT_SEG_WEIGHTS
from run_clrernet_cpu import WEIGHTS, load_model
from train_visible_lane_segments import read_road_group


ROAD_TOP = 225
ANGLES = tuple(range(0, 180, 15))
WIDTHS = (2, 4, 7, 12)
MAX_CANDIDATES = 180


def sample_line(gray, points, offsets):
    vector = points[-1] - points[0]
    length = np.linalg.norm(vector)
    tangent = vector / length
    normal = np.array((-tangent[1], tangent[0]), dtype=np.float32)
    t = np.linspace(0., 1., max(10, round(float(length) / 2)), dtype=np.float32)
    samples = points[0] + t[:, None] * vector
    x, y = (samples[:, None] + offsets[None, :, None] * normal).transpose(2, 0, 1)
    return cv2.remap(gray, x, y, cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)


def line_evidence(gray, points):
    profile = sample_line(gray, points, np.arange(-17, 18, dtype=np.float32))
    center = profile[:, 16:19].mean(axis=1)
    near = np.maximum(profile[:, 10:14].mean(axis=1), profile[:, 21:25].mean(axis=1))
    wide = np.maximum(profile[:, 2:8].mean(axis=1), profile[:, 27:33].mean(axis=1))
    shoulders = np.maximum(profile[:, :4].mean(axis=1), profile[:, -4:].mean(axis=1))
    return np.column_stack((center - near, center - wide, center - shoulders))


def oriented_response(gray, direction):
    height, width = gray.shape
    normal = np.array((-direction[1], direction[0]))
    response = np.zeros_like(gray)
    for scale in WIDTHS:
        dx, dy = (normal * scale).tolist()
        left = cv2.warpAffine(gray, np.float32([[1, 0, -dx], [0, 1, -dy]]), (width, height),
                             flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)
        right = cv2.warpAffine(gray, np.float32([[1, 0, dx], [0, 1, dy]]), (width, height),
                              flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)
        response = np.maximum(response, gray - np.maximum(left, right) - .35 * scale)
    return response


def branch(gray, response, direction):
    kernel = np.zeros((21, 21), np.uint8)
    ends = np.rint(np.array([10 - 8 * direction, 10 + 8 * direction])).astype(int)
    cv2.line(kernel, tuple(ends[0]), tuple(ends[1]), 1, 1)
    selected = cv2.morphologyEx((response >= 8).astype(np.uint8), cv2.MORPH_OPEN, kernel)
    _, labels, stats, _ = cv2.connectedComponentsWithStats(selected, connectivity=8)
    for index, (x, y, w, h, area) in enumerate(stats[1:], 1):
        if area < 12 or max(w, h) < 13:
            continue
        ys, xs = np.nonzero(labels[y:y+h, x:x+w] == index)
        samples = np.column_stack((xs + x, ys + y)).astype(np.float32)
        weights = response[samples[:, 1].astype(int), samples[:, 0].astype(int)]
        center = np.average(samples, axis=0, weights=weights)
        centered = samples - center
        along = centered @ direction
        across = centered @ np.array((-direction[1], direction[0]))
        span = np.ptp(along)
        if span < 16 or span < 2.2 * np.ptp(across):
            continue
        ends = center + np.quantile(along, (.01, .99))[:, None] * direction
        ends = ends.astype(np.float32)
        if np.linalg.norm(ends[1] - ends[0]) < 16:
            continue
        ridge = line_evidence(gray, ends).max(axis=1)
        strength = float(np.quantile(ridge, .35))
        if strength >= 5:
            yield strength, ends


def normalized_road_luminance(gray):
    """Cancel gradual illumination variations before extracting narrow ridges."""
    log_luminance = np.log(gray + 12.)
    detail = sum(log_luminance - cv2.GaussianBlur(log_luminance, (0, 0), scale)
                 for scale in (5., 16., 40.)) / 3.
    return np.clip(112. + 126. * detail, 0., 255.)


def paint_ridges(image, vehicle_mask, *, illumination_normalized=False):
    gray = cv2.cvtColor(image[ROAD_TOP:], cv2.COLOR_BGR2GRAY).astype(np.float32)
    gray = cv2.GaussianBlur(gray, (0, 0), .75)
    if illumination_normalized:
        gray = normalized_road_luminance(gray)
    occupied = cv2.dilate(vehicle_mask[ROAD_TOP:], np.ones((5, 5), np.uint8)).astype(bool)
    gathered = []
    for degrees in ANGLES:
        theta = np.deg2rad(degrees)
        direction = np.array((np.cos(theta), np.sin(theta)))
        response = oriented_response(gray, direction)
        response[occupied] = 0
        gathered.extend(branch(gray, response, direction))
    accepted = []
    for strength, points in sorted(gathered, key=lambda record: record[0], reverse=True):
        midpoint = points.mean(axis=0)
        similar = (np.linalg.norm(midpoint - previous.mean(axis=0)) < 6
                   and min(np.linalg.norm(points-previous), np.linalg.norm(points-previous[::-1])) < 16
                   for _, previous in accepted)
        if not any(similar):
            accepted.append((strength, points))
        if len(accepted) == MAX_CANDIDATES:
            break
    clipped = [(strength, np.clip(points + (0, ROAD_TOP), 0, np.asarray(SIZE)-1))
               for strength, points in accepted]
    return [{'points': points.tolist(), 'ridge_strength': strength} for strength, points in clipped
            if np.linalg.norm(points[1] - points[0]) >= MIN_LENGTH]


def report_oracle(hits):
    values = match_counts(hits)
    return {'tp': values['tp'], 'fp': 0, 'fn': values['fn']}


def evaluate(rows, model, segmenter, classes, archived):
    frames, totals = {}, defaultdict(lambda: defaultdict(Counter))
    for row in rows:
        image, key = row['pixels'], row['frame']
        lighting = row['lighting']
        vehicle_mask, _ = mask_vehicles(segmenter, image, classes)
        old = expanded_variants(model, segmenter, classes, image, True, vehicle_mask=vehicle_mask)
        for label in ('geometry', 'segmentation_head'):
            old[label] = archived[lighting]['frames'][key]['predictions'][label]
        previous = {}
        for group in old.values():
            for mask in rasterize(line['points'] for line in group):
                previous.setdefault(np.flatnonzero(mask).tobytes(), mask)
        ridges = paint_ridges(image, vehicle_mask)
        generated = rasterize(line['points'] for line in ridges)
        if len(generated) != len(ridges):
            raise ValueError('Ridge list includes a subminimum segment')
        hits = lane_matches([*previous.values(), *generated], row['reference'])
        earlier, candidate_hits = hits[:len(previous)], hits[len(previous):]
        scores = {'previous_pool': report_oracle(earlier), 'ridge_pool': report_oracle(candidate_hits),
                  'combined_pool': report_oracle(hits), 'ridge_unfiltered': match_counts(candidate_hits)}
        for name, values in scores.items():
            totals[lighting][name].update(values)
        frames[key] = {'scores': scores, 'predictions': ridges}
        print(f'{key} candidates={len(ridges)} prior={scores["previous_pool"]["tp"]} '
              f'combined={scores["combined_pool"]["tp"]}', flush=True)
    summary = {lighting: {name: metrics(values) for name, values in modes.items()}
               for lighting, modes in totals.items()}
    return frames, summary


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--data', required=True, type=Path)
    parser.add_argument('--baseline', required=True, type=Path)
    parser.add_argument('--output', required=True, type=Path)
    args = parser.parse_args()
    data, baseline, output = (item.resolve() for item in (args.data, args.baseline, args.output))
    if not data.is_relative_to(ROOT) or not baseline.is_relative_to(REPORTS):
        parser.error('Use local Song data and baseline')
    if output.parent != REPORTS or output.exists():
        parser.error('Use a new road_training output')
    input_hashes = {'manifest_sha256': digest(data/'manifest.json'),
                    'annotations_sha256': digest(data/'annotations.json'),
                    'clrernet_sha256': digest(WEIGHTS), 'vehicle_mask_sha256': digest(DEFAULT_SEG_WEIGHTS)}
    archive = json.loads(baseline.read_bytes())
    if any(archive.get(key) != value for key, value in input_hashes.items()):
        raise ValueError('Baseline fingerprints differ')
    rows = read_road_group(data)
    cv2.setNumThreads(2)
    torch.set_num_threads(4)
    model, _ = load_model()
    segmenter = YOLO(str(DEFAULT_SEG_WEIGHTS))
    classes = [index for index, name in segmenter.names.items() if name in VEHICLES]
    frames, summary = evaluate(rows, model, segmenter, classes, archive['groups'])
    with TemporaryDirectory(dir=REPORTS) as directory:
        stage = Path(directory)/output.name
        stage.mkdir()
        report = {**input_hashes, 'baseline_sha256': digest(baseline), 'frames': frames, 'groups': summary,
                  'scope': 'Oracle uses labels to identify a maximal match and assumes zero false positives.'}
        (stage/'report.json').write_text(dump(report))
        if output.exists():
            raise FileExistsError(output)
        stage.rename(output)
    print(dump(summary), end='')


if __name__ == '__main__':
    main()
