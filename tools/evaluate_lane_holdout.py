#!/usr/bin/env python3
"""Freeze, predict and score the Song visible lane marking holdout pilot."""
import argparse
from collections import Counter
import csv
from hashlib import sha256
import json
from pathlib import Path
from tempfile import TemporaryDirectory

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
OUTPUT = ROOT / 'outputs/road_training/lane_independent_kitti'
SPLITS = ROOT / 'data/processed/kitti_three_class_seed666/ImageSets'
MAPPING = ROOT / 'outputs/sequence_audit/current_split/frame_mapping.csv'
IMAGES = ROOT / 'data/processed/kitti_format/training/image_2'
FRAMES = ('004993', '003677', '003149', '004617', '003489', '004231',
          '003199', '005422', '000310', '000725', '004190', '005839')
SIZE = (960, 540)
TOLERANCE = 8
MIN_OVERLAP = .5
MIN_LENGTH = 16
VARIANTS = ('geometry', 'clrernet', 'fusion')


def digest(path):
    return sha256(path.read_bytes()).hexdigest()


def dump(data):
    return json.dumps(data, ensure_ascii=False, indent=2) + '\n'


def prepare():
    with MAPPING.open(newline='') as source:
        rows = {row['object_id']: row for row in csv.DictReader(source)}
    holdout = set((SPLITS / 'holdout.txt').read_text().split())
    seen = (SPLITS / 'train.txt').read_text().split() + (SPLITS / 'val.txt').read_text().split()
    seen_drives = {rows[key]['drive'] for key in seen}
    with TemporaryDirectory(dir=OUTPUT.parent) as staging:
        package = Path(staging) / OUTPUT.name
        blind = package / 'blind'
        (blind / 'images').mkdir(parents=True)
        entries = []
        for key in FRAMES:
            row = rows[key]
            if key not in holdout or row['drive'] in seen_drives:
                raise ValueError(f'Frame is outside sequence-isolated holdout: {key}')
            path = IMAGES / f'{key}.png'
            original = path.read_bytes()
            image = cv2.imdecode(np.frombuffer(original, np.uint8), cv2.IMREAD_COLOR)
            if image is None:
                raise ValueError(f'Cannot decode {path}')
            relative = f'images/{key}.png'
            resized = cv2.resize(image, SIZE, interpolation=cv2.INTER_AREA)
            if not cv2.imwrite(str(blind / relative), resized):
                raise OSError(f'Cannot write {relative}')
            entries.append({'frame': key, 'drive': row['drive'], 'raw_frame': int(row['raw_frame']),
                            'image': relative, 'source_sha256': sha256(original).hexdigest(),
                            'image_sha256': digest(blind / relative)})
        manifest = {'schema': 'song_lane_holdout_v1', 'image_size': SIZE,
                    'mapping_sha256': digest(MAPPING),
                    'split_sha256': {path.stem: digest(path) for path in sorted(SPLITS.glob('*.txt'))},
                    'frames': entries}
        manifest_path = blind / 'manifest.json'
        manifest_path.write_text(dump(manifest))
        browser_data = {**manifest, 'manifest_sha256': digest(manifest_path)}
        (blind / 'review_data.js').write_text('window.REVIEW_DATA = ' + dump(browser_data).rstrip() + ';\n')
        (blind / 'index.html').write_bytes(Path(__file__).with_name('lane_holdout_review.html').read_bytes())
        if OUTPUT.exists():
            raise FileExistsError(OUTPUT)
        package.rename(OUTPUT)


def read_manifest():
    path = OUTPUT / 'blind/manifest.json'
    manifest = json.loads(path.read_bytes())
    if (manifest['schema'] != 'song_lane_holdout_v1' or tuple(manifest['image_size']) != SIZE
            or tuple(entry['frame'] for entry in manifest['frames']) != FRAMES):
        raise ValueError('Unexpected holdout manifest')
    for entry in manifest['frames']:
        image = path.parent / entry['image']
        if digest(image) != entry['image_sha256']:
            raise ValueError(f'Image fingerprint mismatch: {image}')
    return manifest['frames'], digest(path)


def predict():
    import torch
    from ultralytics import YOLO

    from evaluate_clrernet_paint_trim import supported_fragments
    from evaluate_clrernet_vehicle_mask import (CONFIDENCE, IMAGE_SIZE, VEHICLES,
                                               mask_vehicles, remove_occluded)
    from prepare_pointpainting_labels import DEFAULT_SEG_WEIGHTS
    from run_clrernet_cpu import WEIGHTS, load_model, predict as predict_clrernet
    from src.models.lane_geometry import detect_lane_geometry

    destination = OUTPUT / 'predictions.json'
    if destination.exists():
        raise FileExistsError(destination)
    entries, fingerprint = read_manifest()
    torch.set_num_threads(4)
    cv2.setNumThreads(2)
    model, _ = load_model()
    vehicle_model = YOLO(str(DEFAULT_SEG_WEIGHTS))
    classes = [index for index, name in vehicle_model.names.items() if name in VEHICLES]
    if {vehicle_model.names[index] for index in classes} != VEHICLES:
        raise ValueError('Unexpected vehicle segmentation classes')
    frames = {}
    for entry in entries:
        key = entry['frame']
        image = cv2.imread(str(OUTPUT / 'blind' / entry['image']))
        geometry = detect_lane_geometry(image)['lines']
        lines = [{'points': points} for points in predict_clrernet(model, image)]
        lightness = cv2.cvtColor(image, cv2.COLOR_BGR2HLS)[:, :, 1].astype(np.float32)
        fragments = [part for line in lines for part in supported_fragments(line, lightness, 8, 14)]
        mask, _ = mask_vehicles(vehicle_model, image, classes)
        predictions = {'geometry': geometry, 'clrernet': lines,
                       'fusion': geometry + remove_occluded(fragments, mask)}
        frames[key] = {name: [line['points'] for line in group]
                       for name, group in predictions.items()}
        print(f"{key} " + ' '.join(f'{name}={len(group)}' for name, group in predictions.items()), flush=True)
    report = {'manifest_sha256': fingerprint, 'clrernet_weights_sha256': digest(WEIGHTS),
              'vehicle_weights_sha256': digest(DEFAULT_SEG_WEIGHTS), 'vehicle_classes': sorted(VEHICLES),
              'vehicle_confidence': CONFIDENCE, 'vehicle_input_size': IMAGE_SIZE,
              'paint_contrast': 8, 'maximum_gap_samples': 14, 'vehicle_margin_pixels': 0,
              'frames': frames}
    with destination.open('x') as stream:
        stream.write(dump(report))


def rasterize(lines):
    rasters = []
    for points in lines:
        coords = np.asarray(points, dtype=float)
        if (coords.ndim != 2 or coords.shape[0] < 2 or coords.shape[1] != 2
                or not np.isfinite(coords).all() or (coords < 0).any() or (coords >= SIZE).any()):
            raise ValueError('Expected at least two in-frame x/y points per line')
        length = np.linalg.norm(np.diff(coords, axis=0), axis=1).sum()
        if length < MIN_LENGTH:
            continue
        mask = np.zeros(SIZE[::-1], np.uint8)
        vertices = np.rint(coords).astype(np.int32).clip(0, np.asarray(SIZE) - 1)
        cv2.polylines(mask, [vertices], False, 255, 1)
        rasters.append(mask)
    return rasters


def lane_overlaps(predictions, references):
    """Return the fraction of each prediction covered by each reference."""
    overlaps = np.zeros((len(predictions), len(references)), dtype=float)
    if not predictions or not references:
        return overlaps
    pixels = [cv2.findNonZero(mask)[:, 0] for mask in predictions]
    bounds = np.asarray([cv2.boundingRect(coords) for coords in pixels])
    left, top, widths, heights = bounds.T
    for target, reference in enumerate(references):
        x, y, w, h = cv2.boundingRect(reference)
        x1, y1 = max(0, x - TOLERANCE), max(0, y - TOLERANCE)
        x2 = min(reference.shape[1], x + w + TOLERANCE)
        y2 = min(reference.shape[0], y + h + TOLERANCE)
        # Pixels outside this box cannot be within the declared tolerance.
        plausible = (left < x2) & (left + widths > x1) & (top < y2) & (top + heights > y1)
        if not plausible.any():
            continue
        distance = cv2.distanceTransform(255 - reference[y1:y2, x1:x2], cv2.DIST_L2, 5)
        for index in np.flatnonzero(plausible):
            px, py = pixels[index].T
            inside = (px >= x1) & (px < x2) & (py >= y1) & (py < y2)
            near = distance[py[inside] - y1, px[inside] - x1] <= TOLERANCE
            overlaps[index, target] = np.count_nonzero(near) / len(px)
    return overlaps


def lane_matches(predictions, references):
    forward = lane_overlaps(predictions, references)
    backward = lane_overlaps(references, predictions).T
    return (forward >= MIN_OVERLAP) & (backward >= MIN_OVERLAP)


def match_counts(hits):
    from scipy.optimize import linear_sum_assignment

    rows, columns = linear_sum_assignment(hits.astype(np.uint8), maximize=True)
    tp = int(hits[rows, columns].sum())
    return {'tp': tp, 'fp': hits.shape[0] - tp, 'fn': hits.shape[1] - tp}


def counts(predictions, references):
    return match_counts(lane_matches(predictions, references))


def metrics(values):
    tp, fp, fn = (values[key] for key in ('tp', 'fp', 'fn'))
    return {**values, 'precision': tp / (tp + fp) if tp + fp else None,
            'recall': tp / (tp + fn) if tp + fn else None,
            'f1': 2 * tp / (2 * tp + fp + fn) if 2 * tp + fp + fn else None}


def score(annotations, output=None):
    entries, fingerprint = read_manifest()
    payload = json.loads(annotations.read_bytes())
    identifiers = {row['frame'] for row in entries}
    if (payload['schema'] != 'song_lane_holdout_labels_v1'
            or payload['manifest_sha256'] != fingerprint
            or set(payload['frames']) != identifiers):
        raise ValueError('Annotations must match the complete frozen image set')
    incomplete = [key for key, row in payload['frames'].items() if row['reviewed'] is not True]
    if incomplete:
        raise ValueError(f"Finish blind review for: {', '.join(sorted(incomplete))}")
    path = OUTPUT / 'predictions.json'
    predictions = json.loads(path.read_bytes())
    if predictions['manifest_sha256'] != fingerprint or set(predictions['frames']) != identifiers:
        raise ValueError('Predictions must match the complete frozen image set')
    results = {}
    totals = {name: Counter() for name in VARIANTS}
    per_drive = {drive: {name: Counter() for name in VARIANTS}
                 for drive in sorted({row['drive'] for row in entries})}
    for row in entries:
        key, drive = row['frame'], row['drive']
        references = rasterize(payload['frames'][key]['lines'])
        if len(references) != len(payload['frames'][key]['lines']):
            raise ValueError(f'Annotation is shorter than {MIN_LENGTH} pixels: {key}')
        results[key] = {}
        for name in VARIANTS:
            measured = counts(rasterize(predictions['frames'][key][name]), references)
            totals[name].update(measured)
            per_drive[drive][name].update(measured)
            results[key][name] = measured
    if sum(totals['geometry'][key] for key in ('tp', 'fn')) == 0:
        raise ValueError('Expected visible lane markings in the holdout')
    report = {'manifest_sha256': fingerprint, 'annotations_sha256': digest(annotations),
              'label_provenance': payload.get('label_provenance'),
              'predictions_sha256': digest(path), 'image_size': SIZE, 'tolerance': TOLERANCE,
              'minimum_bidirectional_overlap': MIN_OVERLAP, 'minimum_length': MIN_LENGTH,
              'unit': 'visible painted segment', 'frames': results,
              'drives': {drive: {name: metrics(value) for name, value in summary.items()}
                         for drive, summary in per_drive.items()},
              'totals': {name: metrics(value) for name, value in totals.items()}}
    destination = (output or OUTPUT / 'report.json').resolve()
    if destination.parent != OUTPUT:
        raise ValueError('Write the score report under the frozen holdout directory')
    with destination.open('x') as stream:
        stream.write(dump(report))
    print(dump(report['totals']), end='')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    action = parser.add_subparsers(dest='action', required=True)
    action.add_parser('prepare')
    action.add_parser('predict')
    score_parser = action.add_parser('score')
    score_parser.add_argument('annotations', type=Path)
    score_parser.add_argument('--output', type=Path)
    args = parser.parse_args()
    if args.action == 'prepare':
        prepare()
    elif args.action == 'predict':
        predict()
    else:
        score(args.annotations, args.output)


if __name__ == '__main__':
    main()
