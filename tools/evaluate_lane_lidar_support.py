"""Test ground-return intensity as evidence for camera lane fragments."""
from collections import Counter, defaultdict
import json
from pathlib import Path

import cv2
import numpy as np
from scipy.spatial import cKDTree
import torch
from ultralytics import YOLO

from audit_lane_ceiling import paint_support, snap_to_paint
from evaluate_clrernet_paint_trim import supported_fragments
from evaluate_clrernet_vehicle_mask import VEHICLES, mask_vehicles, remove_occluded
from evaluate_lane_holdout import IMAGES, OUTPUT as DEV, SIZE, counts, digest, dump, metrics, rasterize, read_manifest
from evaluate_lane_release import REPORTS
from prepare_pointpainting_labels import DEFAULT_SEG_WEIGHTS
from review_lane_bev_overlay import draw, panel
from run_clrernet_cpu import WEIGHTS, load_model, predict
from src.utils.kitti_input import calibration


DAY = REPORTS / 'lane_release_day_roads'
TEST_ROOT = Path('/home/sti/下载/kitti/training')
OUTPUT = REPORTS / 'lane_lidar_intensity_pilot'
RULES = {'baseline': None, 'veto': 'veto', 'positive': 'positive', 'veto_rescue': 'veto_rescue'}


def ground_returns(points):
    x, y, z, _ = points.T
    nearby = points[(x >= 3) & (x < 45) & (np.abs(y) < 11) & (z > -2.8) & (z < -1.05)]
    cells = np.floor(nearby[:, :2] / [2., 1.]).astype(int)
    order = np.lexsort((cells[:, 1], cells[:, 0]))
    boundaries = np.flatnonzero(np.any(np.diff(cells[order], axis=0), axis=1)) + 1
    ground = []
    for group in np.split(nearby[order], boundaries):
        if len(group) < 8:
            continue
        base = np.quantile(group[:, 2], .25)
        ground.extend(group[np.abs(group[:, 2] - base) <= .14])
    return np.asarray(ground, dtype=np.float32).reshape(-1, 4)


def project_intensity(points_path, calib_path, native_size):
    points = ground_returns(np.fromfile(points_path, dtype='<f4').reshape(-1, 4))
    if not len(points):
        return np.empty((0, 2)), np.empty(0)
    tree = cKDTree(points[:, :2])
    if len(points) < 6:
        return np.empty((0, 2)), np.empty(0)
    distances, neighbors = tree.query(points[:, :2], k=min(24, len(points)), distance_upper_bound=.65)
    samples = np.where(np.isfinite(distances), points[:, 3][neighbors.clip(max=len(points) - 1)], np.nan)
    contrast = points[:, 3] - np.nanmedian(samples, axis=1)
    eligible = (np.isfinite(distances).sum(axis=1) >= 6) & np.isfinite(contrast)
    projected, depth = calibration(calib_path).lidar_to_img(points[eligible, :3])
    pixels = projected * (np.array(SIZE) / native_size)
    visible = (depth > 0) & np.isfinite(pixels).all(axis=1) & ((pixels >= 0) & (pixels < SIZE)).all(axis=1)
    return pixels[visible], contrast[eligible][visible]


def evidence(line, pixels, contrast):
    rasters = rasterize([line['points']])
    if not rasters:
        return {'near': 0, 'bright': 0, 'bright_span': 0.}
    distance = cv2.distanceTransform(255 - rasters[0], cv2.DIST_L2, 5)
    x, y = np.rint(pixels).astype(int).clip(0, np.array(SIZE)-1).T
    near = distance[y, x] <= 5
    bright = near & (contrast >= .06)
    vertical_span = np.ptp(np.asarray(line['points'])[:, 1])
    span = np.ptp(pixels[bright, 1]) / max(vertical_span, 1) if np.count_nonzero(bright) >= 2 else 0.
    return {'near': int(near.sum()), 'bright': int(bright.sum()), 'bright_span': float(span)}


def frame_variants(model, segmenter, classes, image, pixels, contrast):
    lightness = cv2.cvtColor(image, cv2.COLOR_BGR2HLS)[:, :, 1].astype(np.float32)
    raw = [{'points': points} for points in predict(model, image)]
    mask, _ = mask_vehicles(segmenter, image, classes)
    lines = remove_occluded([snap_to_paint(fragment, lightness) for line in raw
                             for fragment in supported_fragments(line, lightness, 8, 4)], mask)
    variants = {rule: [] for rule in RULES}
    rows = []
    for line in lines:
        support = paint_support(line, lightness)
        lidar = evidence(line, pixels, contrast)
        confirmed = lidar['bright'] >= 2 and lidar['bright_span'] >= .20
        contradicted = lidar['near'] >= 8 and lidar['bright'] == 0
        accepted = support >= .75
        decisions = {'baseline': accepted, 'veto': accepted and not contradicted,
                     'positive': accepted and confirmed,
                     'veto_rescue': (accepted and not contradicted) or (support >= .60 and confirmed)}
        for rule, keep in decisions.items():
            if keep:
                variants[rule].append(line)
        rows.append({'paint_support': support, **lidar, 'accepted': decisions, **line})
    return variants, rows


def evaluate(folder, entries, annotation_path, sources, model, segmenter, classes):
    annotations = json.loads(annotation_path.read_bytes())
    manifest = folder / 'manifest.json'
    if (annotations['manifest_sha256'] != digest(manifest)
            or set(annotations['frames']) != {entry['frame'] for entry in entries}):
        raise ValueError('Annotations and manifest differ')
    frames, totals, cards = {}, defaultdict(Counter), {}
    for entry in entries:
        frame = entry['frame']
        path = folder / entry['image']
        label = annotations['frames'][frame]
        if label['reviewed'] is not True or digest(path) != entry['image_sha256']:
            raise ValueError(f'Unverified local image or label: {frame}')
        image = cv2.imread(str(path))
        native, points_path, calib_path = sources(entry)
        if digest(native) != entry['source_sha256']:
            raise ValueError(f'Native image hash mismatch: {frame}')
        width, height = cv2.imread(str(native)).shape[1::-1]
        pixels, contrast = project_intensity(points_path, calib_path, (width, height))
        variants, candidates = frame_variants(model, segmenter, classes, image, pixels, contrast)
        references = rasterize(label['lines'])
        scores = {name: counts(rasterize(line['points'] for line in lines), references)
                  for name, lines in variants.items()}
        for name, values in scores.items():
            totals[name].update(values)
        frames[frame] = {'metrics': scores, 'projected_ground_returns': len(pixels),
                         'bright_returns': int(np.count_nonzero(contrast >= .06)),
                         'pointcloud_sha256': digest(points_path), 'calibration_sha256': digest(calib_path),
                         'candidates': candidates}
        cards[frame] = (image, pixels[contrast >= .06], variants)
    return {'metrics': {name: metrics(values) for name, values in totals.items()}, 'frames': frames,
            'annotations_sha256': digest(annotation_path), 'manifest_sha256': digest(manifest)}, cards


def development_sources(entry):
    frame = entry['frame']
    return IMAGES / f'{frame}.png', IMAGES.parent / 'velodyne' / f'{frame}.bin', IMAGES.parent / 'calib' / f'{frame}.txt'


def day_sources(entry):
    frame = entry['frame']
    return (DAY / entry['native_image'], TEST_ROOT / 'data_object_velodyne/testing/velodyne' / f'{frame}.bin',
            TEST_ROOT / 'data_object_calib/testing/calib' / f'{frame}.txt')


def main():
    if OUTPUT.exists():
        raise FileExistsError(OUTPUT)
    torch.set_num_threads(4)
    cv2.setNumThreads(2)
    model, _ = load_model()
    segmenter = YOLO(str(DEFAULT_SEG_WEIGHTS))
    classes = [index for index, name in segmenter.names.items() if name in VEHICLES]
    entries, _ = read_manifest()
    dev, _ = evaluate(model=model, segmenter=segmenter, classes=classes, folder=DEV / 'blind',
                      entries=entries, annotation_path=DEV / 'annotations_assistant_audit_v2.json',
                      sources=development_sources)
    selected = max(RULES, key=lambda rule: dev['metrics'][rule]['f1'] or 0)
    day_entries = json.loads((DAY / 'manifest.json').read_bytes())['frames']
    day, previews = evaluate(model=model, segmenter=segmenter, classes=classes, folder=DAY,
                             entries=day_entries, annotation_path=DAY / 'annotations.json', sources=day_sources)
    prior = json.loads((REPORTS / 'lane_ceiling_review_full/report.json').read_bytes())
    for group, original in ((dev, prior['development']), (day, prior['road_samples']['day'])):
        for frame, row in group['frames'].items():
            if row['metrics']['baseline'] != original['frames'][frame]['original_short_gap_snap_support_75']:
                raise ValueError(f'Camera baseline differs from the frozen result: {frame}')
    cards = []
    for frame, (image, bright, variants) in previews.items():
        ground = image.copy()
        for x, y in np.rint(bright).astype(int):
            cv2.circle(ground, (x, y), 1, (240, 215, 50), -1)
        cards.append(np.hstack([
            panel(ground, f'{frame} | Strong ground returns'),
            panel(draw(image, variants['baseline'], (60, 245, 245)), 'Camera baseline'),
            panel(draw(image, variants['positive'], (60, 245, 245)), 'LiDAR-confirmed candidates'),
        ]))
    OUTPUT.mkdir()
    if not cv2.imwrite(str(OUTPUT / 'comparison.jpg'), np.vstack(cards)):
        raise OSError('Could not write comparison')
    report = {'selected_on_development': selected, 'development': dev, 'day': day,
              'weights_sha256': digest(WEIGHTS), 'vehicle_weights_sha256': digest(DEFAULT_SEG_WEIGHTS),
              'scope': 'Reused day sample. No new night point clouds. Provisional ground and intensity thresholds.'}
    (OUTPUT / 'report.json').write_text(dump(report))
    print(dump({'selected': selected, 'development': dev['metrics'], 'day': day['metrics']}))


if __name__ == '__main__':
    main()
