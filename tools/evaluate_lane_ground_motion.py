"""Test ground-aligned temporal paint recovery on labeled front-camera frames."""
import argparse
from collections import Counter, defaultdict
import json
from pathlib import Path
from tempfile import TemporaryDirectory

import cv2
import numpy as np
import torch
from ultralytics import YOLO

from audit_lane_ceiling import paint_support, snap_to_paint
from evaluate_clrernet_paint_trim import supported_fragments
from evaluate_clrernet_vehicle_mask import VEHICLES, mask_vehicles, remove_occluded
from evaluate_lane_holdout import ROOT, SIZE, digest, dump, lane_matches, lane_overlaps, match_counts, metrics, rasterize
from evaluate_lane_release import REPORTS
from evaluate_lane_temporal_warp import FLOW_OPTIONS, SOURCE
from prepare_pointpainting_labels import DEFAULT_SEG_WEIGHTS
from run_clrernet_cpu import WEIGHTS, load_model, predict
from train_visible_lane_segments import read_road_group


OFFSETS = (-9, -3, 3, 9)
GROUND_TOP, GROUND_BOTTOM = 245, 482
MIN_INLIERS = 14


def source_folder(row):
    if 'collection' in row:
        return SOURCE / row['collection'] / row['clip'] / 'raw/image' / row['camera']
    if row['clip'].startswith('2011_'):
        return None
    collection = '0826_EM4_EMX' if row['lighting'] == 'day' else '0907_EM4_EMX_night'
    return SOURCE / collection / row['clip'] / 'raw/image/Front_camera'


def adjacent_frames(row):
    folder = source_folder(row)
    files = sorted(folder.glob('*.jpeg'))
    index = [path.name for path in files].index(row['source_file'])
    if digest(files[index]) != row['source_sha256']:
        raise ValueError(f'Center source changed: {row["frame"]}')
    for offset in OFFSETS:
        if not 0 <= index + offset < len(files):
            continue
        path = files[index + offset]
        image = cv2.imread(str(path))
        if image is None:
            raise ValueError(f'Cannot decode: {path}')
        milliseconds = (int(path.stem) - int(files[index].stem)) / 1e6
        if not 0 < abs(milliseconds) <= 650:
            continue
        yield offset, cv2.resize(image, SIZE, interpolation=cv2.INTER_AREA), {
            'filename': path.name, 'sha256': digest(path), 'delta_ms': milliseconds}


def project_points(points, transform):
    xy = np.asarray(points, np.float32).reshape(-1, 1, 2)
    return cv2.perspectiveTransform(xy, transform)[:, 0, :]


def ground_homography(current, neighbor, vehicle_mask):
    height, width = current.shape
    area = np.zeros_like(current)
    area[GROUND_TOP:GROUND_BOTTOM, 96:width-96] = 255
    area[cv2.dilate(vehicle_mask, np.ones((13, 13), np.uint8)) > 0] = 0
    pins = cv2.goodFeaturesToTrack(current, 400, .008, 8, mask=area, blockSize=7)
    if pins is None or len(pins) < MIN_INLIERS:
        return None, {'status': 'few_ground_keypoints', 'keypoints': 0 if pins is None else len(pins)}
    found, first, _ = cv2.calcOpticalFlowPyrLK(current, neighbor, pins, None, **FLOW_OPTIONS)
    if found is None:
        return None, {'status': 'flow_unavailable'}
    returned, second, _ = cv2.calcOpticalFlowPyrLK(neighbor, current, found, None, **FLOW_OPTIONS)
    if returned is None:
        return None, {'status': 'backward_flow_unavailable'}
    valid = (first[:, 0].astype(bool) & second[:, 0].astype(bool)
             & (np.linalg.norm(pins[:, 0] - returned[:, 0], axis=1) < 1.6)
             & (np.linalg.norm(pins[:, 0] - found[:, 0], axis=1) < 135))
    source = found[valid, 0]
    target = pins[valid, 0]
    tracked = len(source)
    if tracked < MIN_INLIERS:
        return None, {'status': 'few_bidirectional_tracks', 'tracked': tracked}
    matrix, inlier_mask = cv2.findHomography(source, target, cv2.RANSAC, 2.4, maxIters=1200, confidence=.995)
    if matrix is None:
        return None, {'status': 'homography_unavailable', 'tracked': tracked}
    inliers = inlier_mask[:, 0].astype(bool)
    accepted = target[inliers]
    fraction = len(accepted) / tracked
    if len(accepted) < MIN_INLIERS or fraction < .45:
        return None, {'status': 'few_homography_inliers', 'inliers': len(accepted), 'tracked': tracked}
    spread_x, spread_y = np.ptp(accepted, axis=0)
    corners = np.float32([[width*.16, height*.49], [width*.84, height*.49],
                          [width*.94, height*.89], [width*.06, height*.89]])
    warped = project_points(corners, matrix)
    area_ratio = cv2.contourArea(warped) / cv2.contourArea(corners)
    if (spread_x < 140 or spread_y < 48 or not cv2.isContourConvex(warped)
            or not .65 <= area_ratio <= 1.55 or np.max(np.linalg.norm(corners-warped, axis=1)) > 95):
        return None, {'status': 'unstable_or_narrow_ground_support', 'inliers': len(accepted), 'tracked': tracked}
    residual = np.linalg.norm(project_points(source[inliers], matrix) - accepted, axis=1)
    return matrix, {'status': 'ok', 'inliers': len(accepted), 'tracked': tracked,
                    'median_error_px': float(np.median(residual)), 'area_ratio': float(area_ratio),
                    'ground_span_px': [float(spread_x), float(spread_y)]}


def lightness(image):
    return cv2.cvtColor(image, cv2.COLOR_BGR2HLS)[:, :, 1].astype(np.float32)


def enhanced(image):
    lab = cv2.cvtColor(image, cv2.COLOR_BGR2LAB)
    lab[:, :, 0] = cv2.createCLAHE(clipLimit=1.8, tileGridSize=(8, 8)).apply(lab[:, :, 0])
    return cv2.cvtColor(lab, cv2.COLOR_LAB2BGR)


def raw_lines(model, image):
    return [{'points': line} for line in predict(model, image)]


def trim(lines, evidence, vehicle_mask, contrast, support, gap):
    pieces = [snap_to_paint(part, evidence) for line in lines
              for part in supported_fragments(line, evidence, contrast, gap)]
    return [line for line in remove_occluded(pieces, vehicle_mask)
            if paint_support(line, evidence) >= support]


def raster_lines(lines):
    pairs = [(line, rasterize([line['points']])) for line in lines]
    return [(line, masks[0]) for line, masks in pairs if masks]


def transformed_lines(lines, matrix):
    projected = []
    limit = np.asarray(SIZE) - 1
    for line in lines:
        points = project_points(line['points'], matrix)
        good = np.flatnonzero(((points >= 0) & (points <= limit)).all(axis=1))
        projected.extend({'points': points[group].tolist()}
                         for group in np.split(good, np.flatnonzero(np.diff(good) > 1)+1) if len(group) >= 2)
    return projected


def union(base, additions):
    kept = raster_lines(base)
    for item, mask in raster_lines(additions):
        occupied = [other for _, other in kept]
        if not (lane_overlaps([mask], occupied) >= .55).any():
            kept.append((item, mask))
    return [item for item, _ in kept]


def aligned_recovery(before, after):
    before, after = raster_lines(before), raster_lines(after)
    agreements = lane_matches([mask for _, mask in before], [mask for _, mask in after])
    return [line for (line, _), supported in zip(before, agreements.any(axis=1), strict=True) if supported]


def run_frame(row, model, segmenter, classes):
    image = row['pixels']
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    evidence = lightness(image)
    vehicle_mask, _ = mask_vehicles(segmenter, image, classes)
    base = trim(raw_lines(model, image), evidence, vehicle_mask, 8, .75, 4)
    bright_image = enhanced(image)
    single = trim(raw_lines(model, bright_image), lightness(bright_image), vehicle_mask, 7, .55, 4)
    past, future, alignments, overlay_stack = [], [], [], [image]
    for offset, neighbor, fingerprints in adjacent_frames(row):
        nearby = cv2.cvtColor(neighbor, cv2.COLOR_BGR2GRAY)
        transform, fit = ground_homography(gray, nearby, vehicle_mask)
        alignments.append({'offset': offset, **fingerprints, **fit})
        if transform is None:
            continue
        warped = cv2.warpPerspective(neighbor, transform, SIZE, borderMode=cv2.BORDER_REPLICATE)
        overlay_stack.append(warped)
        aligned = transformed_lines(raw_lines(model, neighbor), transform)
        (past if offset < 0 else future).extend(trim(aligned, evidence, vehicle_mask, 6, .52, 4))
    modes = {'baseline': base, 'single_clahe': single, 'clahe_additions': union(base, single),
             'aligned_additions': union(base, aligned_recovery(past, future))}
    composite = []
    if len(overlay_stack) >= 3:
        median = np.median(overlay_stack, axis=0).astype(np.uint8)
        # Keep current vehicles and the upper image so the backbone sees the same context.
        median[:GROUND_TOP] = image[:GROUND_TOP]
        median[GROUND_BOTTOM:] = image[GROUND_BOTTOM:]
        median[vehicle_mask > 0] = image[vehicle_mask > 0]
        median = enhanced(median)
        composite = trim(raw_lines(model, median), lightness(median), vehicle_mask, 7, .55, 4)
    modes['median_additions'] = union(base, composite)
    modes['aligned_and_median'] = union(modes['aligned_additions'], composite)
    table = {name: match_counts(lane_matches(rasterize(line['points'] for line in lines), row['reference']))
             for name, lines in modes.items()}
    pooled = rasterize(line['points'] for line in base + single + past + future + composite)
    ceiling = match_counts(lane_matches(pooled, row['reference']))
    table['oracle_candidate_upper_bound'] = {**ceiling, 'fp': 0}
    return {'counts': table, 'alignments': alignments,
            'predictions': {name: [line['points'] for line in lines] for name, lines in modes.items()}}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--data', nargs='+', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    output = args.output.resolve()
    paths = [path.resolve() for path in args.data]
    if output.parent != REPORTS or output.exists() or any(not path.is_relative_to(ROOT) for path in paths):
        parser.error('Use Song data and a new output under road_training')
    cv2.setNumThreads(2)
    torch.set_num_threads(4)
    model, _ = load_model()
    segmenter = YOLO(str(DEFAULT_SEG_WEIGHTS))
    classes = [index for index, name in segmenter.names.items() if name in VEHICLES]
    if {segmenter.names[index] for index in classes} != VEHICLES:
        raise ValueError('Unexpected segmentation classes')
    reports = {}
    for path in paths:
        totals, frames = defaultdict(lambda: defaultdict(Counter)), {}
        for row in read_road_group(path):
            if source_folder(row) is None:
                continue
            result = run_frame(row, model, segmenter, classes)
            lighting, frame = row['lighting'], row['frame']
            frames[frame] = {'lighting': lighting, **result}
            for name, values in result['counts'].items():
                totals[lighting][name].update(values)
            print(f'{path.name}/{frame}: aligned={sum(item["status"] == "ok" for item in result["alignments"])}', flush=True)
        summary = {lighting: {name: metrics(values) for name, values in modes.items()}
                   for lighting, modes in totals.items()}
        reports[path.name] = {'manifest_sha256': digest(path/'manifest.json'),
                              'annotations_sha256': digest(path/'annotations.json'),
                              'frames': frames, 'groups': summary}
    report = {'offsets': OFFSETS, 'checkpoint_sha256': digest(WEIGHTS), 'vehicle_sha256': digest(DEFAULT_SEG_WEIGHTS),
              'scope': 'All variants fixed before scoring. Nearby images used as inference input. '
                       'Oracle discards false positives using the reference.', 'datasets': reports}
    with TemporaryDirectory(dir=REPORTS) as folder:
        stage = Path(folder)/output.name
        stage.mkdir()
        (stage/'report.json').write_text(dump(report))
        if output.exists():
            raise FileExistsError(output)
        stage.rename(output)
    print(dump({name: result['groups'] for name, result in reports.items()}), end='')


if __name__ == '__main__':
    main()
