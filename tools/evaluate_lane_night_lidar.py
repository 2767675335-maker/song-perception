"""Compare image-only paint detection with synchronized night LiDAR intensity."""
import argparse
from bisect import bisect_left
from collections import Counter
import ctypes
import fcntl
import json
from pathlib import Path
import struct

import cv2
import numpy as np
from scipy.spatial import cKDTree
import torch
from ultralytics import YOLO

from evaluate_clrernet_vehicle_mask import VEHICLES, mask_vehicles
from evaluate_lane_ground_motion import lightness, raw_lines, trim, union
from evaluate_lane_holdout import ROOT, SIZE, counts, digest, dump, metrics, rasterize
from evaluate_lane_lidar_support import evidence
from evaluate_lane_paint_ridges import paint_ridges
from evaluate_lane_release import REPORTS
from evaluate_lane_temporal_warp import SOURCE
from prepare_pointpainting_labels import DEFAULT_SEG_WEIGHTS
from run_clrernet_cpu import WEIGHTS, load_model
from train_visible_lane_segments import read_road_group


COLLECTION = SOURCE/'0907_EM4_EMX_night'
METHODS = ('camera', 'intensity_veto', 'intensity_rescue', 'intensity_ridge_rescue')


def front_camera(document):
    return next(item for item in document['visibility_meta']['cameras'] if item['channel'] == 'CAM_FRONT')


def synchronized_input(row):
    root = COLLECTION/row['clip']
    labels = sorted((root/'result/bev/labeler_output/frame_labels').glob('frame_*.json'))
    timestamp = int(Path(row['source_file']).stem)

    def camera_time(path):
        return front_camera(json.loads(path.read_bytes()))['camera_timestamp_ns']

    index = bisect_left(labels, timestamp, key=camera_time)
    if index == len(labels):
        return None
    path = labels[index]
    document = json.loads(path.read_bytes())
    camera = front_camera(document)
    offset = document['timestamp_ns'] - timestamp
    if camera['camera_timestamp_ns'] != timestamp or abs(offset) > 3_000_000:
        return None
    image = (root/camera['data_path']).resolve()
    cloud = (root/document['source_lidar_path']).resolve()
    if (not image.is_relative_to(root) or not cloud.is_relative_to(root)
            or digest(image) != row['source_sha256'] or document['coord_frame'] != 'ego'):
        raise ValueError(f'Metadata does not match project sample {row["frame"]}')
    return camera, cloud, {'source_lidar_sha256': digest(cloud), 'sync_record_sha256': digest(path),
                           'lidar_minus_camera_ms': offset/1e6}


def pcl_decompress():
    library = ctypes.CDLL('libpcl_io.so.1.10')
    decompress = library._ZN3pcl13lzfDecompressEPKvjPvj
    decompress.argtypes = (ctypes.c_char_p, ctypes.c_uint, ctypes.c_void_p, ctypes.c_uint)
    decompress.restype = ctypes.c_uint
    return decompress


def read_cloud(path, decompress):
    with path.open('rb') as stream:
        header = {}
        for _ in range(15):
            line = stream.readline().decode('ascii').split()
            if not line or line[0] == '#':
                continue
            header[line[0]] = line[1:]
            if line[0] == 'DATA':
                break
        if (header.get('DATA') != ['binary_compressed'] or header['FIELDS'] != ['x', 'y', 'z', 'intensity', 'ring', 'timestamp']
                or header['SIZE'] != ['4', '4', '4', '4', '2', '8'] or header['COUNT'] != ['1']*6
                or header['TYPE'] != ['F', 'F', 'F', 'F', 'U', 'F']):
            raise ValueError(f'Unexpected PCD layout: {path}')
        point_count = int(header['POINTS'][0])
        compressed, uncompressed = struct.unpack('<II', stream.read(8))
        payload = stream.read()
    if len(payload) != compressed or uncompressed != point_count*26:
        raise ValueError(f'Truncated or inconsistent point cloud: {path}')
    buffer = ctypes.create_string_buffer(uncompressed)
    if decompress(payload, compressed, buffer, uncompressed) != uncompressed:
        raise ValueError(f'Invalid compressed point cloud: {path}')
    return np.frombuffer(buffer, dtype='<f4', count=4*point_count).reshape(4, point_count).T


def ground_contrast(points):
    x, y, z, intensity = points.T
    road = points[(x > 3.) & (x < 40.) & (np.abs(y) < 11.) & (z > -1.4) & (z < .85)
                  & (intensity > 0) & (intensity <= 255)]
    cells = np.floor(road[:, :2] / [2., 1.]).astype(int)
    order = np.lexsort((cells[:, 1], cells[:, 0]))
    boundary = np.flatnonzero(np.any(np.diff(cells[order], axis=0), axis=1)) + 1
    ground = []
    for indices in np.split(order, boundary):
        if len(indices) >= 8:
            block = road[indices]
            base = np.quantile(block[:, 2], .18)
            ground.append(block[np.abs(block[:, 2]-base) <= .075])
    if not ground:
        return np.empty((0, 3)), np.empty(0)
    selected = np.concatenate(ground)
    distances, indices = cKDTree(selected[:, :2]).query(selected[:, :2], k=56, distance_upper_bound=.44)
    neighbors = np.isfinite(distances) & (distances >= .12)
    keep = np.count_nonzero(neighbors, axis=1) >= 8
    samples = selected[indices[keep].clip(max=len(selected)-1), 3]
    median = np.nanmedian(np.where(neighbors[keep], samples, np.nan), axis=1)
    return selected[keep, :3], (selected[keep, 3]-median)/255.


def project(points, camera):
    rotation = np.asarray(camera['sensor2ref_ego_rotation'])
    translation = np.asarray(camera['sensor2ref_ego_translation'])
    local = (points-translation) @ rotation
    homogeneous = local @ np.asarray(camera['camera_intrinsic']).T
    depth = homogeneous[:, 2]
    pixels = homogeneous[:, :2] / np.where(depth > 0, depth, 1.)[:, None]
    pixels *= np.asarray(SIZE) / np.asarray(camera['camera_image_size'])
    valid = (depth > 0) & ((pixels >= 0) & (pixels <= np.asarray(SIZE)-1)).all(axis=1)
    return pixels[valid], valid


def variants(model, segmenter, classes, image, pixels, contrast):
    occupied, _ = mask_vehicles(segmenter, image, classes)
    luminance = lightness(image)
    raw = raw_lines(model, image)
    camera = trim(raw, luminance, occupied, 8, .75, 4)
    available = trim(raw, luminance, occupied, 8, .55, 4)

    def confirmed(line):
        signal = evidence(line, pixels, contrast)
        return signal['bright'] >= 4 and signal['bright_span'] >= .27

    def not_contradicted(line):
        signal = evidence(line, pixels, contrast)
        return signal['near'] < 24 or signal['bright'] > 0

    kept = [line for line in camera if not_contradicted(line)]
    rescued = union(kept, [line for line in available if confirmed(line)])
    ridges = [line for line in paint_ridges(image, occupied) if confirmed(line)]
    return dict(zip(METHODS, (camera, kept, rescued, union(rescued, ridges)), strict=True))


def write_json(path, value):
    staging = path.with_suffix('.partial')
    staging.write_text(dump(value))
    staging.replace(path)


def run(rows, decompress, model, segmenter, classes, checkpoint):
    saved = json.loads(checkpoint.read_bytes()) if checkpoint.exists() else {}
    frames, excluded = {}, []
    totals = {name: Counter(tp=0, fp=0, fn=0) for name in METHODS}
    for row in rows:
        name = row['frame']
        if name not in saved:
            saved[name] = evaluate_frame(row, decompress, model, segmenter, classes)
            write_json(checkpoint, saved)
        if saved[name] is None:
            excluded.append(name)
        else:
            frames[name] = saved[name]
            for method, result in frames[name]['methods'].items():
                totals[method].update(result['counts'])
    if not frames:
        raise ValueError('No camera images with exact timestamp matches')
    return {'excluded_for_sync': excluded, 'frames': frames, 'metrics': {key: metrics(value) for key, value in totals.items()}}


def evaluate_frame(row, decompress, model, segmenter, classes):
    synchronized = synchronized_input(row)
    if synchronized is None:
        return None
    camera, path, record = synchronized
    ground, contrast = ground_contrast(read_cloud(path, decompress))
    pixels, visible = project(ground, camera)
    predictions = variants(model, segmenter, classes, row['pixels'], pixels, contrast[visible])
    table = {method: {'counts': counts(rasterize(line['points'] for line in lines), row['reference']),
                      'segments': [line['points'] for line in lines]} for method, lines in predictions.items()}
    print(row['frame'], len(pixels), {key: value['counts'] for key, value in table.items()}, flush=True)
    return {'clip': row['clip'], **record, 'visible_ground_points': len(pixels),
            'strong_returns': int(np.count_nonzero(contrast[visible] >= .06)), 'methods': table}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--dev', type=Path, required=True)
    parser.add_argument('--test', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    dev, test, output = (path.resolve() for path in (args.dev, args.test, args.output))
    if not all(path.is_relative_to(ROOT) for path in (dev, test)) or output.parent != REPORTS:
        parser.error('Use Song data and a road_training output')
    development, diagnostic = ([row for row in read_road_group(group) if row['lighting'] == 'night'] for group in (dev, test))
    for field in ('clip', 'source_sha256'):
        if {row[field] for row in development} & {row[field] for row in diagnostic}:
            raise ValueError(f'Development and diagnostic samples share {field}')
    cv2.setNumThreads(2)
    torch.set_num_threads(4)
    decompress = pcl_decompress()
    model, _ = load_model()
    segmenter = YOLO(str(DEFAULT_SEG_WEIGHTS))
    classes = [index for index, label in segmenter.names.items() if label in VEHICLES]
    spec = {'inputs': {role: {file: digest(path/file) for file in ('manifest.json', 'annotations.json')}
                      for role, path in (('development', dev), ('diagnostic', test))},
            'weights_sha256': digest(WEIGHTS), 'vehicle_weights_sha256': digest(DEFAULT_SEG_WEIGHTS),
            'implementation_sha256': digest(Path(__file__))}
    output.mkdir(exist_ok=True)
    with (output/'.lock').open('a') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        marker = output/'run_spec.json'
        if marker.exists() and json.loads(marker.read_bytes()) != spec:
            raise ValueError('Saved frames were generated from different inputs or code')
        if (output/'report.json').exists():
            raise FileExistsError('Evaluation already completed')
        if not marker.exists():
            write_json(marker, spec)
        calibration = run(development, decompress, model, segmenter, classes, output/'development_frames.json')
        selected = max(METHODS, key=lambda key: (calibration['metrics'][key]['f1'] or 0., -calibration['metrics'][key]['fp']))
        diagnostic_results = run(diagnostic, decompress, model, segmenter, classes, output/'diagnostic_frames.json')
        report = {'selected_on_development': selected, 'development': calibration, 'diagnostic': diagnostic_results,
                  **spec, 'scope': 'Single-sweep night pilot. Uses pose-aligned ego PCD, exact camera association '
                                   'and absolute LiDAR timestamp offset at most 3 ms. Camera-only comparison uses '
                                   'the same eligible frames.'}
        write_json(output/'report.json', report)
        for checkpoint in (output/'development_frames.json', output/'diagnostic_frames.json'):
            checkpoint.unlink()
    print(dump({'selected': selected, 'dev': calibration['metrics'], 'diagnostic': diagnostic_results['metrics']}), end='')


if __name__ == '__main__':
    main()
