"""Review CLRerNet flip supplementation over consecutive KITTI frames."""
import argparse
from collections import defaultdict
import csv
from itertools import groupby
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from time import perf_counter

import cv2
import numpy as np
import torch
from ultralytics import YOLO

from evaluate_clrernet_flip import flip_variants
from evaluate_clrernet_paint_trim import supported_fragments
from evaluate_clrernet_vehicle_mask import VEHICLES, mask_vehicles, remove_occluded
from evaluate_lane_holdout import (
    IMAGES, MAPPING, SIZE, SPLITS, counts, digest, rasterize, read_manifest,
)
from evaluate_lane_semantics_on_clrernet import ANNOTATIONS
from prepare_pointpainting_labels import DEFAULT_SEG_WEIGHTS
from review_lane_bev_overlay import draw, panel
from run_clrernet_cpu import WEIGHTS, load_model, predict


REPORTS = Path(__file__).resolve().parents[1] / 'outputs/road_training'
PLAYBACK_FPS = 10
NEIGHBOR_DISTANCE = 12
NEIGHBOR_OVERLAP = .5
MODES = ('original', 'supplement', 'temporal')


def select_clips():
    holdout = set((SPLITS / 'holdout.txt').read_text().split())
    drives = defaultdict(list)
    with MAPPING.open(newline='') as stream:
        for row in csv.DictReader(stream):
            if row['object_id'] in holdout:
                drives[row['drive']].append((int(row['raw_frame']), row['object_id']))
    clips = []
    for drive, frames in drives.items():
        for _, group in groupby(enumerate(sorted(frames)), key=lambda entry: entry[1][0] - entry[0]):
            run = [frame for _, frame in group]
            clips.append((drive, run))
    return sorted(clips, key=lambda clip: (-len(clip[1]), clip[0], clip[1][0]))[:2]


def distance_to_lines(lines):
    masks = rasterize(line['points'] for line in lines)
    if not masks:
        return np.full(SIZE[::-1], np.inf, np.float32)
    return cv2.distanceTransform(255 - np.maximum.reduce(masks), cv2.DIST_L2, 5)


def match_temporal(rows):
    distances = [distance_to_lines(row['supplement']) for row in rows]
    for index, row in enumerate(rows):
        original = row['original']
        supplement = row['supplement']
        if supplement[:len(original)] != original:
            raise ValueError('Supplement must preserve the original predictions')
        neighbors = distances[max(0, index - 1):index] + distances[index + 1:index + 2]
        selected = original.copy()
        for line in supplement[len(original):]:
            masks = rasterize([line['points']])
            if masks and any(np.mean(distance[masks[0] > 0] <= NEIGHBOR_DISTANCE) >= NEIGHBOR_OVERLAP
                             for distance in neighbors):
                selected.append(line)
        row['temporal'] = selected


def review_clip(output, drive, frames, model, segmenter, classes, labels):
    images, rows, baseline_times, supplement_times = [], [], [], []
    for raw_frame, frame in frames:
        path = IMAGES / f'{frame}.png'
        payload = path.read_bytes()
        image = cv2.imdecode(np.frombuffer(payload, np.uint8), cv2.IMREAD_COLOR)
        if image is None:
            raise ValueError(f'Cannot decode {frame}')
        image = cv2.resize(image, SIZE, interpolation=cv2.INTER_AREA)
        started = perf_counter()
        original = [{'points': line} for line in predict(model, image)]
        mask, _ = mask_vehicles(segmenter, image, classes)
        lightness = cv2.cvtColor(image, cv2.COLOR_BGR2HLS)[:, :, 1].astype(np.float32)
        fragments = [fragment for line in original
                     for fragment in supported_fragments(line, lightness, 8, 14)]
        baseline = remove_occluded(fragments, mask)
        baseline_times.append(perf_counter() - started)
        started = perf_counter()
        candidates, curve_counts = flip_variants(model, image, original, mask)
        supplement_times.append(perf_counter() - started)
        if candidates['original'] != baseline:
            raise ValueError(f'Cached and standalone baselines disagree at {frame}')
        images.append(image)
        rows.append({'frame': frame, 'raw_frame': raw_frame, 'sha256': digest(path),
                     'curve_counts': curve_counts, 'original': baseline, 'supplement': candidates['supplement']})
        if len(rows) % 20 == 0 or len(rows) == len(frames):
            print(f'{drive} | {len(rows)}/{len(frames)} | '
                  f'{len(rows) / sum(baseline_times + supplement_times):.2f} FPS',
                  flush=True)
    started = perf_counter()
    match_temporal(rows)
    temporal_time = perf_counter() - started
    clip_name = f"{drive}_{frames[0][0]}-{frames[-1][0]}"
    video_path = output / f'{clip_name}.webm'
    size = (480 * len(MODES), 300)
    writer = cv2.VideoWriter(str(video_path), cv2.VideoWriter_fourcc(*'VP80'), PLAYBACK_FPS, size)
    try:
        if not writer.isOpened():
            raise OSError(f'Cannot encode VP8 video: {video_path}')
        for image, row in zip(images, rows, strict=True):
            writer.write(np.hstack([
                panel(draw(image, row[name], (60, 245, 245)),
                      f'{name.title()} | raw frame {row["raw_frame"]} | {len(row[name])} segments')
                for name in MODES]))
            if row['frame'] in labels:
                reference = rasterize(labels[row['frame']]['lines'])
                row['reviewed_frame_metrics'] = {
                    name: counts(rasterize(line['points'] for line in row[name]), reference) for name in MODES}
    finally:
        writer.release()
    video = cv2.VideoCapture(str(video_path))
    try:
        decoded = 0
        while (decoded_frame := video.read())[0]:
            if decoded_frame[1].shape[1::-1] != size:
                raise ValueError(f'Unexpected output video dimensions: {video_path}')
            decoded += 1
    finally:
        video.release()
    if decoded != len(frames):
        raise ValueError(f'Expected {len(frames)} decoded frames, got {decoded}')
    baseline_s = sum(baseline_times)
    flip_s = sum(supplement_times)
    return {'drive': drive, 'video': video_path.name, 'frames': len(frames),
            'segments': {name: sum(len(row[name]) for row in rows) for name in MODES},
            'runtime_seconds': {'original': baseline_s, 'flip_variant_extra': flip_s, 'temporal_extra': temporal_time},
            'frame_results': rows}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path, required=True)
    output = parser.parse_args().output.resolve()
    if output.exists() or output.parent != REPORTS:
        parser.error('Use a new output directory directly under outputs/road_training')
    torch.set_num_threads(4)
    cv2.setNumThreads(2)
    clips = select_clips()
    entries, fingerprint = read_manifest()
    annotation = json.loads(ANNOTATIONS.read_bytes())
    if annotation['manifest_sha256'] != fingerprint:
        raise ValueError('Annotation manifest mismatch')
    labels = {entry['frame']: annotation['frames'][entry['frame']] for entry in entries
              if annotation['frames'][entry['frame']]['reviewed'] is True}
    model, _ = load_model()
    segmenter = YOLO(str(DEFAULT_SEG_WEIGHTS))
    classes = [index for index, name in segmenter.names.items() if name in VEHICLES]
    if {segmenter.names[index] for index in classes} != VEHICLES:
        raise ValueError('Unexpected vehicle mask classes')
    with TemporaryDirectory(dir=REPORTS) as stage:
        root = Path(stage) / output.name
        root.mkdir()
        results = [review_clip(root, drive, frames, model, segmenter, classes, labels)
                   for drive, frames in clips]
        count = sum(clip['frames'] for clip in results)
        original_s, flip_s, temporal_s = [
            sum(clip['runtime_seconds'][key] for clip in results)
            for key in ('original', 'flip_variant_extra', 'temporal_extra')]
        report = {'device': 'cpu', 'threads': 4, 'playback_fps': PLAYBACK_FPS,
                  'temporal_distance_px': NEIGHBOR_DISTANCE, 'temporal_overlap': NEIGHBOR_OVERLAP,
                  'frames': count, 'segments': {name: sum(clip['segments'][name] for clip in results)
                                               for name in MODES},
                  'processing_fps': {'original': count / original_s, 'supplement': count / (original_s + flip_s),
                                     'temporal': count / (original_s + flip_s + temporal_s)},
                  'scope': 'Offline replay of the two longest consecutive runs in the Song KITTI holdout. '
                           'FPS includes inference and postprocessing, excluding decode, render, and encode. '
                           'No full-video lane ground truth.',
                  'inputs_sha256': {path.name: digest(path) for path in (
                      WEIGHTS, DEFAULT_SEG_WEIGHTS, ANNOTATIONS, MAPPING, SPLITS / 'holdout.txt')},
                  'clips': results}
        (root / 'report.json').write_text(json.dumps(report, indent=2) + '\n')
        if output.exists():
            raise FileExistsError(output)
        root.rename(output)
    print(json.dumps({key: report[key] for key in ('frames', 'segments', 'processing_fps')}, indent=2))


if __name__ == '__main__':
    main()
