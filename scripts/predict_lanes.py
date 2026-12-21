#!/usr/bin/env python3
"""Run the image-only classical lane baseline on a Song image copy."""
import argparse
from datetime import datetime
import hashlib
import json
from pathlib import Path
import sys
import time

import cv2

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from src.models.lane_adaptive import AdaptiveLaneDetector
from src.models.lane_clrernet import ClrernetLaneDetector
from src.models.lane_geometry import SHORT_FRAGMENT_CONFIG, detect_lane_geometry, draw_lane_geometry
from src.models.lane_mapillary import MapillaryLaneDetector, resolve_default_model_dir


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--input', type=Path, required=True)
    parser.add_argument('--output', type=Path)
    default_method = 'adaptive' if resolve_default_model_dir().is_dir() else 'clrernet'
    parser.add_argument('--method', choices=('adaptive', 'mapillary', 'clrernet', 'geometry'), default=default_method)
    parser.add_argument('--short-fragments', action='store_true',
                        help='Use short-marking detection for --method geometry')
    args = parser.parse_args()
    source = args.input.resolve()
    output = (args.output or ROOT/'outputs/lane_predictions'/datetime.now().strftime('%Y%m%d-%H%M%S-%f')).resolve()
    if ROOT not in source.parents or not source.is_file():
        parser.error('Use an existing Song image copy')
    if ROOT/'outputs' not in output.parents or output.exists():
        parser.error('Use a new output directory inside Song/outputs')
    image = cv2.imread(str(source))
    if image is None:
        parser.error('Cannot decode input image')
    if args.method == 'adaptive':
        detector = AdaptiveLaneDetector()
        started = time.perf_counter()
        result = detector.detect(image)
        elapsed = (time.perf_counter() - started) * 1000
        output.mkdir(parents=True)
        if not cv2.imwrite(str(output / 'prediction.jpg'), draw_lane_geometry(image, result)):
            raise OSError('Cannot save lane overlay')
        report = {
            'schema': 'song_adaptive_lane_v1',
            'input': str(source),
            'input_sha256': hashlib.sha256(source.read_bytes()).hexdigest(),
            'method': result['method'],
            'route': result['route'],
            'lighting': result['lighting'],
            'trained_model': True,
            'ground_truth_used_in_forward': False,
            'native_image_size': list(image.shape[1::-1]),
            'working_size': result['working_size'],
            'processing_ms': elapsed,
            'task': 'visible lane-marking line geometry',
            'result': {'lines': result['lines']},
        }
    elif args.method == 'mapillary':
        detector = MapillaryLaneDetector()
        started = time.perf_counter()
        result = detector.detect(image)
        elapsed = (time.perf_counter() - started) * 1000
        output.mkdir(parents=True)
        if not cv2.imwrite(str(output / 'prediction.jpg'), draw_lane_geometry(image, result)):
            raise OSError('Cannot save lane overlay')
        report = {
            'schema': 'song_mapillary_lane_v1',
            'input': str(source),
            'input_sha256': hashlib.sha256(source.read_bytes()).hexdigest(),
            'method': result['method'],
            'trained_model': True,
            'ground_truth_used_in_forward': False,
            'native_image_size': list(image.shape[1::-1]),
            'working_size': result['working_size'],
            'model_dir': result['model_dir'],
            'processing_ms': elapsed,
            'task': 'visible lane-marking line geometry',
            'result': {'lines': result['lines']},
        }
    elif args.method == 'clrernet':
        detector = ClrernetLaneDetector()
        started = time.perf_counter()
        result = detector.detect(image)
        elapsed = (time.perf_counter() - started) * 1000
        output.mkdir(parents=True)
        if not cv2.imwrite(str(output / 'prediction.jpg'), draw_lane_geometry(image, result)):
            raise OSError('Cannot save lane overlay')
        report = {
            'schema': 'song_clrernet_lane_v1',
            'input': str(source),
            'input_sha256': hashlib.sha256(source.read_bytes()).hexdigest(),
            'method': result['method'],
            'trained_model': True,
            'ground_truth_used_in_forward': False,
            'native_image_size': list(image.shape[1::-1]),
            'working_size': result['working_size'],
            'clrernet_weights_sha256': result['clrernet_weights_sha256'],
            'vehicle_weights_sha256': result['vehicle_weights_sha256'],
            'processing_ms': elapsed,
            'task': 'visible lane-marking line geometry',
            'result': {'lines': result['lines']},
        }
    else:
        started = time.perf_counter()
        result = detect_lane_geometry(image, SHORT_FRAGMENT_CONFIG if args.short_fragments else None)
        elapsed = (time.perf_counter() - started) * 1000
        output.mkdir(parents=True)
        if not cv2.imwrite(str(output / 'prediction.jpg'), draw_lane_geometry(image, result)):
            raise OSError('Cannot save lane overlay')
        if not cv2.imwrite(str(output / 'marking_candidates.png'), result.pop('marking_mask')):
            raise OSError('Cannot save diagnostic mask')
        report = {'schema': 'song_classical_lane_geometry_v1', 'input': str(source),
                  'input_sha256': hashlib.sha256(source.read_bytes()).hexdigest(),
                  'method': 'color and local contrast, Hough segments, perspective grouping',
                  'trained_model': False, 'ground_truth_used_in_forward': False,
                  'native_image_size': list(image.shape[1::-1]), 'processing_ms': elapsed,
                  'task': 'visible lane-marking line geometry', 'result': result,
                  'limitations': ['Fixed front-camera road-view assumptions need adapting for other cameras.',
                                  'Curved lanes, occlusion, shadows, crossings and road markings can cause misses or false lines.',
                                  'Results are a classical baseline; independent accuracy has not been measured.']}
    (output/'prediction.json').write_text(json.dumps(report, ensure_ascii=False, indent=2)+'\n')
    print(f'[lanes:{args.method}] {len(report["result"]["lines"])} line geometries, {elapsed:.1f} ms')
    print(output)


if __name__ == '__main__':
    main()
