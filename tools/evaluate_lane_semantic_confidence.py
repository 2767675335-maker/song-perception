#!/usr/bin/env python3
"""Compare line-candidate confidence on two existing sparse lane development clips."""
import argparse
from dataclasses import asdict, replace
from hashlib import sha256
import json
from pathlib import Path

import cv2
import numpy as np
import torch

from check_lane_clip import REVIEWED_MARKINGS, ROOT, REPORTS
from evaluate_lane_drafts import known_lane_coverage
from train_lane_pilot import EVAL_BACKGROUND, INPUT_SIZE, model_input, trace
from src.models.lane_geometry import SHORT_FRAGMENT_CONFIG, detect_lane_geometry
from src.models.road_pilot_net import RoadPilotNet


CHECKPOINT = REPORTS / 'lane_training_comparison_v2/revised.pt'
LOWER = replace(SHORT_FRAGMENT_CONFIG, minimum_support_fraction=.035,
                minimum_vertical_span_fraction=.035, minimum_segment_fraction=.014)
THRESHOLDS = (.35, .50, .65)
SIZE = (960, 540)
TOLERANCE = 8


def read_local_image(path, expected_hash):
    path = path.resolve()
    if ROOT not in path.parents or sha256(path.read_bytes()).hexdigest() != expected_hash:
        raise ValueError(f'Unverified local sample: {path}')
    image = cv2.imread(str(path))
    if image is None:
        raise ValueError(f'Cannot read {path}')
    return cv2.resize(image, SIZE, interpolation=cv2.INTER_AREA)


def load_groups():
    first = ROOT / 'data/processed/lane_crossclip_development'
    second = ROOT / 'data/processed/lane_bev_sample_1126'
    first_manifest = json.loads((first / 'manifest.json').read_text())
    second_manifest = json.loads((second / 'manifest.json').read_text())
    reviews = json.loads((second / 'visible_lane_review.json').read_text())
    second_hashes = {row['path']: row['sha256'] for row in second_manifest['files']}
    groups = {'august_crossclip': [], 'november_bev_visible': []}
    for row in first_manifest['frames']:
        frame = row['frame']
        image = read_local_image(first / row['view_image'], row['view_image_sha256'])
        groups['august_crossclip'].append((frame, image, REVIEWED_MARKINGS[frame],
                                         EVAL_BACKGROUND[frame], row['view_image_sha256']))
    for row in second_manifest['frames']:
        frame = str(row['keyframe_index'])
        digest = second_hashes[row['image']]
        image = read_local_image(second / row['image'], digest)
        groups['november_bev_visible'].append((frame, image, reviews[frame]['paint'],
                                               reviews[frame]['negative'], digest))
    return groups


def semantic_confidence(line, probabilities):
    """Average the local maximum lane probability along each visible line candidate."""
    points = np.asarray(line['points'], dtype=float)
    length = max(2, int(np.linalg.norm(points[1] - points[0])) + 1)
    coordinates = np.rint(np.linspace(points[0], points[1], length)).astype(np.int32)
    x, y = coordinates.T
    height, width = probabilities.shape
    inside = (x >= 0) & (x < width) & (y >= 0) & (y < height)
    if not inside.any():
        return 0.0
    y = y[inside]
    x = x[inside]
    nearby = np.clip(x[:, None] + np.arange(-4, 5), 0, width - 1)
    return float(probabilities[y[:, None], nearby].max(axis=1).mean())


def evaluate_lines(lines, paint, interference):
    scores = {'candidates': len(lines)}
    for name, reference in (('paint', paint), ('interference', interference)):
        labels = np.full(SIZE[::-1], 255, np.uint8)
        trace(labels, reference, 1, 1)
        result = known_lane_coverage(lines, labels, TOLERANCE)
        scores[name + '_reference'] = result['known_positive_pixels']
        scores[name + '_covered'] = result['covered_known_positive_pixels']
    return scores


@torch.inference_mode()
def evaluate_group(samples, model):
    records = []
    for frame, image, paint, interference, digest in samples:
        probabilities = model(model_input(image)[None])[0, 0].sigmoid().numpy()
        native = cv2.resize(probabilities, SIZE, interpolation=cv2.INTER_LINEAR)
        baseline = detect_lane_geometry(image)['lines']
        expanded = detect_lane_geometry(image, LOWER)['lines']
        scored = [{**line, 'semantic_confidence': semantic_confidence(line, native)}
                  for line in expanded]
        variants = {'geometry': baseline, 'expanded_geometry': expanded}
        for threshold in THRESHOLDS:
            variants[f'semantic_{threshold:.2f}'] = [
                line for line in scored if line['semantic_confidence'] >= threshold]
        record = {'frame': frame, 'image_sha256': digest,
                  'baseline_lines': baseline, 'expanded_scored_lines': scored,
                  'variants': {name: evaluate_lines(lines, paint, interference)
                               for name, lines in variants.items()}}
        records.append(record)
    totals = {variant: {key: sum(row['variants'][variant][key] for row in records)
                        for key in records[0]['variants'][variant]}
              for variant in records[0]['variants']}
    return {'totals': totals, 'frames': records}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', required=True, type=Path)
    args = parser.parse_args()
    output = args.output.resolve()
    if output.parent != REPORTS or output.exists():
        parser.error('Use a new road_training output directory')
    torch.set_num_threads(2)
    cv2.setNumThreads(2)
    checkpoint = torch.load(CHECKPOINT, map_location='cpu', weights_only=True)
    if checkpoint['schema'] != 'song_lane_pilot_checkpoint_v1' or tuple(checkpoint['input_size']) != INPUT_SIZE:
        raise ValueError('Unexpected semantic checkpoint')
    model = RoadPilotNet().eval()
    model.load_state_dict(checkpoint['state_dict'], strict=True)
    groups = load_groups()
    first = evaluate_group(groups['august_crossclip'], model)
    totals = first['totals']
    eligible = [name for name, metrics in totals.items()
                if metrics['interference_covered'] <= totals['geometry']['interference_covered']]
    selected = max(eligible, key=lambda name: (totals[name]['paint_covered'],
                                               -totals[name]['interference_covered'],
                                               name == 'geometry'))
    second = evaluate_group(groups['november_bev_visible'], model)
    report = {'schema': 'song_lane_semantic_confidence_v1', 'device': 'cpu',
              'checkpoint_sha256': sha256(CHECKPOINT.read_bytes()).hexdigest(),
              'baseline': asdict(SHORT_FRAGMENT_CONFIG), 'expanded': asdict(LOWER),
              'thresholds': THRESHOLDS, 'tolerance_pixels': TOLERANCE,
              'selected_on_august_dev': selected,
              'selection_rule': 'maximum positive coverage without increasing interference coverage; prefer baseline on ties',
              'scope': 'Both clips are existing development samples with sparse references. No full-image precision or independent test.',
              'groups': {'august_crossclip': first, 'november_bev_visible': second}}
    output.mkdir()
    (output / 'report.json').write_text(json.dumps(report, ensure_ascii=False, indent=2) + '\n')
    print(json.dumps({'selected': selected, 'august': totals, 'november': second['totals']},
                     ensure_ascii=False, indent=2))


if __name__ == '__main__':
    main()
