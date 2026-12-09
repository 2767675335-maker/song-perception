#!/usr/bin/env python3
"""Evaluate independent segmentation candidates against the frozen geometry baseline."""
import argparse
from dataclasses import asdict
from hashlib import sha256
import json
from pathlib import Path

import cv2
import torch

from evaluate_lane_semantic_confidence import (
    CHECKPOINT, INPUT_SIZE, REPORTS, SIZE, TOLERANCE, evaluate_lines, load_groups, model_input,
)
from src.models.lane_geometry import detect_lane_geometry
from src.models.lane_row_anchors import RowAnchorConfig, add_novel_lanes, row_anchor_candidates
from src.models.road_pilot_net import RoadPilotNet


CONFIGS = {
    'semantic_045': RowAnchorConfig(probability=.45, paint_contrast=0),
    'semantic_055': RowAnchorConfig(probability=.55, paint_contrast=0),
    'paint_045': RowAnchorConfig(probability=.45),
    'paint_055': RowAnchorConfig(probability=.55),
    'paint_065': RowAnchorConfig(probability=.65),
    'ridge_045': RowAnchorConfig(probability=.45, minimum_ridge_fraction=.5, vanishing_tolerance=.20),
    'ridge_055': RowAnchorConfig(probability=.55, minimum_ridge_fraction=.5, vanishing_tolerance=.20),
    'ridge_065': RowAnchorConfig(probability=.65, minimum_ridge_fraction=.5, vanishing_tolerance=.20),
}


@torch.inference_mode()
def evaluate(samples, model, configs):
    frames = []
    for frame, image, paint, interference, digest in samples:
        baseline = detect_lane_geometry(image)
        probabilities = model(model_input(image)[None])[0, 0].sigmoid().numpy()
        probabilities = cv2.resize(probabilities, SIZE, interpolation=cv2.INTER_LINEAR)
        geometry = baseline['lines']
        variants = {'geometry': geometry}
        for name, config in configs.items():
            candidates = row_anchor_candidates(image, probabilities, baseline['camera_roi'], config)
            variants[name] = add_novel_lanes(geometry, candidates, image.shape[:2], TOLERANCE)
        frames.append({'frame': frame, 'image_sha256': digest, 'lines': variants,
                       'scores': {name: evaluate_lines(lines, paint, interference)
                                  for name, lines in variants.items()}})
    totals = {name: {key: sum(row['scores'][name][key] for row in frames)
                     for key in scores}
              for name, scores in frames[0]['scores'].items()}
    return {'frames': frames, 'totals': totals}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    output = args.output.resolve()
    if output.parent != REPORTS or output.exists():
        parser.error('Use a new road_training output directory')
    torch.set_num_threads(2)
    cv2.setNumThreads(2)
    saved = torch.load(CHECKPOINT, map_location='cpu', weights_only=True)
    if saved['schema'] != 'song_lane_pilot_checkpoint_v1' or tuple(saved['input_size']) != INPUT_SIZE:
        raise ValueError('Incompatible segmentation checkpoint')
    model = RoadPilotNet().eval()
    model.load_state_dict(saved['state_dict'])
    groups = load_groups()
    august = evaluate(groups['august_crossclip'], model, CONFIGS)
    totals = august['totals']
    eligible = [name for name, row in totals.items()
                if row['interference_covered'] <= totals['geometry']['interference_covered']]
    selected = max(eligible, key=lambda name: (totals[name]['paint_covered'],
                                               -totals[name]['candidates'], name == 'geometry'))
    shortlisted = {} if selected == 'geometry' else {selected: CONFIGS[selected]}
    november = evaluate(groups['november_bev_visible'], model, shortlisted)
    report = {'device': 'cpu', 'checkpoint_sha256': sha256(CHECKPOINT.read_bytes()).hexdigest(),
              'tolerance_pixels': TOLERANCE, 'configs': {name: asdict(config) for name, config in CONFIGS.items()},
              'selected_on_august': selected, 'august_development': august, 'november_check': november,
              'scope': 'Sparse visible-paint and interference references on two previously used development clips.'}
    output.mkdir()
    (output / 'report.json').write_text(json.dumps(report, ensure_ascii=False, indent=2) + '\n')
    print(json.dumps({'selected': selected, 'august': totals, 'november': november['totals']}, indent=2))


if __name__ == '__main__':
    main()
