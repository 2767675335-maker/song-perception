#!/usr/bin/env python3
"""Evaluate vehicle instance masks on CLRerNet lane additions."""
import argparse
from hashlib import sha256
import json
from pathlib import Path

import cv2
import numpy as np
import torch
import ultralytics

from evaluate_clrernet_paint_trim import CHECK, DEVELOPMENT, SOURCE, supported_fragments
from evaluate_clrernet_sample import REPORTS, TOLERANCE, evaluate_lines, load_groups
from prepare_pointpainting_labels import DEFAULT_SEG_WEIGHTS


CONFIDENCE = .15
IMAGE_SIZE = 1024
MARGINS = (0, 4, 8, 12)
VEHICLES = {'car', 'truck', 'bus', 'motorcycle'}


def mask_vehicles(model, image, classes):
    result = model.predict(image, classes=classes, conf=CONFIDENCE, imgsz=IMAGE_SIZE, iou=.70,
                           device='cpu', retina_masks=True, verbose=False)[0]
    mask = np.zeros(image.shape[:2], np.uint8)
    detections = []
    if result.masks is not None:
        instances = result.masks.data.cpu().numpy()
        if instances.shape[1:] != mask.shape:
            raise ValueError('Vehicle masks must match lane image coordinates')
        for instance, category, confidence in zip(instances, result.boxes.cls.tolist(),
                                                  result.boxes.conf.tolist(), strict=True):
            mask |= instance > .5
            detections.append({'class': model.names[int(category)], 'confidence': confidence})
    return mask, detections


def remove_occluded(fragments, mask):
    visible = []
    for fragment in fragments:
        points = np.asarray(fragment['points'])
        # Trim outputs are sampled every two pixels along the curve.
        xs, ys = np.rint(points).astype(np.int32).T
        indices = np.flatnonzero(mask[ys, xs] == 0)
        for run in np.split(indices, np.flatnonzero(np.diff(indices) > 1) + 1):
            if len(run) >= 9:
                visible.append({**fragment, 'points': points[run].tolist()})
    return visible


def evaluate(samples, reference, model, classes, margins, output):
    frames = []
    for source, (frame, image, paint, interference, digest) in zip(reference, samples, strict=True):
        if (source['frame'], source['source_sha256']) != (frame, digest):
            raise ValueError(f'Frame or image fingerprint mismatch: {frame}')
        mask, detections = mask_vehicles(model, image, classes)
        if not cv2.imwrite(str(output / f'{frame}_mask.png'), mask * 255):
            raise OSError(f'Failed to record mask for {frame}')
        geometry = source['geometry_lines']
        lines = source['model_lines']
        lightness = cv2.cvtColor(image, cv2.COLOR_BGR2HLS)[:, :, 1].astype(np.float32)
        fragments = [part for line in lines for part in supported_fragments(line, lightness, 8, 14)]
        variants = {'geometry': geometry, 'clrernet': lines, 'paint_trim': geometry + fragments}
        for margin in margins:
            kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * margin + 1, 2 * margin + 1))
            expanded = cv2.dilate(mask, kernel) if margin else mask
            variants[f'mask_{margin}'] = geometry + remove_occluded(fragments, expanded)
        frames.append({'frame': frame, 'source_sha256': digest, 'vehicle_detections': detections,
                       'vehicle_pixels': int(mask.sum()), 'predictions': variants,
                       'metrics': {name: evaluate_lines(predictions, paint, interference)
                                   for name, predictions in variants.items()}})
    totals = {name: {key: sum(row['metrics'][name][key] for row in frames) for key in metrics}
              for name, metrics in frames[0]['metrics'].items()}
    return {'frames': frames, 'totals': totals}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    output = args.output.resolve()
    if output.parent != REPORTS or output.exists():
        parser.error('Use a new output directly under outputs/road_training')
    torch.set_num_threads(4)
    cv2.setNumThreads(2)
    model = ultralytics.YOLO(str(DEFAULT_SEG_WEIGHTS))
    classes = [index for index, name in model.names.items() if name in VEHICLES]
    if {model.names[index] for index in classes} != VEHICLES:
        raise ValueError('The segmentation weights do not expose the expected classes')
    payload = SOURCE.read_bytes()
    reference = json.loads(payload)['groups']
    samples = load_groups()
    output.mkdir()
    groups = {}
    for group in (DEVELOPMENT, CHECK):
        folder = output / group
        folder.mkdir()
        margins = MARGINS if group == DEVELOPMENT else (selected,)
        groups[group] = evaluate(samples[group], reference[group]['frames'], model, classes,
                                 margins, folder)
        if group == DEVELOPMENT:
            totals = groups[group]['totals']
            selected = min(MARGINS, key=lambda margin: (
                totals[f'mask_{margin}']['interference_covered'],
                -totals[f'mask_{margin}']['paint_covered'], margin))
    report = {'device': 'cpu', 'ultralytics': ultralytics.__version__,
              'source_sha256': sha256(payload).hexdigest(),
              'weights_sha256': sha256(DEFAULT_SEG_WEIGHTS.read_bytes()).hexdigest(),
              'vehicle_classes': sorted(VEHICLES), 'confidence': CONFIDENCE, 'imgsz': IMAGE_SIZE,
              'tolerance_pixels': TOLERANCE, 'margins_tested': MARGINS,
              'margin_selected_on_august': selected, 'groups': groups,
              'selection_rule': 'Minimize known interference, then maximize known paint, then use the smallest margin.',
              'scope': 'Sparse references on two previously used development clips.'}
    (output / 'report.json').write_text(json.dumps(report, indent=2) + '\n')
    print(json.dumps({'selected': selected, **{name: result['totals']
                                              for name, result in groups.items()}}, indent=2))


if __name__ == '__main__':
    main()
