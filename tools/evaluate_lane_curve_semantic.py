"""Evaluate semantic visibility along expanded CLRerNet curves."""
import argparse
from collections import Counter, defaultdict
from pathlib import Path

import cv2
import numpy as np
import torch
from ultralytics import YOLO

from audit_lane_ceiling import additional_camera_views
from compare_visible_lane_segments import read_head
from evaluate_clrernet_vehicle_mask import VEHICLES, mask_vehicles
from evaluate_lane_ground_motion import lightness, trim as paint_trim
from evaluate_lane_holdout import ROOT, SIZE, digest, dump, lane_matches, match_counts, metrics, rasterize
from evaluate_lane_local_semantic_trim import trim
from evaluate_lane_release import REPORTS
from prepare_pointpainting_labels import DEFAULT_SEG_WEIGHTS
from run_clrernet_cpu import WEIGHTS, load_model, predict
from src.models.lane_row_anchors import add_novel_lanes
from train_visible_lane_segments import TOP, decode, extract, probabilities, read_road_group


THRESHOLDS = (.35, .50, .65)
EXPANDED = {'conf_threshold': .04, 'nms_topk': 18, 'nms_thres': 18}


def curve_views(model, image):
    config = model.bbox_head.test_cfg
    original = {key: getattr(config, key) for key in EXPANDED}
    try:
        for key, value in EXPANDED.items():
            setattr(config, key, value)
        return {'full': predict(model, image, with_confidence=True),
                **additional_camera_views(model, image)}
    finally:
        for key, value in original.items():
            setattr(config, key, value)


def semantic_fragments(views, probability, threshold):
    result = []
    for view, curves in views.items():
        for curve in curves:
            for fragment in trim([curve], probability, threshold):
                result.append({**fragment, 'view': view, 'confidence': curve['confidence']})
    return sorted(result, key=lambda line: line['confidence'], reverse=True)


def compare(rows, model, head, vehicle_model, classes, thresholds):
    segmenter, threshold, appearance, pyramid = head
    totals = defaultdict(lambda: defaultdict(Counter))
    frames = {}
    for row in rows:
        image = row['pixels']
        mask, _ = mask_vehicles(vehicle_model, image, classes)
        base = paint_trim(predict(model, image, with_confidence=True), lightness(image), mask, 8, .75, 4)
        views = curve_views(model, image)
        encoded = extract(model.backbone, image, appearance, model.neck if pyramid else None)
        chance, = probabilities(segmenter, [encoded])
        visible = np.zeros(image.shape[:2], dtype=np.float32)
        visible[TOP:] = cv2.resize(chance, (SIZE[0], SIZE[1] - TOP))
        visible[mask != 0] = 0.
        predictions = {'fixed_curve': base,
                       'segmentation': [{'points': line} for line in decode(chance, threshold)]}
        for cutoff in thresholds:
            fragments = semantic_fragments(views, visible, cutoff)
            predictions[f'curve_{cutoff:.2f}'] = add_novel_lanes([], fragments, image.shape[:2])
            predictions[f'combined_{cutoff:.2f}'] = add_novel_lanes(base, fragments, image.shape[:2])
        measured = {}
        for name, lines in predictions.items():
            hits = lane_matches(rasterize(line['points'] for line in lines), row['reference'])
            measured[name] = match_counts(hits)
            totals[row['lighting']][name].update(measured[name])
        frames[row['frame']] = {'clip': row['clip'], 'lighting': row['lighting'],
                                'metrics': measured, 'predictions': predictions}
        print(f"{row['frame']} compared", flush=True)
    return {'metrics': {lighting: {name: metrics(counts) for name, counts in variants.items()}
                        for lighting, variants in totals.items()}, 'frames': frames}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--development', type=Path, required=True)
    parser.add_argument('--diagnostic', type=Path, required=True)
    parser.add_argument('--trained', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    development, diagnostic, trained, output = (
        path.resolve() for path in (args.development, args.diagnostic, args.trained, args.output))
    if (not all(path.is_relative_to(ROOT) for path in (development, diagnostic, trained))
            or output.parent != REPORTS or output.exists()):
        parser.error('Use Song inputs and a new road_training output')
    cv2.setNumThreads(2)
    torch.set_num_threads(4)
    dev, test = (read_road_group(path) for path in (development, diagnostic))
    for key in ('clip', 'source_sha256'):
        if {row[key] for row in dev} & {row[key] for row in test}:
            parser.error(f'Development and diagnostic share a {key}')
    head, _ = read_head(trained, dev + test)
    model, _ = load_model()
    model.backbone.model.out_indices = (1, 2, 3, 4, 5)
    vehicle_model = YOLO(str(DEFAULT_SEG_WEIGHTS))
    classes = [index for index, name in vehicle_model.names.items() if name in VEHICLES]
    tuning = compare(dev, model, head, vehicle_model, classes, THRESHOLDS)
    candidate_names = [f'{mode}_{cutoff:.2f}' for mode in ('curve', 'combined') for cutoff in THRESHOLDS]
    selected = max(candidate_names, key=lambda name: (
        min(tuning['metrics'][group][name]['f1'] for group in ('day', 'night')),
        sum(tuning['metrics'][group][name]['f1'] for group in ('day', 'night'))))
    cutoff = float(selected.split('_')[1])
    result = compare(test, model, head, vehicle_model, classes, (cutoff,))
    report = {'scope': 'Threshold selected on previously reviewed development routes. '
                       'Diagnostic routes were previously evaluated and are not a fresh acceptance test.',
              'selected': selected, 'expanded': EXPANDED,
              'input_sha256': {str(path.relative_to(ROOT)): digest(path) for path in (
                  development/'manifest.json', development/'annotations.json',
                  diagnostic/'manifest.json', diagnostic/'annotations.json',
                  trained/'head.pt', WEIGHTS, DEFAULT_SEG_WEIGHTS)},
              'development': tuning, 'diagnostic': result}
    output.mkdir()
    with (output/'report.json').open('x') as stream:
        stream.write(dump(report))
    print(dump({'selected': selected, 'diagnostic': result['metrics']}), end='')


if __name__ == '__main__':
    main()
