"""Measure the effects of CLRerNet's lane-count cap and NMS on visible segments."""
import argparse
from collections import Counter, defaultdict
from pathlib import Path
from tempfile import TemporaryDirectory

import cv2
import torch
from ultralytics import YOLO

from evaluate_clrernet_vehicle_mask import VEHICLES, mask_vehicles
from evaluate_lane_ground_motion import lightness, trim, union
from evaluate_lane_holdout import ROOT, digest, dump, lane_matches, match_counts, metrics, rasterize
from evaluate_lane_release import REPORTS
from prepare_pointpainting_labels import DEFAULT_SEG_WEIGHTS
from run_clrernet_cpu import WEIGHTS, decoded_lines, image_predictions, load_model
from train_visible_lane_segments import read_road_group


VARIANTS = {'baseline': (.41, 4, 50), 'larger_cap': (.41, 12, 50),
            'lower_score': (.15, 12, 50), 'relaxed_nms': (.15, 12, 24),
            'wide_pool': (.04, 18, 18)}


def frame_modes(row, model, segmenter, classes):
    image = row['pixels']
    evidence = lightness(image)
    vehicles, _ = mask_vehicles(segmenter, image, classes)
    raw, crop = image_predictions(model, image)
    cfg = model.bbox_head.test_cfg
    keys = ('conf_threshold', 'nms_topk', 'nms_thres')
    original = [getattr(cfg, key) for key in keys]
    groups, uncertain, proposal_counts = {}, {}, {}
    try:
        for name, values in VARIANTS.items():
            for key, value in zip(keys, values, strict=True):
                setattr(cfg, key, value)
            lines = decoded_lines(model, raw, crop, image.shape, with_confidence=True)
            proposal_counts[name] = len(lines)
            groups[name] = trim(lines, evidence, vehicles, 8, .75, 4)
            uncertain[name] = trim(lines, evidence, vehicles, 6, .50, 4)
    finally:
        for key, value in zip(keys, original, strict=True):
            setattr(cfg, key, value)
    groups['high_support_supplement'] = union(groups['baseline'], [line for line in groups['relaxed_nms']
                                                                  if line['confidence'] >= .24])
    rows = {name: match_counts(lane_matches(rasterize(line['points'] for line in lines), row['reference']))
            for name, lines in groups.items()}
    for name, lines in uncertain.items():
        best = match_counts(lane_matches(rasterize(line['points'] for line in lines), row['reference']))
        rows[f'{name}_oracle'] = {**best, 'fp': 0}
    all_lines = [line for lines in uncertain.values() for line in lines]
    best = match_counts(lane_matches(rasterize(line['points'] for line in all_lines), row['reference']))
    rows['union_oracle'] = {**best, 'fp': 0}
    return {'metrics': rows, 'pretrim_proposals': proposal_counts,
            'predictions': {name: [line['points'] for line in lines] for name, lines in groups.items()}}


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
    groups = {}
    for path in paths:
        totals, frames = defaultdict(lambda: defaultdict(Counter)), {}
        for row in read_road_group(path):
            mode = frame_modes(row, model, segmenter, classes)
            for method, values in mode['metrics'].items():
                totals[row['lighting']][method].update(values)
            key = row['frame']
            frames[key] = {'lighting': row['lighting'], **mode}
            print(f'{path.name}/{key} raw lines: {mode["pretrim_proposals"]}', flush=True)
        groups[path.name] = {'manifest_sha256': digest(path/'manifest.json'),
                             'annotations_sha256': digest(path/'annotations.json'), 'frames': frames,
                             'metrics': {light: {name: metrics(value) for name, value in methods.items()}
                                         for light, methods in totals.items()}}
    report = {'decoder_settings': VARIANTS, 'scope': 'Fixed decoder ablations. Oracle uses low paint support and zero FP.',
              'checkpoint_sha256': digest(WEIGHTS), 'vehicle_sha256': digest(DEFAULT_SEG_WEIGHTS), 'datasets': groups}
    with TemporaryDirectory(dir=REPORTS) as location:
        stage = Path(location)/output.name
        stage.mkdir()
        (stage/'report.json').write_text(dump(report))
        if output.exists():
            raise FileExistsError(output)
        stage.rename(output)


if __name__ == '__main__':
    main()
