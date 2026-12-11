"""Compare fixed lane segmentation with high-resolution crops in image coordinates."""
import argparse
from collections import Counter
from pathlib import Path
from tempfile import TemporaryDirectory

import cv2
import numpy as np
import torch

from compare_visible_lane_segments import read_head
from evaluate_lane_holdout import ROOT, SIZE, counts, digest, dump, metrics, rasterize
from evaluate_lane_release import REPORTS
from run_clrernet_cpu import load_model
from train_visible_lane_segments import TOP, decode, extract, probabilities, read_road_group


VIEWS = ((112, 118, 848, 498), (0, 128, 704, 512), (256, 128, 960, 512))
MODES = ('full_image', 'crop_maximum', 'crop_mean', 'crop_confirmation')


def project_crop(probability, view, shape):
    x0, y0, x1, y1 = view
    height, width = shape
    x = (np.arange(width, dtype=np.float32) * SIZE[0] / width - x0) / (x1 - x0)
    road_y = TOP + np.arange(height, dtype=np.float32) * (SIZE[1] - TOP) / height
    y = ((road_y - y0) * SIZE[1] / (y1 - y0) - TOP) / (SIZE[1] - TOP)
    map_x, map_y = np.meshgrid(x, y)
    # Low weights at crop borders keep partial fragments from dominating the ensemble.
    weight = np.clip(np.minimum(map_x, 1.-map_x)*18., 0., 1.)
    weight *= np.clip(np.minimum(map_y, 1.-map_y)*18., 0., 1.)
    values = cv2.remap(probability, map_x * probability.shape[1], map_y * probability.shape[0],
                       cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)
    return values, weight


def predict_maps(image, model, model_head):
    head, _, appearance, pyramid = model_head
    neck = model.neck if pyramid else None
    images = [image]
    for x0, y0, x1, y1 in VIEWS:
        images.append(cv2.resize(image[y0:y1, x0:x1], SIZE, interpolation=cv2.INTER_LINEAR))
    full, *crops = probabilities(head, [extract(model.backbone, view, appearance, neck) for view in images])
    total = full.copy()
    weights = np.ones_like(full)
    maximum = full.copy()
    best_crop = np.zeros_like(full)
    for crop, view in zip(crops, VIEWS, strict=True):
        projected, weight = project_crop(crop, view, full.shape)
        blended = full + weight * (projected-full)
        maximum = np.maximum(maximum, blended)
        best_crop = np.maximum(best_crop, blended * (weight > .5))
        total += projected * weight
        weights += weight
    mean = total / weights
    confirmation = np.where(best_crop > 0., .6*full + .4*best_crop, full)
    return dict(zip(MODES, (full, maximum, mean, confirmation), strict=True))


def evaluate(rows, model, head):
    totals, frames = {}, {}
    for row in rows:
        group = row['lighting']
        summaries = totals.setdefault(group, {name: Counter(tp=0, fp=0, fn=0) for name in (*MODES, 'candidate_ceiling')})
        maps = predict_maps(row['pixels'], model, head)
        segments = {name: decode(probability, head[1]) for name, probability in maps.items()}
        masks = {name: rasterize(lines) for name, lines in segments.items()}
        scored = {name: counts(lines, row['reference']) for name, lines in masks.items()}
        ceiling = counts([mask for lines in masks.values() for mask in lines], row['reference'])
        scored['candidate_ceiling'] = {**ceiling, 'fp': 0}
        for name, result in scored.items():
            summaries[name].update(result)
        frames[row['frame']] = {'clip': row['clip'], 'metrics': scored, 'predictions': segments}
        print(f"{row['frame']} compared", flush=True)
    return {'metrics': {group: {name: metrics(value) for name, value in models.items()}
                        for group, models in totals.items()}, 'frames': frames}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--data', type=Path, required=True)
    parser.add_argument('--trained', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    data, trained, output = (path.resolve() for path in (args.data, args.trained, args.output))
    if not data.is_relative_to(ROOT) or trained.parent != REPORTS or output.parent != REPORTS or output.exists():
        parser.error('Use Song inputs and a new road_training output')
    cv2.setNumThreads(2)
    torch.set_num_threads(4)
    rows = read_road_group(data)
    head, _ = read_head(trained, rows)
    model, _ = load_model()
    model.backbone.model.out_indices = (1, 2, 3, 4, 5)
    result = evaluate(rows, model, head)
    spec = {'manifest_sha256': digest(data/'manifest.json'), 'annotations_sha256': digest(data/'annotations.json'),
            'training_report_sha256': digest(trained/'report.json'), 'head_sha256': digest(trained/'head.pt'),
            'crops': VIEWS, 'threshold': head[1], 'scope': 'All variants use the same frozen threshold. '
                      'Candidate ceiling uses annotation and assumes zero false positives.'}
    with TemporaryDirectory(dir=REPORTS) as directory:
        staging = Path(directory)/output.name
        staging.mkdir()
        (staging/'report.json').write_text(dump({**spec, **result}))
        staging.rename(output)
    print(dump(result['metrics']), end='')


if __name__ == '__main__':
    main()
