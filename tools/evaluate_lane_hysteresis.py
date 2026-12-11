"""Compare fixed-threshold and seeded lane segmentation decoding."""
import argparse
from collections import Counter, defaultdict
from pathlib import Path
from tempfile import TemporaryDirectory

import cv2
import numpy as np
import torch

from compare_visible_lane_segments import read_head
from evaluate_lane_holdout import ROOT, counts, digest, dump, metrics, rasterize
from evaluate_lane_release import REPORTS
from run_clrernet_cpu import load_model
from train_visible_lane_segments import decode, extract, probabilities, read_road_group


def seeded_decode(probability, low, high, minimum_seed):
    _, labels = cv2.connectedComponents((probability >= low).astype(np.uint8), connectivity=8)
    seed_count = np.bincount(labels[probability >= high], minlength=int(labels.max())+1)
    accepted = seed_count >= minimum_seed
    accepted[0] = False
    return decode(accepted[labels].astype(np.float32), .5)


def evaluate(rows, rules):
    totals = defaultdict(lambda: defaultdict(Counter))
    frames = {}
    for row, probability in rows:
        predictions = {name: rule(probability) for name, rule in rules.items()}
        scores = {name: counts(rasterize(lines), row['reference']) for name, lines in predictions.items()}
        for name, score in scores.items():
            totals[row['lighting']][name].update(score)
        frames[row['frame']] = {'counts': scores, 'predictions': predictions}
    return {light: {name: metrics(value) for name, value in group.items()}
            for light, group in totals.items()}, frames


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--trained', required=True, type=Path)
    parser.add_argument('--output', required=True, type=Path)
    args = parser.parse_args()
    trained, output = args.trained.resolve(), args.output.resolve()
    if trained.parent != REPORTS or output.parent != REPORTS or output.exists():
        parser.error('Use a Song training run and a new Songs road training output')
    torch.set_num_threads(4)
    cv2.setNumThreads(2)
    model, _ = load_model()
    model.backbone.model.out_indices = (1, 2, 3, 4, 5)
    data = ROOT/'data/processed'
    development = data/'lane_style_blind_1210'
    comparisons = {
        'crosscamera': data/'lane_crosscamera_blind_1210',
        'day_route': data/'lane_mcap_day_reserve_1210',
        'night_route': data/'lane_night_new_clip_sample_1210',
    }
    dev = read_road_group(development)
    test = {name: read_road_group(folder) for name, folder in comparisons.items()}
    for rows in test.values():
        for field in ('clip', 'source_sha256', 'image_sha256'):
            if {row[field] for row in dev} & {row[field] for row in rows}:
                raise ValueError(f'Decoder selection and comparison share {field}')
    (head, high, appearance, pyramid), _ = read_head(trained, dev+[row for rows in test.values() for row in rows])
    neck = model.neck if pyramid else None

    def encode(rows):
        for row in rows:
            probability, = probabilities(head, [extract(model.backbone, row['pixels'], appearance, neck)])
            yield row, probability

    def baseline(probability):
        return decode(probability, high)

    configurations = {'fixed': None}
    rules = {'fixed': baseline}
    for low in (.45, .50, .55, .60, .65):
        if low >= high:
            continue
        for seed in (2, 5):
            name = f'low_{low:.2f}_seed_{seed}'
            configurations[name] = {'low': low, 'minimum_seed': seed}
            rules[name] = lambda probability, low=low, seed=seed: seeded_decode(probability, low, high, seed)
    dev_stats, _ = evaluate(encode(dev), rules)

    def rank(name):
        day, night = (dev_stats[light][name] for light in ('day', 'night'))
        return min(day['f1'], night['f1']), day['f1'] + night['f1'], name == 'fixed'

    selected = max(rules, key=rank)
    measured = {}
    for name, rows in test.items():
        selected_rules = {'fixed': baseline, 'selected': rules[selected]}
        summary, frames = evaluate(encode(rows), selected_rules)
        measured[name] = {'metrics': summary, 'frames': frames}
        print(f'{name} compared', flush=True)
    spec = {name: {file: digest(folder/f'{file}.json') for file in ('manifest', 'annotations')}
            for name, folder in {'development': development, **comparisons}.items()}
    report = {'head_sha256': digest(trained/'head.pt'), 'inputs': spec, 'high_threshold': high,
              'rules': configurations, 'development_metrics': dev_stats, 'selected': selected,
              'comparisons': measured}
    with TemporaryDirectory(dir=REPORTS) as temporary:
        stage = Path(temporary)/output.name
        stage.mkdir()
        (stage/'report.json').write_text(dump(report))
        stage.rename(output)
    print(dump({'selected': selected, **{name: result['metrics'] for name, result in measured.items()}}), end='')


if __name__ == '__main__':
    main()
