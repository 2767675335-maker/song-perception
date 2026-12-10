"""Locate visible markings lost during candidate generation, trimming or ranking."""
import argparse
from collections import Counter, defaultdict
import json
from pathlib import Path

import cv2
import numpy as np
import torch
from ultralytics import YOLO

from audit_lane_ceiling import expanded_variants
from evaluate_clrernet_vehicle_mask import VEHICLES, mask_vehicles
from evaluate_lane_ground_motion import lightness, raw_lines, trim
from evaluate_lane_holdout import MIN_OVERLAP, ROOT, digest, dump, lane_matches, lane_overlaps, match_counts, metrics
from evaluate_lane_holdout import rasterize
from evaluate_lane_paint_ridges import paint_ridges
from evaluate_lane_release import REPORTS
from prepare_pointpainting_labels import DEFAULT_SEG_WEIGHTS
from run_clrernet_cpu import WEIGHTS, load_model
from train_visible_lane_segments import read_road_group


def candidates(row, model, segmenter, classes, ranking):
    image = row['pixels']
    mask, _ = mask_vehicles(segmenter, image, classes)
    raw = raw_lines(model, image)
    baseline = trim(raw, lightness(image), mask, 8, .75, 4)
    expanded = expanded_variants(model, segmenter, classes, image, True, vehicle_mask=mask)
    previous = ranking['results']['visual_only']['frames'][row['frame']]['predictions']
    return {'raw': raw, 'baseline': baseline, 'expanded': [line for batch in expanded.values() for line in batch],
            'ridge': paint_ridges(image, mask), 'frozen_ranker': [{'points': line} for line in previous]}


def masks_by_mode(groups):
    pools = {}
    for name, lines in groups.items():
        masks = rasterize(line['points'] for line in lines)
        if name in ('expanded', 'ridge'):
            masks = list({np.flatnonzero(mask).tobytes(): mask for mask in masks}.values())
        pools[name] = masks
    return pools


def analyze(row, groups):
    truth = row['reference']
    pools = masks_by_mode(groups)
    whole = [*pools['raw'], *pools['expanded'], *pools['ridge']]
    modes = {name: lane_matches(masks, truth) for name, masks in pools.items()}
    forward, reverse = lane_overlaps(whole, truth), lane_overlaps(truth, whole).T
    bilateral = np.minimum(forward, reverse)
    coverage = bilateral >= MIN_OVERLAP
    result = {}
    for index, line in enumerate(row['lines']):
        matches = {name: bool(hits[:, index].any()) for name, hits in modes.items()}
        score = bilateral[:, index].max(initial=0.)
        if matches['baseline']:
            status = 'baseline_has_match'
        elif coverage[:, index].any():
            status = 'alternate_candidate_exists'
        elif score >= MIN_OVERLAP / 2:
            status = 'partial_overlap_only'
        else:
            status = 'no_local_candidate'
        result[str(index + 1)] = {'reference': line, 'status': status, 'matched_by': matches,
                                  'best_bilateral_overlap': float(score)}
    totals = {name: match_counts(hits) for name, hits in modes.items()}
    totals['oracle'] = {**match_counts(coverage), 'fp': 0}
    return result, totals


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--data', required=True, type=Path)
    parser.add_argument('--ranking', required=True, type=Path)
    parser.add_argument('--output', required=True, type=Path)
    parser.add_argument('--lighting', nargs='+', default=('day', 'night', 'dusk'))
    args = parser.parse_args()
    data, ranking, output = (item.resolve() for item in (args.data, args.ranking, args.output))
    if not data.is_relative_to(ROOT) or not ranking.is_relative_to(REPORTS) or output.parent != REPORTS or output.exists():
        parser.error('Use Song data and a new output under road_training')
    saved = json.loads(ranking.read_bytes())
    manifest, labels = digest(data/'manifest.json'), digest(data/'annotations.json')
    if saved['test_manifest_sha256'] != manifest or saved['test_annotations_sha256'] != labels:
        raise ValueError('Ranking inputs do not match the requested data')
    if saved['clr_weights_sha256'] != digest(WEIGHTS) or saved['vehicle_weights_sha256'] != digest(DEFAULT_SEG_WEIGHTS):
        raise ValueError('Ranking checkpoints differ')
    cv2.setNumThreads(2)
    torch.set_num_threads(4)
    model, _ = load_model()
    segmenter = YOLO(str(DEFAULT_SEG_WEIGHTS))
    classes = [index for index, name in segmenter.names.items() if name in VEHICLES]
    frames, categories, totals = {}, defaultdict(Counter), defaultdict(lambda: defaultdict(Counter))
    for row in read_road_group(data):
        lighting = row['lighting']
        if lighting not in args.lighting:
            continue
        status, values = analyze(row, candidates(row, model, segmenter, classes, saved))
        for name, counts in values.items():
            totals[lighting][name].update(counts)
        categories[lighting].update(line['status'] for line in status.values())
        frames[row['frame']] = {'lighting': lighting, 'references': status, 'counts': values}
        print(f'{row["frame"]}: {Counter(line["status"] for line in status.values())}', flush=True)
    computed = {group: {name: metrics(count) for name, count in methods.items()}
                for group, methods in totals.items()}
    for lighting, methods in computed.items():
        if (methods['baseline'] != saved['baseline'][lighting]
                or methods['frozen_ranker'] != saved['results']['visual_only']['held_out_metrics'][lighting]):
            raise ValueError(f'Archived baseline or ranker counts changed: {lighting}')
    report = {'manifest_sha256': manifest, 'annotations_sha256': labels, 'ranking_sha256': digest(ranking),
              'scope': 'Per-reference coverage is diagnostic. Oracle totals use one-to-one assignment and zero false positives.',
              'metrics': computed, 'failure_categories': dict(categories), 'frames': frames}
    output.mkdir()
    (output/'report.json').write_text(dump(report))
    print(dump({'metrics': computed, 'failure_categories': dict(categories)}), end='')


if __name__ == '__main__':
    main()
