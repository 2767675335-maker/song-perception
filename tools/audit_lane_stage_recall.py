"""Locate visible markings lost during candidate generation, trimming or ranking."""
import argparse
from collections import Counter, defaultdict
import fcntl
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


def candidates(row, model, segmenter, classes, ranking, illumination_normalized):
    image = row['pixels']
    mask, _ = mask_vehicles(segmenter, image, classes)
    raw = raw_lines(model, image)
    baseline = trim(raw, lightness(image), mask, 8, .75, 4)
    expanded = expanded_variants(model, segmenter, classes, image, True, vehicle_mask=mask)
    previous = ranking['results']['visual_only']['frames'][row['frame']]['predictions']
    groups = {'raw': raw, 'baseline': baseline, 'expanded': [line for batch in expanded.values() for line in batch],
              'ridge': paint_ridges(image, mask), 'frozen_ranker': [{'points': line} for line in previous]}
    if illumination_normalized:
        groups['normalized_ridge'] = paint_ridges(image, mask, illumination_normalized=True)
    return groups


def masks_by_mode(groups):
    pools = {}
    for name, lines in groups.items():
        masks = rasterize(line['points'] for line in lines)
        if name in ('expanded', 'ridge', 'normalized_ridge'):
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
    if 'normalized_ridge' in modes:
        combined = np.concatenate((coverage, modes['normalized_ridge']))
        totals['oracle_with_normalized_ridge'] = {**match_counts(combined), 'fp': 0}
    if 'segmentation_head' in modes:
        combined = np.concatenate((coverage, modes['segmentation_head']))
        totals['oracle_with_segmentation_head'] = {**match_counts(combined), 'fp': 0}
    return result, totals


def update_record(path, payload):
    staging = path.with_suffix('.partial')
    staging.write_text(dump(payload))
    staging.replace(path)


def check_groups(rows, model, segmenter, classes, ranking, segmentation, args, checkpoint):
    frames = json.loads(checkpoint.read_bytes()) if checkpoint.exists() else {}
    categories, totals = defaultdict(Counter), defaultdict(lambda: defaultdict(Counter))
    for row in rows:
        lighting, name = row['lighting'], row['frame']
        if lighting not in args.lighting:
            continue
        if name not in frames:
            proposals = candidates(row, model, segmenter, classes, ranking, args.illumination_normalized)
            if segmentation:
                prediction = segmentation['groups'][lighting]['frames']['segmentation_head'][name]['prediction']
                proposals['segmentation_head'] = [{'points': line} for line in prediction]
            status, values = analyze(row, proposals)
            frames[name] = {'lighting': lighting, 'references': status, 'counts': values}
            update_record(checkpoint, frames)
            print(f'{name}: {Counter(line["status"] for line in status.values())}', flush=True)
        for method, counts in frames[name]['counts'].items():
            totals[lighting][method].update(counts)
        categories[lighting].update(line['status'] for line in frames[name]['references'].values())
    computed = {group: {name: metrics(count) for name, count in methods.items()}
                for group, methods in totals.items()}
    for lighting, methods in computed.items():
        if (methods['baseline'] != ranking['baseline'][lighting]
                or methods['frozen_ranker'] != ranking['results']['visual_only']['held_out_metrics'][lighting]):
            raise ValueError(f'Archived baseline or ranker counts changed: {lighting}')
    return computed, dict(categories), frames


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--data', required=True, type=Path)
    parser.add_argument('--ranking', required=True, type=Path)
    parser.add_argument('--output', required=True, type=Path)
    parser.add_argument('--lighting', nargs='+', default=('day', 'night', 'dusk'))
    parser.add_argument('--illumination-normalized', action='store_true',
                        help='Measure coverage added by a local illumination normalization branch')
    parser.add_argument('--segmentation-report', type=Path, help='Measure coverage added by a frozen segmentation head')
    parser.add_argument('--resume', action='store_true', help='Continue a previously interrupted audit')
    args = parser.parse_args()
    data, ranking, output = (item.resolve() for item in (args.data, args.ranking, args.output))
    if (not data.is_relative_to(ROOT) or not ranking.is_relative_to(REPORTS) or output.parent != REPORTS
            or (output.exists() and not args.resume)):
        parser.error('Use Song data and an output under road_training')
    saved = json.loads(ranking.read_bytes())
    manifest, labels = digest(data/'manifest.json'), digest(data/'annotations.json')
    if saved['test_manifest_sha256'] != manifest or saved['test_annotations_sha256'] != labels:
        raise ValueError('Ranking inputs do not match the requested data')
    if saved['clr_weights_sha256'] != digest(WEIGHTS) or saved['vehicle_weights_sha256'] != digest(DEFAULT_SEG_WEIGHTS):
        raise ValueError('Ranking checkpoints differ')
    segmentation = {}
    if args.segmentation_report is not None:
        segmentation_path = args.segmentation_report.resolve()
        if not segmentation_path.is_relative_to(REPORTS):
            parser.error('Use a segmentation report from Song')
        segmentation = json.loads(segmentation_path.read_bytes())
        if segmentation['manifest_sha256'] != manifest or segmentation['annotations_sha256'] != labels:
            raise ValueError('Segmentation inputs do not match the requested data')
    cv2.setNumThreads(2)
    torch.set_num_threads(4)
    model, _ = load_model()
    segmenter = YOLO(str(DEFAULT_SEG_WEIGHTS))
    classes = [index for index, name in segmenter.names.items() if name in VEHICLES]
    spec = {'manifest_sha256': manifest, 'annotations_sha256': labels, 'ranking_sha256': digest(ranking),
            'lighting': sorted(set(args.lighting)), 'illumination_normalized': args.illumination_normalized,
            'implementation_sha256': digest(Path(__file__))}
    if segmentation:
        spec['segmentation_report_sha256'] = digest(segmentation_path)
    output.mkdir(exist_ok=args.resume)
    with (output/'.lock').open('a') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        if (output/'report.json').exists():
            raise FileExistsError('Audit already completed')
        marker = output/'run_spec.json'
        if marker.exists() and json.loads(marker.read_bytes()) != spec:
            raise ValueError('Saved audit uses different inputs or code')
        if not marker.exists():
            update_record(marker, spec)
        checkpoint = output/'frames_in_progress.json'
        computed, categories, frames = check_groups(read_road_group(data), model, segmenter, classes,
                                                     saved, segmentation, args, checkpoint)
        report = {**spec, 'scope': 'Per-reference coverage is diagnostic. Oracle totals use one-to-one '
                                  'assignment and zero false positives.', 'metrics': computed,
                  'failure_categories': categories, 'frames': frames}
        update_record(output/'report.json', report)
        checkpoint.unlink(missing_ok=True)
    print(dump({'metrics': computed, 'failure_categories': categories}), end='')


if __name__ == '__main__':
    main()
