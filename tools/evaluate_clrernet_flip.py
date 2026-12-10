"""Compare horizontal flip agreement and supplementation for visible lane paint."""
import argparse
from collections import Counter
import json
from pathlib import Path
from tempfile import TemporaryDirectory

import cv2
import numpy as np
import torch
from ultralytics import YOLO

from evaluate_clrernet_paint_trim import SOURCE, supported_fragments
from evaluate_clrernet_sample import REPORTS, evaluate_lines, load_groups
from evaluate_clrernet_vehicle_mask import VEHICLES, mask_vehicles, remove_occluded
from evaluate_lane_holdout import (
    MIN_OVERLAP, SIZE, TOLERANCE, counts, digest, metrics, rasterize, read_manifest,
)
from evaluate_lane_semantics_on_clrernet import ANNOTATIONS, OUTPUT as KITTI, PREDICTIONS
from prepare_pointpainting_labels import DEFAULT_SEG_WEIGHTS
from review_lane_bev_overlay import draw, panel
from review_lane_night_hood import BASELINE as NIGHT_BASELINE, HOOD_EDGE, SAMPLE, clip_hood
from run_clrernet_cpu import WEIGHTS, load_model, predict
from src.models.lane_row_anchors import add_novel_lanes


MASKS = REPORTS / 'lane_clrernet_vehicle_mask'


def flip_variants(model, image, original, vehicle_mask):
    width = image.shape[1]
    flipped = [{'points': [[width - 1 - x, y] for x, y in line]}
               for line in predict(model, cv2.flip(image, 1))]
    original = [line for line in original if rasterize([line['points']])]
    matches = rasterize(line['points'] for line in flipped)
    agreed = [line for line in original if counts(rasterize([line['points']]), matches)['tp']]
    union = add_novel_lanes(original, flipped, image.shape[:2], TOLERANCE)
    lightness = cv2.cvtColor(image, cv2.COLOR_BGR2HLS)[:, :, 1].astype(np.float32)
    variants = {}
    for name, candidates in (('original', original), ('agreement', agreed), ('supplement', union)):
        fragments = [part for line in candidates for part in supported_fragments(line, lightness, 8, 14)]
        variants[name] = remove_occluded(fragments, vehicle_mask)
    return variants, {'original': len(original), 'flipped': len(flipped),
                      'agreement': len(agreed), 'supplement': len(union)}


def check_development(model):
    cached = json.loads(SOURCE.read_bytes())['groups']
    masked = json.loads((MASKS / 'report.json').read_bytes())['groups']
    reports = {}
    for group, samples in load_groups().items():
        frames, totals = {}, {}
        for (frame, image, paint, interference, image_hash), row, reference in zip(
                samples, cached[group]['frames'], masked[group]['frames'], strict=True):
            if any((record['frame'], record['source_sha256']) != (frame, image_hash)
                   for record in (row, reference)):
                raise ValueError(f'Development cache mismatch: {frame}')
            mask = cv2.imread(str(MASKS / group / f'{frame}_mask.png'), cv2.IMREAD_GRAYSCALE)
            if mask is None or np.count_nonzero(mask) != reference['vehicle_pixels']:
                raise ValueError(f'Vehicle mask mismatch: {frame}')
            variants, curves = flip_variants(model, image, row['model_lines'], mask)
            recorded = reference['predictions']
            if variants['original'] != recorded['mask_0'][len(recorded['geometry']):]:
                raise ValueError(f'Paint and vehicle baseline changed: {frame}')
            results = {name: evaluate_lines(lines, paint, interference) for name, lines in variants.items()}
            for name, values in results.items():
                totals.setdefault(name, Counter()).update(values)
            frames[frame] = {'metrics': results, 'curve_counts': curves}
        reports[group] = {'totals': totals, 'frames': frames}
    return reports


def check_kitti(model, segmenter, classes):
    entries, fingerprint = read_manifest()
    labels, cache = [json.loads(path.read_bytes()) for path in (ANNOTATIONS, PREDICTIONS)]
    if any(data['manifest_sha256'] != fingerprint for data in (labels, cache)):
        raise ValueError('Frozen KITTI image manifest mismatch')
    if cache['vehicle_weights_sha256'] != digest(DEFAULT_SEG_WEIGHTS):
        raise ValueError('Vehicle-mask weights differ from the cached baseline')
    frames, totals, cards = {}, {}, []
    for entry in entries:
        frame = entry['frame']
        label = labels['frames'][frame]
        if label['reviewed'] is not True:
            raise ValueError(f'Unreviewed KITTI frame: {frame}')
        image = cv2.imread(str(KITTI / 'blind' / entry['image']))
        if image is None or image.shape[1::-1] != SIZE:
            raise ValueError(f'Invalid KITTI image: {frame}')
        mask, _ = mask_vehicles(segmenter, image, classes)
        cached = cache['frames'][frame]
        original = [{'points': line} for line in cached['clrernet']]
        variants, curves = flip_variants(model, image, original, mask)
        baseline = cached['fusion'][len(cached['geometry']):]
        if [line['points'] for line in variants['original']] != baseline:
            raise ValueError(f'KITTI baseline changed: {frame}')
        references = rasterize(label['lines'])
        scores = {name: counts(rasterize(line['points'] for line in lines), references)
                  for name, lines in variants.items()}
        for name, values in scores.items():
            totals.setdefault(name, Counter()).update(values)
        frames[frame] = {'metrics': scores, 'curve_counts': curves, 'predictions': variants}
        if any(lines != variants['original'] for lines in variants.values()) or frame in ('004617', '003489'):
            cards.append(np.hstack([
                panel(draw(image, [{'points': line} for line in label['lines']], (215, 140, 235)),
                      f'{frame} | Reference'),
                *[panel(draw(image, lines, (60, 245, 245)), name.title()) for name, lines in variants.items()],
            ]))
    return {'manifest_sha256': fingerprint, 'totals': {name: metrics(values) for name, values in totals.items()},
            'frames': frames}, np.vstack(cards)


def check_night(model, segmenter, classes):
    manifest = SAMPLE / 'manifest.json'
    hashes = {entry['local']: entry['sha256'] for entry in json.loads(manifest.read_bytes())['files']}
    x, y = np.array(HOOD_EDGE).T
    hood_top = np.interp(np.arange(SIZE[0]), x, y)
    rows, cards = {}, []
    for row in json.loads(NIGHT_BASELINE.read_bytes())['frames']:
        frame = row['frame']
        path = SAMPLE / f'{frame}.jpeg'
        if digest(path) != hashes[path.name]:
            raise ValueError(f'Unexpected night image: {frame}')
        original = cv2.imread(str(path))
        if original is None:
            raise ValueError(f'Cannot decode night image: {frame}')
        image = cv2.resize(original, SIZE, interpolation=cv2.INTER_AREA)
        mask, _ = mask_vehicles(segmenter, image, classes)
        variants, curves = flip_variants(model, image, row['predictions']['clrernet'], mask)
        if variants['original'] != row['predictions']['trimmed']:
            raise ValueError(f'Night paint and vehicle baseline changed: {frame}')
        clipped = {name: clip_hood(lines, hood_top) for name, lines in variants.items()}
        rows[frame] = {'curve_counts': curves, 'predictions': clipped}
        cards.append(np.hstack([
            panel(image, f'{frame} | Input'),
            *[panel(draw(image, lines, (60, 245, 245)), name.title()) for name, lines in clipped.items()],
        ]))
    return {'manifest_sha256': digest(manifest), 'prior_night_sha256': digest(NIGHT_BASELINE),
            'scope': 'Visual review with the same camera-specific hood mask in all variants.', 'frames': rows
            }, np.vstack(cards)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', required=True, type=Path)
    output = parser.parse_args().output.resolve()
    if output.parent != REPORTS or output.exists():
        parser.error('Use a new output directly under outputs/road_training')
    torch.set_num_threads(4)
    cv2.setNumThreads(2)
    model, _ = load_model()
    segmenter = YOLO(str(DEFAULT_SEG_WEIGHTS))
    classes = [index for index, name in segmenter.names.items() if name in VEHICLES]
    if {segmenter.names[index] for index in classes} != VEHICLES:
        raise ValueError('Unexpected vehicle mask classes')
    development = check_development(model)
    print(json.dumps({group: result['totals'] for group, result in development.items()}, indent=2), flush=True)
    kitti, image = check_kitti(model, segmenter, classes)
    night, night_image = check_night(model, segmenter, classes)
    report = {'device': 'cpu', 'image_size': SIZE, 'agreement_tolerance_px': TOLERANCE,
              'agreement_bidirectional_overlap': MIN_OVERLAP, 'paint_contrast': 8, 'maximum_gap_samples': 14,
              'inputs_sha256': {str(path.relative_to(REPORTS.parent.parent)): digest(path)
                                for path in (WEIGHTS, DEFAULT_SEG_WEIGHTS, SOURCE, MASKS / 'report.json',
                                             ANNOTATIONS, PREDICTIONS)},
              'scope': 'Previously reviewed KITTI frames and two sparse daytime development clips.',
              'development': development, 'kitti': kitti, 'night': night}
    with TemporaryDirectory(dir=REPORTS) as staging:
        result = Path(staging) / output.name
        result.mkdir()
        if not cv2.imwrite(str(result / 'comparison.jpg'), image):
            raise OSError('Could not save the KITTI comparison')
        if not cv2.imwrite(str(result / 'night.jpg'), night_image):
            raise OSError('Could not save the night comparison')
        (result / 'report.json').write_text(json.dumps(report, indent=2) + '\n')
        if output.exists():
            raise FileExistsError(output)
        result.rename(output)
    print(json.dumps(kitti['totals'], indent=2))


if __name__ == '__main__':
    main()
