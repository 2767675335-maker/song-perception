"""Evaluate local semantic trimming of cached CLRerNet lane curves."""
import json
from collections import Counter

import cv2
import numpy as np
import torch

from evaluate_lane_holdout import counts, digest, metrics, rasterize, read_manifest
from evaluate_lane_semantic_confidence import CHECKPOINT, SIZE, evaluate_lines, load_groups, model_input
from evaluate_lane_semantics_on_clrernet import ANNOTATIONS, OUTPUT, PREDICTIONS
from review_lane_bev_overlay import draw, panel
from src.models.road_pilot_net import RoadPilotNet


REPORTS = OUTPUT.parent
SOURCE = REPORTS / 'lane_clrernet_dla34_comparison/report.json'
VEHICLE_TRIM = REPORTS / 'lane_clrernet_vehicle_mask/report.json'
DESTINATION = REPORTS / 'lane_local_semantic_trim_1210'
THRESHOLDS = (.35, .50, .65)


def trim(lines, probabilities, threshold):
    result = []
    height, width = probabilities.shape
    for line in lines:
        points = np.asarray(line['points'], dtype=float)
        arc = np.r_[0., np.linalg.norm(np.diff(points, axis=0), axis=1).cumsum()]
        if arc[-1] < 16:
            continue
        distances = np.arange(0., arc[-1] + .01)
        samples = np.column_stack([np.interp(distances, arc, axis) for axis in points.T])
        x, y = np.rint(samples).astype(np.int32).T
        nearby = np.clip(x[:, None] + np.arange(-4, 5), 0, width - 1)
        scores = probabilities[y.clip(0, height - 1)[:, None], nearby].max(axis=1)
        local_mean = cv2.blur(scores[None, :], (15, 1)).ravel()
        hits = np.flatnonzero(local_mean >= threshold)
        for run in np.split(hits, np.flatnonzero(np.diff(hits) > 9) + 1):
            if len(run) >= 12 and run[-1] - run[0] >= 16:
                result.append({'points': samples[run[0]:run[-1] + 1].tolist()})
    return result


def lane_probability(model, image):
    scores = model(model_input(image)[None])[0, 0].sigmoid().numpy()
    return cv2.resize(scores, SIZE, interpolation=cv2.INTER_LINEAR)


def as_lines(points):
    return [{'points': line} for line in points]


@torch.inference_mode()
def main():
    if DESTINATION.exists():
        raise FileExistsError(DESTINATION)
    torch.set_num_threads(4)
    cv2.setNumThreads(2)
    checkpoint = torch.load(CHECKPOINT, map_location='cpu', weights_only=True)
    model = RoadPilotNet().eval()
    model.load_state_dict(checkpoint['state_dict'], strict=True)
    cached = json.loads(SOURCE.read_bytes())['groups']
    cached_trim = json.loads(VEHICLE_TRIM.read_bytes())['groups']
    development = {}
    for group, samples in load_groups().items():
        totals = {name: Counter() for name in ('raw', 'paint_vehicle', *THRESHOLDS)}
        for (frame, image, paint, interference, fingerprint), row, masking in zip(
                samples, cached[group]['frames'], cached_trim[group]['frames'], strict=True):
            if any((source['frame'], source['source_sha256']) != (frame, fingerprint)
                   for source in (row, masking)):
                raise ValueError(f'Mismatched development frame: {frame}')
            original = row['model_lines']
            mask_predictions = masking['predictions']
            geometry = mask_predictions['geometry']
            if mask_predictions['mask_0'][:len(geometry)] != geometry:
                raise ValueError(f'Unexpected geometry prefix: {frame}')
            probability = lane_probability(model, image)
            variants = {'raw': original, 'paint_vehicle': mask_predictions['mask_0'][len(geometry):]}
            variants.update({threshold: trim(original, probability, threshold) for threshold in THRESHOLDS})
            for name, lines in variants.items():
                totals[name].update(evaluate_lines(lines, paint, interference))
        development[group] = totals
    # Compare known interference first, then favor retained paint at the same interference.
    selected = min(THRESHOLDS, key=lambda threshold: (
        sum(group[threshold]['interference_covered'] for group in development.values()),
        -sum(group[threshold]['paint_covered'] for group in development.values())))

    entries, manifest = read_manifest()
    annotations = json.loads(ANNOTATIONS.read_bytes())
    predictions = json.loads(PREDICTIONS.read_bytes())
    if any(source['manifest_sha256'] != manifest for source in (annotations, predictions)):
        raise ValueError('KITTI manifest mismatch')
    totals = {name: Counter() for name in ('geometry', 'raw', 'paint_vehicle', 'local_semantic')}
    frames, cards = {}, []
    for entry in entries:
        frame = entry['frame']
        label = annotations['frames'][frame]
        if label['reviewed'] is not True:
            raise ValueError(f'Incomplete annotation: {frame}')
        image = cv2.imread(str(OUTPUT / 'blind' / entry['image']))
        if image is None:
            raise ValueError(f'Cannot read frozen image: {frame}')
        row = predictions['frames'][frame]
        if row['fusion'][:len(row['geometry'])] != row['geometry']:
            raise ValueError(f'Unexpected geometry prefix: {frame}')
        raw = as_lines(row['clrernet'])
        variants = {'geometry': as_lines(row['geometry']), 'raw': raw,
                    'paint_vehicle': as_lines(row['fusion'][len(row['geometry']):]),
                    'local_semantic': trim(raw, lane_probability(model, image), selected)}
        reference = rasterize(label['lines'])
        frames[frame] = {}
        for name, lines in variants.items():
            measured = counts(rasterize(line['points'] for line in lines), reference)
            totals[name].update(measured)
            frames[frame][name] = measured
        if raw:
            cards.append(np.hstack([
                panel(draw(image, as_lines(label['lines']), (215, 140, 235)), f'{frame} | Reference'),
                panel(draw(image, variants['paint_vehicle'], (60, 245, 245)), 'Paint and vehicle mask'),
                panel(draw(image, variants['local_semantic'], (60, 245, 245)), 'Local semantic trim'),
            ]))
    scores = {name: metrics(values) for name, values in totals.items()}
    report = {'thresholds': THRESHOLDS, 'selected_on_development': selected, 'development': development,
              'checkpoint_sha256': digest(CHECKPOINT), 'development_predictions_sha256': digest(SOURCE),
              'vehicle_trim_sha256': digest(VEHICLE_TRIM), 'manifest_sha256': manifest,
              'predictions_sha256': digest(PREDICTIONS), 'annotations_sha256': digest(ANNOTATIONS),
              'kitti': scores, 'kitti_frames': frames,
              'scope': 'Known sparse references on two development clips and exploratory line-level scoring '
                       'on 12 previously reviewed KITTI frames.'}
    DESTINATION.mkdir()
    if not cv2.imwrite(str(DESTINATION / 'comparison.jpg'), np.vstack(cards)):
        raise OSError('Could not save visual comparison')
    (DESTINATION / 'report.json').write_text(json.dumps(report, indent=2) + '\n')
    print(json.dumps({'threshold': selected, 'development': development, 'kitti': scores}, indent=2))


if __name__ == '__main__':
    main()
