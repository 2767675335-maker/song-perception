"""Train a visible-marking ranker on frozen camera and segmentation proposals."""
import argparse
from collections import Counter
import json
from pathlib import Path
from tempfile import TemporaryDirectory

import cv2
import numpy as np

from evaluate_lane_candidate_ranking import FEATURES, features, fit, probabilities
from evaluate_lane_holdout import MIN_OVERLAP, ROOT, digest, dump, lane_matches, lane_overlaps
from evaluate_lane_holdout import match_counts, metrics, rasterize
from evaluate_lane_release import REPORTS
from train_lane_ridge_ranker import ROAD_FEATURES, criterion, measure, road_context
from train_visible_lane_segments import read_road_group


SOURCES = ('original', 'paint_ranker', 'segmentation')
FUSION_FEATURES = (*FEATURES, 'model_score', 'paint_ranker_vote', 'segmentation_vote',
                   'share_near_baseline', 'share_near_ranker', 'share_near_segmentation', *ROAD_FEATURES)


def proposals(data, archive_dir, camera, ranker, segmentation):
    source_paths = [archive_dir/name/'report.json' for name in (camera, ranker, segmentation)]
    references, ranked, segmented = (json.loads(path.read_bytes()) for path in source_paths)
    expected = tuple(digest(data/f'{name}.json') for name in ('manifest', 'annotations'))
    for report in (references, ranked, segmented):
        fingerprints = tuple(report.get(f'{key}_sha256', report.get(f'test_{key}_sha256'))
                             for key in ('manifest', 'annotations'))
        if fingerprints != expected:
            raise ValueError(f'Frozen predictions do not match {data}')
    rows = []
    for row in read_road_group(data):
        frame, lighting = row['frame'], row['lighting']
        baseline = references['groups'][lighting]['frames'][frame]['predictions']['clrernet']
        rank = ranked['results']['visual_only']['frames'][frame]['predictions']
        mask = segmented['groups'][lighting]['frames']['segmentation_head'][frame]['prediction']
        groups = (baseline, [{'points': line} for line in rank], [{'points': line} for line in mask])
        items = {}
        pool_by_source = {name: [] for name in SOURCES}
        for name, candidates in zip(SOURCES, groups, strict=True):
            for line in candidates:
                rasters = rasterize([line['points']])
                if not rasters:
                    continue
                raster, = rasters
                key = np.flatnonzero(raster).tobytes()
                item = items.setdefault(key, {'points': line['points'], 'mask': raster, 'sources': set(), 'score': 0.})
                item['sources'].add(name)
                item['score'] = max(item['score'], line.get('confidence', 0.))
                pool_by_source[name].append(raster)
        candidates = list(items.values())
        masks = [item['mask'] for item in candidates]
        all_lines = [item['points'] for item in candidates]
        confidence = np.asarray([item['score'] for item in candidates])
        image = cv2.cvtColor(row['pixels'], cv2.COLOR_BGR2HLS)[:, :, 1].astype(np.float32)
        support = [lane_overlaps(masks, group).max(axis=1, initial=0.) for group in pool_by_source.values()]
        context = road_context(all_lines, confidence, np.zeros(len(all_lines)))
        descriptors = [(*features(item, image, item['sources']), item['score'],
                        'paint_ranker' in item['sources'], 'segmentation' in item['sources'],
                        *(values[i] for values in support), *context[i]) for i, item in enumerate(candidates)]
        forward = lane_overlaps(masks, row['reference'])
        backward = lane_overlaps(row['reference'], masks).T
        coverage = np.minimum(forward, backward)
        near = lane_overlaps(masks, masks)
        rows.append({'frame': frame, 'clip': row['clip'], 'lighting': lighting,
                     'features': np.asarray(descriptors).reshape(-1, len(FUSION_FEATURES)),
                     'lines': all_lines, 'hits': coverage >= MIN_OVERLAP, 'match_coverage': coverage,
                     'suppression': (near >= .65) & (near.T >= .65),
                     'baseline': match_counts(lane_matches(pool_by_source['original'], row['reference']))})
    return rows, [digest(path) for path in source_paths]


def learn(train):
    groups = sorted({row['clip'] for row in train})
    trials = []
    for penalty in (.03, .15, .50):
        folds = {clip: fit([row for row in train if row['clip'] != clip], penalty, len(FUSION_FEATURES)) for clip in groups}
        probabilities_by_frame = [probabilities(row, folds[row['clip']]) for row in train]
        for threshold in (.35, .45, .55, .65, .75, .85):
            tally, _ = measure(train, probabilities_by_frame, threshold)
            trials.append({'penalty': penalty, 'threshold': threshold, 'metrics': tally})
    selected = max(trials, key=criterion)
    return fit(train, selected['penalty'], len(FUSION_FEATURES)), selected, trials


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    output = args.output.resolve()
    if output.parent != REPORTS or output.exists():
        parser.error('Use a new output under road_training')
    cv2.setNumThreads(2)
    data = ROOT/'data/processed'
    train, train_hashes = proposals(data/'lane_style_blind_1210', REPORTS, 'lane_adapted_new_clips_1210',
                                   'lane_road_context_style_1210', 'lane_semantic_local_appearance_style_1210')
    test, test_hashes = proposals(data/'lane_crosscamera_blind_1210', REPORTS, 'lane_adapted_crosscamera_1210',
                                 'lane_road_context_crosscamera_1210', 'lane_semantic_local_appearance_crosscamera_1210')
    if {row['clip'] for row in train} & {row['clip'] for row in test}:
        raise ValueError('Ranker training and comparison share a clip')
    train_hashes = dict(zip(SOURCES, train_hashes, strict=True))
    test_hashes = dict(zip(SOURCES, test_hashes, strict=True))
    ranker, selected, trials = learn(train)
    observed, frames = measure(test, [probabilities(row, ranker) for row in test], selected['threshold'], include_frames=True)
    baseline = {lighting: Counter(tp=0, fp=0, fn=0) for lighting in observed}
    oracle = {lighting: Counter(tp=0, fp=0, fn=0) for lighting in observed}
    for row in test:
        baseline[row['lighting']].update(row['baseline'])
        cover = match_counts(row['hits'])
        oracle[row['lighting']].update(tp=cover['tp'], fn=cover['fn'])
    with TemporaryDirectory(dir=REPORTS) as temp:
        stage = Path(temp)/output.name
        stage.mkdir()
        summary = {'fixed_camera': {name: metrics(value) for name, value in baseline.items()},
                   'candidate_ceiling': {name: metrics(value) for name, value in oracle.items()},
                   'reranked': observed}
        (stage/'report.json').write_text(dump({'training_predictions_sha256': train_hashes,
                                              'diagnostic_predictions_sha256': test_hashes, 'features': FUSION_FEATURES,
                                              'scope': 'Groups previously used for diagnosis. The 13 training frames '
                                                       'were unused to fit either base model.',
                                              'selected': selected, 'trials': trials, 'weights': [value.tolist() for value in ranker],
                                              'summary': summary, 'frames': frames}))
        stage.rename(output)
    print(dump(summary), end='')


if __name__ == '__main__':
    main()
