"""Test whether precise CULane SCNN segments improve cached CLRerNet output."""
from collections import Counter, defaultdict
import json

import cv2
import numpy as np

from evaluate_lane_ground_motion import union
from evaluate_lane_holdout import ROOT, counts, digest, dump, lane_overlaps, metrics, rasterize
from evaluate_lane_release import REPORTS
from train_visible_lane_segments import read_road_group


DATASETS = {
    'lane_style_blind_1210': 'lane_focus_development_1211',
    'lane_day_kitti_reserve_1211': 'lane_day_kitti_eval_1211',
    'lane_day_kitti_six_drives_1211': 'lane_day_kitti_six_drives_1211',
    'lane_night_queue_1211': 'lane_night_queue_eval_1211',
    'lane_crosscamera_blind_1210': 'lane_focus_crosscamera_1211',
}
METHODS = ('clrernet', 'scnn', 'add_scnn', 'scnn_with_confirmed_clrernet')
OUTPUT = REPORTS / 'lane_scnn_agreement_1211.json'


def compare(dataset_name, detector_name, scnn):
    dataset = ROOT / 'data/processed' / dataset_name
    detector_path = REPORTS / detector_name / 'report.json'
    detector = json.loads(detector_path.read_bytes())
    for key in ('manifest', 'annotations'):
        fingerprint = digest(dataset / f'{key}.json')
        if any(report[f'{key}_sha256'] != fingerprint for report in (detector, scnn)):
            raise ValueError(f'Mismatched {key} for {dataset_name}')
    totals = defaultdict(lambda: defaultdict(Counter))
    frames = {}
    for row in read_road_group(dataset):
        light, frame = row['lighting'], row['frame']
        if light not in ('day', 'night'):
            continue
        raw = detector['groups'][light]['frames'][frame]['predictions']['clrernet']
        precise = scnn['frames'][frame]['predictions']['fixed_paint']
        low_recall = rasterize(line['points'] for line in precise)
        raw_masks = [(line, masks[0]) for line in raw if (masks := rasterize([line['points']]))]
        raw = [line for line, _ in raw_masks]
        overlaps = lane_overlaps([mask for _, mask in raw_masks], low_recall)
        confirmed = [line for line, match in zip(raw, (overlaps >= .35).any(axis=1), strict=True) if match]
        # Confirmed longer CLRerNet fragments precede similar SCNN segments in the union.
        variants = dict(zip(METHODS, (raw, precise, union(raw, precise), union(confirmed, precise)), strict=True))
        scored = {name: counts(rasterize(line['points'] for line in lines), row['reference'])
                  for name, lines in variants.items()}
        for name, score in scored.items():
            totals[light][name].update(score)
        frames[frame] = {'lighting': light, 'counts': scored}
    return {'detector_report_sha256': digest(detector_path),
            'metrics': {light: {name: metrics(score) for name, score in methods.items()}
                        for light, methods in totals.items()}, 'frames': frames}


def main():
    cv2.setNumThreads(2)
    sources = [REPORTS / group / 'report.json' for group in ('lane_scnn_dense_cpu_1211', 'lane_scnn_six_drives_1211')]
    first, second = [json.loads(source.read_bytes()) for source in sources]
    for name in ('weights_sha256', 'vehicle_sha256'):
        if first[name] != second[name]:
            raise ValueError(f'Different SCNN {name}')
    scnn = first['datasets'] | second['datasets']
    results = {data: compare(data, report, scnn[data]) for data, report in DATASETS.items()}
    development = results['lane_style_blind_1210']['metrics']

    def rank(name):
        scores = [development[light][name]['f1'] for light in ('day', 'night')]
        return min(scores), sum(scores)

    selected = max(METHODS, key=rank)
    report = {'scope': 'Fixed SCNN and CLRerNet outputs on previously reviewed lighting groups.',
              'scnn_reports_sha256': [digest(source) for source in sources],
              'selected_on_development': selected, 'results': results}
    with OUTPUT.open('x') as stream:
        stream.write(dump(report))
    print(dump({'selected': selected, 'results': {group: value['metrics']
                                                  for group, value in results.items()}}), end='')


if __name__ == '__main__':
    main()
