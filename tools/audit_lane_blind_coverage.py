"""Audit the expanded candidate pool on newer blind-annotated road clips."""
import argparse
from collections import Counter, defaultdict
import json
from pathlib import Path

import cv2
import torch
from ultralytics import YOLO

from audit_lane_ceiling import evaluate
from evaluate_clrernet_vehicle_mask import VEHICLES
from evaluate_lane_holdout import ROOT, digest, dump, metrics
from evaluate_lane_release import REPORTS
from prepare_pointpainting_labels import DEFAULT_SEG_WEIGHTS
from run_clrernet_cpu import WEIGHTS, load_model


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--data', type=Path, required=True)
    parser.add_argument('--baseline', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    data, baseline, output = (path.resolve() for path in (args.data, args.baseline, args.output))
    if output.parent != REPORTS or output.exists() or not data.is_relative_to(ROOT):
        parser.error('Use Song data and a new road_training output')
    manifest, labels = data/'manifest.json', data/'annotations.json'
    entries = json.loads(manifest.read_bytes())['frames']
    previous = json.loads(baseline.read_bytes())
    if (previous['manifest_sha256'] != digest(manifest) or previous['annotations_sha256'] != digest(labels)
            or previous['clrernet_sha256'] != digest(WEIGHTS)
            or previous['vehicle_mask_sha256'] != digest(DEFAULT_SEG_WEIGHTS)):
        raise ValueError('Baseline fingerprints differ')
    archived = {frame: row for group in previous['groups'].values() for frame, row in group['frames'].items()}
    additional = {frame: {name: row['predictions'][name] for name in ('segmentation_head', 'geometry')}
                  for frame, row in archived.items()}
    torch.set_num_threads(4)
    cv2.setNumThreads(2)
    model, _ = load_model()
    segmenter = YOLO(str(DEFAULT_SEG_WEIGHTS))
    vehicle_classes = [index for index, name in segmenter.names.items() if name in VEHICLES]
    audit, _ = evaluate(model, segmenter, vehicle_classes, data, entries, labels, digest(manifest),
                        expand=True, camera_views=True, extra_candidates=additional)
    by_lighting = defaultdict(lambda: defaultdict(Counter))
    for entry in entries:
        key = entry['frame']
        scores = audit['frames'][key]
        for saved, measured in (('clrernet', 'original_short_gap_snap_support_75'),
                                ('clrernet_road_focus', 'road_focus_gap8_support60')):
            if archived[key]['metrics'][saved] != scores[measured]:
                raise ValueError(f'Baseline count differs: {key} {saved}')
        for name, values in scores.items():
            by_lighting[entry['lighting']][name].update(values)
    summary = {}
    for lighting, results in by_lighting.items():
        oracle = results.pop('candidate_union_oracle')
        summary[lighting] = {'oracle': metrics({**oracle, 'fp': 0}),
                             'metrics': {name: metrics(values) for name, values in results.items()}}
    audit.update({'scope': 'Candidate union uses reference-assisted one-to-one matching and zero false positives. '
                           'These maxima describe this specific candidate pool on the reviewed road clips.',
                  'baseline_report_sha256': digest(baseline), 'groups': summary})
    output.mkdir()
    (output/'report.json').write_text(dump(audit))
    print(dump({lighting: {'oracle': group['oracle'],
                           'best_seen': max(group['metrics'].items(), key=lambda pair: pair[1]['f1'] or 0.)}
                for lighting, group in summary.items()}), end='')


if __name__ == '__main__':
    main()
