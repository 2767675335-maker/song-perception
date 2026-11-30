#!/usr/bin/env python3
"""Compare score cutoffs by range while retaining the existing pedestrian ranking."""
import argparse
from itertools import product
import json
from pathlib import Path

import cv2
import numba
import numpy as np
import torch

import evaluate_pedestrian_refinement as ranking
from evaluate_pedestrian_duplicate_geometry import check_baseline
from evaluate_pedestrian_multiresolution_ranking import MODEL


REFERENCE = (0., 0.)
THRESHOLDS = tuple(product((-.10, -.05, 0., .05, .10), repeat=2))


def prepare(split, expected, nms, evaluator, model, rule):
    infos, base, union, camera, ids, fingerprints = ranking.load_evaluation(split, nms)
    if fingerprints != expected['inputs']:
        raise ValueError(f'Inputs differ for {split}')
    dims = ranking.training_dimensions(ids)
    _, frames = ranking.evaluated_frames(infos, base, union, camera, ranking.dataset_features(union),
                                         model, dims, evaluator, (0.,))
    prepared = []
    for frame in frames[0.]:
        _, _, _, _, source, selected, _, _ = frame
        match, count = ranking.rerank(frame, rule['camera_weight'], rule['quality_weight'], 0., 0.,
                                      rule['depth_quality_shift'])
        near = source['location'][selected, 2] < 20.
        prepared.append((match, count, selected[near], selected[~near]))
    return prepared, ids, fingerprints


def operating_point(frames, offsets, cutoff, evaluator):
    compute = evaluator['compute_statistics_jit']
    totals = np.zeros(3, dtype=int)
    for match, _, near, far in frames:
        keep = match[2][:, -1] >= cutoff
        keep[near] = match[2][near, -1] >= cutoff+offsets[0]
        keep[far] = match[2][far, -1] >= cutoff+offsets[1]
        inputs = (match[0][keep], match[1], match[2][keep], match[3], match[4][keep], *match[5:])
        totals += np.asarray(compute(*inputs, 0., True)[:3])
    result = ranking.summary(totals)
    result['f1'] = 2*result['tp']/max(1, 2*result['tp']+result['fp']+result['fn'])
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    output = args.output.resolve()
    if ranking.OUT not in output.parents or output.exists():
        parser.error('Use a new output under Song/outputs/three_class')
    torch.set_num_threads(4)
    cv2.setNumThreads(1)
    path = MODEL/'depth_ranking.json'
    reference = json.loads(path.read_text())
    nms_path = ranking.SOURCE/'comparison.json'
    weights = MODEL/'refiner.pt'
    if (ranking.sha256(weights) != reference['checkpoint_sha256']
            or ranking.sha256(nms_path) != reference['nms_report_sha256']):
        raise ValueError('The published input files have changed')
    rule = reference['selected_on_validation']
    cutoff = rule['score_threshold']
    nms = json.loads(nms_path.read_text())
    model = ranking.restore(weights)
    evaluator = ranking.functions()
    for name in ('image_box_overlap', 'compute_statistics_jit'):
        evaluator[name] = numba.njit(evaluator[name])

    def evaluate(split, rules):
        key = 'validation' if split == 'val' else split
        frames, ids, inputs = prepare(split, reference[key], nms, evaluator, model, rule)
        # AP summarizes the common ranking before applying the display cutoffs.
        ranked = [(match, count) for match, count, _, _ in frames]
        ap = ranking.summarize(ranked, evaluator, cutoff)['3d_ap_r40_percent']
        metrics = {offset: {**operating_point(frames, offset, cutoff, evaluator), '3d_ap_r40_percent': ap}
                   for offset in rules}
        check_baseline(metrics[REFERENCE], reference[key]['candidate'])
        return metrics, ids, inputs

    val, val_ids, val_inputs = evaluate('val', THRESHOLDS)
    allowed = [offset for offset in THRESHOLDS if val[offset]['fp'] <= val[REFERENCE]['fp']]
    selected = max(allowed, key=lambda offset: (val[offset]['tp'], -val[offset]['fp'], -sum(map(abs, offset))))
    print(f'[validation] offsets {selected}: {val[selected]}', flush=True)
    holdout, hold_ids, hold_inputs = evaluate('holdout', tuple(dict.fromkeys((REFERENCE, selected))))
    if set(val_ids).intersection(hold_ids):
        raise ValueError('Validation and holdout contain the same frame')
    report = {'schema': 'song_pedestrian_range_operating_point_v1', 'prior_report_sha256': ranking.sha256(path),
              'difficulty': 'KITTI Moderate', 'iou_3d': .50,
              'cutoffs': {'near': cutoff+selected[0], 'far': cutoff+selected[1], 'boundary_m': 20.},
              'validation': {'frames': len(val_ids), 'inputs': val_inputs, 'baseline': val[REFERENCE],
                             'candidate': val[selected],
                             'grid': [{'near_offset': key[0], 'far_offset': key[1], **value} for key, value in val.items()]},
              'holdout': {'frames': len(hold_ids), 'inputs': hold_inputs,
                          'baseline': holdout[REFERENCE], 'candidate': holdout[selected]},
              'scope': 'Previously used drive-disjoint holdout. AP uses the shared ranking before display cutoffs.'}
    with output.open('x') as stream:
        json.dump(report, stream, indent=2, allow_nan=False)
        stream.write('\n')
    print(json.dumps(report['holdout'], indent=2), flush=True)


if __name__ == '__main__':
    main()
