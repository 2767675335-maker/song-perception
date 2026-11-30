#!/usr/bin/env python3
"""Fine-tune the pedestrian quality head for the KITTI 0.50 IoU match threshold."""
import argparse
from copy import deepcopy
from itertools import product
import json
from pathlib import Path

import cv2
import numba
import numpy as np
import torch
from torch.nn import functional as F

import evaluate_pedestrian_refinement as ranking
from evaluate_pedestrian_duplicate_geometry import check_baseline
from evaluate_pedestrian_multiresolution_ranking import MODEL, select_threshold


EPOCHS = (4, 12, 24)
BLENDS = (.25, .50, 1.)
BASE = (0, 0.)


def train(checkpoint, tensors):
    features, _, iou, _ = tensors
    target = (iou > .50).float()
    if (target == 0).all() or (target == 1).all():
        raise ValueError('Training needs both matched and unmatched proposals')
    torch.manual_seed(666)
    network, scale = deepcopy(checkpoint)
    optimizer = torch.optim.AdamW(network.parameters(), lr=.0005, weight_decay=.02)
    weights = torch.where(target.bool(), .5/target.mean(), .5/(1.-target.mean()))
    snapshots = {}
    for epoch in range(1, EPOCHS[-1]+1):
        network.train()
        for indexes in torch.randperm(len(target)).split(192):
            scores = network(features[indexes])[:, 6]
            loss = F.binary_cross_entropy_with_logits(scores, target[indexes], weight=weights[indexes])
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            optimizer.step()
        if epoch in EPOCHS:
            snapshots[epoch] = (deepcopy(network).eval(), scale)
            print(f'[training] epoch {epoch}/{EPOCHS[-1]}', flush=True)
    return snapshots


def evaluate(split, rule, reference, nms, baseline_model, alternatives, evaluator, policies, threshold=None):
    infos, base, union, camera, ids, hashes = ranking.load_evaluation(split, nms)
    if hashes != reference['inputs']:
        raise ValueError(f'Inputs changed for {split}')
    descriptors = ranking.dataset_features(union)
    dims = ranking.training_dimensions(ids)
    _, frames = ranking.evaluated_frames(infos, base, union, camera, descriptors,
                                         baseline_model, dims, evaluator, (0.,))
    prepared = frames[0.]
    quality = {epoch: [] for epoch in alternatives}
    for (_, _, original, _, row, selected, _, _), features, image in zip(prepared, descriptors, camera, strict=True):
        for epoch, model in alternatives.items():
            if len(selected):
                values = original.copy()
                _, values[selected] = ranking.predict_frame(model, features, row, image)
            else:
                values = original
            quality[epoch].append(values)

    results = {}
    for epoch, blend in policies:
        ranked = []
        for i, frame in enumerate(prepared):
            if epoch:
                values = (1.-blend)*frame[2] + blend*quality[epoch][i]
                frame = (*frame[:2], values, *frame[3:])
            ranked.append(ranking.rerank(frame, rule['camera_weight'], rule['quality_weight'], 0., 0.,
                                         rule['depth_quality_shift']))
        cutoff = rule['score_threshold'] if epoch == 0 else threshold
        if cutoff is None:
            cutoff = select_threshold(ranked, evaluator, reference['candidate'])
        results[(epoch, blend)] = {'threshold': cutoff, **ranking.summarize(ranked, evaluator, cutoff)}
        print(f'[{split}] epoch={epoch} blend={blend} AP_R40={results[(epoch, blend)]["3d_ap_r40_percent"]:.2f}', flush=True)
    check_baseline(results[BASE], reference['candidate'])
    return results, ids, hashes


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    output = args.output.resolve()
    if ranking.OUT not in output.parents or output.exists():
        parser.error('Use a new output file under Song/outputs/three_class')
    torch.set_num_threads(4)
    cv2.setNumThreads(1)
    prior = MODEL/'depth_ranking.json'
    reference = json.loads(prior.read_text())
    nms_path = ranking.SOURCE/'comparison.json'
    weight_path = MODEL/'refiner.pt'
    if (ranking.sha256(weight_path) != reference['checkpoint_sha256']
            or ranking.sha256(nms_path) != reference['nms_report_sha256']):
        raise ValueError('The published input files have changed')
    proposal_path = MODEL.parent/'train_proposals.pkl'
    camera_path = MODEL.parent/'train_camera.json'
    training = ranking.prepare_training(proposal_path, camera_path, score_adjusted_boxes=True)
    original = ranking.restore(weight_path)
    models = train(original, training)
    rule = reference['selected_on_validation']
    nms = json.loads(nms_path.read_text())
    evaluator = ranking.functions()
    for name in ('image_box_overlap', 'compute_statistics_jit'):
        evaluator[name] = numba.njit(evaluator[name])
    policies = (BASE, *product(EPOCHS, BLENDS))
    val, val_ids, val_inputs = evaluate('val', rule, reference['validation'], nms, original, models, evaluator, policies)
    best = max(policies[1:], key=lambda key: (val[key]['3d_ap_r40_percent'], val[key]['f1']))
    hold, hold_ids, hold_inputs = evaluate('holdout', rule, reference['holdout'], nms, original,
                                          {best[0]: models[best[0]]}, evaluator, (BASE, best), val[best]['threshold'])
    if set(val_ids).intersection(hold_ids):
        raise ValueError('Validation and holdout contain the same frame')
    checkpoint_path = output.with_suffix('.pt')
    if hold[best]['3d_ap_r40_percent'] > hold[BASE]['3d_ap_r40_percent']:
        network, scale = models[best[0]]
        torch.save({'schema': 'song_pedestrian_refiner_v1', 'weights': network.state_dict(),
                    'channels': network.mean.numel(), 'residual_scale': scale, 'seed': 666, 'epochs': best[0]},
                   checkpoint_path)
    report = {'schema': 'song_pedestrian_quality_classifier_v1', 'prior_report_sha256': ranking.sha256(prior),
              'difficulty': 'KITTI Moderate', 'iou_3d': .50, 'seed': 666,
              'training_candidates': len(training[0]), 'training_matches': int((training[2] > .50).sum()),
              'training_proposals_sha256': ranking.sha256(proposal_path),
              'training_camera_sha256': ranking.sha256(camera_path),
              'selected_checkpoint_sha256': ranking.sha256(checkpoint_path) if checkpoint_path.is_file() else None,
              'selected_rule': {'epochs': best[0], 'blend': best[1]},
              'validation': {'frames': len(val_ids), 'inputs': val_inputs, 'baseline': val[BASE],
                             'candidate': val[best],
                             'grid': [{'epochs': epoch, 'blend': blend, **metrics} for (epoch, blend), metrics in val.items()]},
              'holdout': {'frames': len(hold_ids), 'inputs': hold_inputs, 'baseline': hold[BASE], 'candidate': hold[best]},
              'scope': 'Previously used drive-disjoint holdout. No geometry regression during scoring.'}
    with output.open('x') as stream:
        json.dump(report, stream, indent=2, allow_nan=False)
        stream.write('\n')
    print(json.dumps(report['holdout'], indent=2), flush=True)


if __name__ == '__main__':
    main()
