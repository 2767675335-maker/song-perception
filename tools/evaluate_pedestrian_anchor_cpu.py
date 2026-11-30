#!/usr/bin/env python3
"""Compare the two pedestrian anchor thresholds with a shared frozen PointPillars backbone."""
import argparse
from copy import deepcopy
import json
from pathlib import Path
from unittest.mock import patch

from easydict import EasyDict
import numba
import numpy as np
import torch

from run_pedestrian_anchor_pilot import (CHECKPOINT, CLASSES, DATA, LEARNING_RATE,
                                         MATCHED_THRESHOLDS, OUT, PREDICTIONS, SEED,
                                         as_batch, config_data, frame_id, load_split, nms_cpu, sha256)
from evaluate_three_class_holdout import evaluate
from evaluate_pedestrian_refinement import camera_boxes, functions, overlaps, summary


TRAIN_POSITIVES = 96
TRAIN_BACKGROUNDS = 32
SCORE_CUTOFF = .30


def backbone(model, batch):
    with torch.no_grad():
        for module in model.module_list[:-1]:
            batch = module(batch)
    return batch


def train(model, heads, dataset, indexes):
    optimizers = [torch.optim.AdamW(head.parameters(), lr=LEARNING_RATE) for head in heads]
    for head in heads:
        head.train()
    histories = [[] for _ in heads]
    for step, index in enumerate(indexes, 1):
        features = backbone(model, as_batch(dataset, index, training=True))
        for head, optimizer, losses in zip(heads, optimizers, histories, strict=True):
            optimizer.zero_grad(set_to_none=True)
            head(dict(features))
            loss, _ = head.get_loss()
            loss.backward()
            optimizer.step()
            losses.append(float(loss.detach()))
        if step == 1 or step % 16 == 0:
            print(f'[train] {step}/{len(indexes)}', flush=True)
    return histories


def predict(model, heads, dataset, split):
    from pcdet.ops.iou3d_nms import iou3d_nms_utils

    for head in heads:
        head.eval()
    predictions = [[] for _ in heads]
    with patch.object(iou3d_nms_utils, 'nms_gpu', nms_cpu), torch.inference_mode():
        for index in range(len(dataset)):
            features = backbone(model, as_batch(dataset, index, training=False))
            for head, rows in zip(heads, predictions, strict=True):
                batch = head(dict(features))
                found, _ = model.post_processing(batch)
                rows.extend(dataset.generate_prediction_dicts(batch, found, CLASSES))
            if index == 0 or (index+1) % 100 == 0 or index+1 == len(dataset):
                print(f'[{split}] {index+1}/{len(dataset)}', flush=True)
    return predictions


def counts_by_class(infos, predictions):
    evaluator = functions()
    for label in ('image_box_overlap', 'compute_statistics_jit'):
        evaluator[label] = numba.njit(evaluator[label])
    counts = np.zeros((len(CLASSES), 3), dtype=int)
    for info, row in zip(infos, predictions, strict=True):
        truth = camera_boxes(info['annos'])
        detection = camera_boxes(row)
        matrix = overlaps(detection, truth)
        truth_data = np.column_stack((truth['bbox'], truth['alpha']))
        detection_data = np.column_stack((detection['bbox'], detection['alpha'], detection['score']))
        for category in range(len(CLASSES)):
            _, truth_flags, detection_flags, ignored = evaluator['clean_data'](truth, detection, category, 1)
            values = evaluator['compute_statistics_jit'](
                matrix, truth_data, detection_data, np.asarray(truth_flags), np.asarray(detection_flags),
                np.asarray(ignored).reshape(-1, 4), 2, .7 if category == 0 else .5, SCORE_CUTOFF, True)
            counts[category] += values[:3]
    return {category: summary(count) for category, count in zip(CLASSES, counts, strict=True)}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--threads', type=int, default=4)
    args = parser.parse_args()
    output = args.output.resolve()
    if OUT not in output.parents or output.exists() or args.threads < 1:
        parser.error('Use a new output file under Song/outputs/three_class and a positive thread count')
    from pcdet.config import merge_new_config
    from pcdet.datasets.kitti.kitti_dataset import KittiDataset
    from pcdet.models import build_network
    from pcdet.utils.common_utils import create_logger

    np.random.seed(SEED)
    torch.manual_seed(SEED)
    torch.set_num_threads(args.threads)
    config = merge_new_config(EasyDict(), config_data())
    if config.MODEL.NAME != 'PointPillar' or config.MODEL.DENSE_HEAD.NAME != 'AnchorHeadSingle':
        raise ValueError('The shared backbone experiment requires the PointPillars single dense head')
    train_set = KittiDataset(config.DATA_CONFIG, CLASSES, training=True, root_path=DATA)
    rng = np.random.default_rng(SEED)
    has_pedestrian = np.array(['Pedestrian' in row['annos']['name'] for row in train_set.kitti_infos])
    indexes = np.r_[rng.choice(np.flatnonzero(has_pedestrian), TRAIN_POSITIVES, replace=False),
                    rng.choice(np.flatnonzero(~has_pedestrian), TRAIN_BACKGROUNDS, replace=False)]
    rng.shuffle(indexes)
    train_ids = [frame_id(train_set.kitti_infos[index]) for index in indexes]
    with patch.object(torch.Tensor, 'cuda', lambda tensor: tensor):
        model = build_network(config.MODEL, num_class=len(CLASSES), dataset=train_set)
    model.load_params_from_file(str(CHECKPOINT), create_logger(), to_cpu=True)
    model.eval()
    heads = [deepcopy(model.dense_head) for _ in MATCHED_THRESHOLDS]
    for head, threshold in zip(heads, MATCHED_THRESHOLDS, strict=True):
        head.target_assigner.matched_thresholds['Pedestrian'] = threshold
        head.predict_boxes_when_training = False
    losses = train(model, heads, train_set, indexes)
    if not np.isfinite(losses).all():
        raise ValueError('Non-finite training loss')
    sources = {'val': PREDICTIONS, 'holdout': OUT/'holdout_epoch80/result.pkl'}
    result = {'device': 'cpu', 'seed': SEED, 'training': 'freeze PillarVFE, scatter and BEV backbone',
              'train_ids': train_ids, 'checkpoint_sha256': sha256(CHECKPOINT),
              'score_cutoff': SCORE_CUTOFF, 'learning_rate': LEARNING_RATE,
              'runs': [{'training_anchor_iou': threshold, 'losses': history} for threshold, history in
                       zip(MATCHED_THRESHOLDS, losses, strict=True)],
              'evaluation': {}}
    for split in ('val', 'holdout'):
        options = deepcopy(config.DATA_CONFIG)
        options.DATA_SPLIT.test = split
        options.INFO_PATH.test = [f'kitti_infos_{split}.pkl']
        dataset = KittiDataset(options, CLASSES, training=False, root_path=DATA)
        infos, original, ids, source_hash = load_split(split, sources[split])
        if set(train_ids).intersection(ids) or list(dataset.sample_id_list) != ids:
            raise ValueError(f'Unexpected {split} frames')
        records = []
        trained = predict(model, heads, dataset, split)
        for name, rows in zip(('epoch80', 'anchor50', 'anchor45'), (original, *trained), strict=True):
            if [row['frame_id'] for row in rows] != ids:
                raise ValueError(f'Unaligned {split} predictions for {name}')
            metrics = evaluate(infos, rows, np.ones(3), {})
            records.append({'name': name, 'ap_r40': metrics, 'counts_at_score_030': counts_by_class(infos, rows)})
            print(f'[{split}] {name}: '
                  f'Pedestrian {metrics["Pedestrian"]["3d_ap_r40"]["original"]:.2f}', flush=True)
        result['evaluation'][split] = {'frames': len(ids), 'initial_predictions_sha256': source_hash,
                                       'records': records}
        progress_file = output.with_suffix('.partial')
        progress_file.write_text(json.dumps(result, indent=2, allow_nan=False)+'\n')
    progress_file.replace(output)


if __name__ == '__main__':
    main()
