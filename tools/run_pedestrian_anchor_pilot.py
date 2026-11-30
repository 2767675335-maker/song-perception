#!/usr/bin/env python3
"""Run a matched CPU screening experiment for pedestrian anchor assignment."""
import argparse
from copy import deepcopy
import json
from pathlib import Path
import sys
from unittest.mock import patch

from easydict import EasyDict
import numpy as np
import torch

from evaluate_pedestrian_refinement import OUT, PREDICTIONS, sha256
from evaluate_three_class_holdout import evaluate, load_split
from run_three_class_holdout import nms_cpu

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT/'scripts'))
from train_pedestrian_length import CHECKPOINT, CLASSES, DATA, LEARNING_RATE, config_data


SEED = 666
TRAIN_FRAMES = 48
VALIDATION_FRAMES = 80
MATCHED_THRESHOLDS = (.50, .45)


def as_batch(dataset, index, training):
    batch = dataset.collate_batch([dataset[int(index)]])
    keys = ['voxels', 'voxel_coords', 'voxel_num_points', 'image_shape']
    if training:
        keys.append('gt_boxes')
    else:
        batch.pop('gt_boxes', None)
    for key in keys:
        dtype = torch.int32 if key == 'image_shape' else torch.float32
        batch[key] = torch.as_tensor(batch[key], dtype=dtype)
    return batch


def train(model, dataset, indexes, threshold):
    optimizer = torch.optim.AdamW(model.parameters(), lr=LEARNING_RATE)
    losses = []
    model.train()
    for step, index in enumerate(indexes, 1):
        batch = as_batch(dataset, index, training=True)
        optimizer.zero_grad(set_to_none=True)
        output, _, _ = model(batch)
        loss = output['loss']
        loss.backward()
        optimizer.step()
        losses.append(float(loss.detach()))
        if step == 1 or step % 12 == 0:
            print(f'[train] IoU {threshold:.2f} {step}/{len(indexes)}', flush=True)
    return losses


def predict(model, dataset, indexes):
    from pcdet.ops.iou3d_nms import iou3d_nms_utils

    model.eval()
    result = []
    with patch.object(iou3d_nms_utils, 'nms_gpu', nms_cpu), torch.inference_mode():
        for step, index in enumerate(indexes, 1):
            batch = as_batch(dataset, index, training=False)
            rows, _ = model(batch)
            result.extend(dataset.generate_prediction_dicts(batch, rows, CLASSES))
            if step % 20 == 0:
                print(f'[validation] {step}/{len(indexes)}', flush=True)
    return result


def frame_id(info):
    return info['point_cloud']['lidar_idx']


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    output = args.output.resolve()
    if OUT not in output.parents or output.exists():
        parser.error('Use a new comparison file under Song/outputs/three_class')
    from pcdet.config import merge_new_config
    from pcdet.datasets.kitti.kitti_dataset import KittiDataset
    from pcdet.models import build_network
    from pcdet.utils.common_utils import create_logger

    torch.set_num_threads(4)
    cfg = merge_new_config(EasyDict(), config_data())
    train_set = KittiDataset(cfg.DATA_CONFIG, CLASSES, training=True, root_path=DATA)
    validation_set = KittiDataset(cfg.DATA_CONFIG, CLASSES, training=False, root_path=DATA)
    rng = np.random.default_rng(SEED)
    pedestrian_frames = [i for i, row in enumerate(train_set.kitti_infos) if 'Pedestrian' in row['annos']['name']]
    train_indexes = rng.choice(pedestrian_frames, TRAIN_FRAMES, replace=False)
    validation_indexes = np.linspace(0, len(validation_set)-1, VALIDATION_FRAMES, dtype=int)
    train_ids = [frame_id(train_set.kitti_infos[i]) for i in train_indexes]
    validation_infos = [validation_set.kitti_infos[i] for i in validation_indexes]
    validation_ids = [frame_id(info) for info in validation_infos]
    if set(train_ids).intersection(validation_ids):
        raise ValueError('Training and validation overlap')
    _, original, stored_ids, initial_hash = load_split('val', PREDICTIONS)
    original_by_id = dict(zip(stored_ids, original, strict=True))
    initial = evaluate(validation_infos, [original_by_id[i] for i in validation_ids], np.ones(3), {})
    runs = []
    for threshold in MATCHED_THRESHOLDS:
        run_model = deepcopy(cfg.MODEL)
        pedestrian = next(row for row in run_model.DENSE_HEAD.ANCHOR_GENERATOR_CONFIG if row['class_name'] == 'Pedestrian')
        pedestrian['matched_threshold'] = threshold
        np.random.seed(SEED)
        torch.manual_seed(SEED)
        fresh_dataset = KittiDataset(cfg.DATA_CONFIG, CLASSES, training=True, root_path=DATA)
        with patch.object(torch.Tensor, 'cuda', lambda tensor: tensor):
            model = build_network(run_model, num_class=len(CLASSES), dataset=fresh_dataset)
        model.load_params_from_file(str(CHECKPOINT), create_logger(), to_cpu=True)
        losses = train(model, fresh_dataset, train_indexes, threshold)
        predictions = predict(model, validation_set, validation_indexes)
        if validation_ids != [row['frame_id'] for row in predictions] or not np.isfinite(losses).all():
            raise ValueError('Invalid pilot predictions or training loss')
        metrics = evaluate(validation_infos, predictions, np.ones(3), {})
        runs.append({'pedestrian_matched_threshold': threshold, 'metrics_percent': metrics, 'losses': losses})
        print(f'[metrics] IoU {threshold:.2f}: {metrics}', flush=True)
    result = {'method': 'Match more pedestrian anchors by lowering only the positive training IoU threshold.',
              'seed': SEED, 'device': 'cpu', 'optimizer': 'AdamW', 'learning_rate': LEARNING_RATE,
              'train_ids': train_ids, 'validation_ids': validation_ids, 'runs': runs,
              'checkpoint_sha256': sha256(CHECKPOINT), 'initial_predictions_sha256': initial_hash,
              'initial_metrics_percent': initial,
              'scope': 'Short matched training comparison on a fixed validation subset.'}
    with output.open('x') as stream:
        json.dump(result, stream, indent=2, allow_nan=False)
        stream.write('\n')


if __name__ == '__main__':
    main()
