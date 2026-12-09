#!/usr/bin/env python3
"""Fit and evaluate a length residual for PointPillars using frozen detector features."""
import argparse
import hashlib
import json
from pathlib import Path
import pickle
from unittest.mock import patch
from contextlib import nullcontext
import os

import numpy as np
import torch

from analyze_three_class_pedestrians import PREDICTIONS
from evaluate_three_class_holdout import evaluate, load_split
from run_three_class_holdout import CHECKPOINT, CLASSES, DATA, MODEL_CONFIG, ROOT, nms_cpu


STRENGTHS = (.25, .5, 1.)
SEED = 666
RIDGE = .1
MAX_CORRECTION = np.log(1.5)


def setup(checkpoint=CHECKPOINT, splits=('train', 'val', 'holdout'), model_config=MODEL_CONFIG, device='cpu'):
    from easydict import EasyDict
    from pcdet.config import cfg_from_yaml_file
    from pcdet.datasets.kitti.kitti_dataset import KittiDataset
    from pcdet.models import build_network
    from pcdet.utils.common_utils import create_logger

    model_config = model_config.resolve()
    previous_directory = Path.cwd()
    try:
        os.chdir(ROOT/'external/OpenPCDet/tools')
        cfg = cfg_from_yaml_file(str(model_config), EasyDict())
    finally:
        os.chdir(previous_directory)
    if cfg.CLASS_NAMES != CLASSES or cfg.MODEL.DENSE_HEAD.TARGET_ASSIGNER_CONFIG.MATCH_HEIGHT:
        raise ValueError('Expected the three-class PointPillars configuration with BEV anchor matching')
    datasets = {}
    for split in splits:
        cfg.DATA_CONFIG.DATA_SPLIT.test = split
        cfg.DATA_CONFIG.INFO_PATH.test = [f'kitti_infos_{split}.pkl']
        datasets[split] = KittiDataset(cfg.DATA_CONFIG, CLASSES, training=False, root_path=DATA)
        ids = [row['point_cloud']['lidar_idx'] for row in datasets[split].kitti_infos]
        if ids != datasets[split].sample_id_list or len(ids) != len(set(ids)):
            raise ValueError(f'Inconsistent {split} frame list')
    construction = patch.object(torch.Tensor, 'cuda', lambda tensor: tensor) if device == 'cpu' else nullcontext()
    with construction:
        model = build_network(cfg.MODEL, num_class=len(CLASSES), dataset=next(iter(datasets.values())))
    model.load_params_from_file(str(checkpoint), logger=create_logger(), to_cpu=True)
    return model.to(device).eval().requires_grad_(False), datasets


def features(model, dataset, index):
    batch = dataset.collate_batch([dataset[index]])
    device = next(model.parameters()).device
    for key in ('voxels', 'voxel_coords', 'voxel_num_points', 'gt_boxes', 'image_shape'):
        if key in batch:
            dtype = torch.int32 if key == 'image_shape' else torch.float32
            batch[key] = torch.as_tensor(batch[key], dtype=dtype, device=device)
    for module in model.module_list:
        batch = module(batch)
    flat = batch['spatial_features_2d'][0].permute(1, 2, 0).reshape(-1, model.dense_head.conv_box.in_channels)
    return batch, flat


def design_matrix(flat, anchors, count, slots):
    positions = torch.div(anchors, count, rounding_mode='floor')
    orientation = anchors.remainder(count)[:, None] == torch.tensor(slots)[None, :]
    return torch.cat((flat[positions], orientation), dim=1).numpy().astype(np.float64)


def fit(model, dataset, train_count, slots):
    head = model.dense_head
    count = head.num_anchors_per_location
    pedestrian_id = CLASSES.index('Pedestrian') + 1
    eligible = [index for index, info in enumerate(dataset.kitti_infos)
                if 'Pedestrian' in info['annos']['name']]
    indexes = sorted(np.random.default_rng(SEED).choice(eligible, min(train_count, len(eligible)), replace=False))
    frames, matrices, residuals, sample_weights = [], [], [], []
    for index, item in enumerate(indexes, 1):
        batch, flat = features(model, dataset, item)
        assigned = head.assign_targets(batch['gt_boxes'])
        positives = torch.where(assigned['box_cls_labels'][0] == pedestrian_id)[0]
        if len(positives):
            if not torch.isin(positives.remainder(count), torch.tensor(slots)).all():
                raise ValueError('Pedestrian labels were assigned to unexpected anchor slots')
            targets = assigned['box_reg_targets'][0, positives, 3]
            original = head.forward_ret_dict['box_preds'].reshape(-1, head.box_coder.code_size)[positives, 3]
            matrices.append(design_matrix(flat, positives, count, slots))
            residuals.append((targets-original).numpy())
            sample_weights.append(np.full(len(positives), 1./len(positives)))
            frames.append(dataset.sample_id_list[item])
        if index == 1 or index % 25 == 0 or index == len(indexes):
            print(f'[fit] {index}/{len(indexes)}', flush=True)
    if not frames:
        raise ValueError('No pedestrian anchors selected')
    design, residual = np.concatenate(matrices), np.concatenate(residuals)
    weights = np.concatenate(sample_weights)
    features_count = design.shape[1] - len(slots)
    scale = np.ones(design.shape[1])
    scale[:features_count] = np.sqrt(np.average(design[:, :features_count]**2, weights=weights, axis=0)).clip(.05)
    normalized = design / scale
    regularizer = np.eye(design.shape[1]) * RIDGE
    regularizer[features_count:, features_count:] = 0
    weighted = normalized.T * (weights / weights.sum())
    solution = np.linalg.solve(weighted @ normalized + regularizer, weighted @ residual) / scale
    return solution, frames, len(residual)


def score(model, dataset, indexes, strengths, coefficients, slots):
    from pcdet.ops.iou3d_nms import iou3d_nms_utils

    count = model.dense_head.num_anchors_per_location
    pedestrian = CLASSES.index('Pedestrian')
    results = {strength: [] for strength in strengths}
    with patch.object(iou3d_nms_utils, 'nms_gpu', nms_cpu):
        for index, item in enumerate(indexes, 1):
            batch, flat = features(model, dataset, item)
            batch.pop('gt_boxes', None)
            logits, classes = batch['batch_cls_preds'][0].max(dim=1)
            potential = (classes == pedestrian) & (logits.sigmoid() >= model.model_cfg.POST_PROCESSING.SCORE_THRESH)
            candidates = torch.where(potential)[0]
            candidates = candidates[torch.isin(candidates.remainder(count), torch.tensor(slots))]
            original = batch['batch_box_preds']
            correction = design_matrix(flat, candidates, count, slots) @ coefficients
            correction = torch.as_tensor(correction.clip(-MAX_CORRECTION, MAX_CORRECTION), dtype=original.dtype)
            for strength in strengths:
                current = original
                if strength and len(candidates):
                    current = original.clone()
                    current[0, candidates, 3] *= torch.exp(correction*strength)
                batch['batch_box_preds'] = current
                predictions, _ = model.post_processing(batch)
                results[strength].extend(dataset.generate_prediction_dicts(batch, predictions, CLASSES))
            if index == 1 or index % 50 == 0 or index == len(indexes):
                print(f'[inference] {index}/{len(indexes)}', flush=True)
    return results


def compare(infos, predictions, original, check_fields):
    for expected, actual in zip(original, check_fields, strict=True):
        if expected['frame_id'] != actual['frame_id']:
            raise ValueError('CPU baseline frame IDs differ')
        np.testing.assert_array_equal(expected['name'], actual['name'])
        np.testing.assert_allclose(expected['boxes_lidar'], actual['boxes_lidar'], atol=.002, rtol=0.)
        np.testing.assert_allclose(expected['score'], actual['score'], atol=.0002, rtol=0.)
    return {str(strength): evaluate(infos, rows, np.ones(3), {}) for strength, rows in predictions.items()}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--train-count', type=int, default=128)
    parser.add_argument('--val-count', type=int, default=160)
    parser.add_argument('--holdout-count', type=int, default=986)
    args = parser.parse_args()
    if args.output.exists() or min(args.train_count, args.val_count, args.holdout_count) < 1:
        parser.error('Specify a new output path and positive frame counts')
    torch.set_num_threads(4)
    model, datasets = setup()
    anchor_configs = model.model_cfg.DENSE_HEAD.ANCHOR_GENERATOR_CONFIG
    class_index = [cfg.class_name for cfg in anchor_configs].index('Pedestrian')
    anchor_counts = [len(cfg.anchor_sizes)*len(cfg.anchor_rotations)*len(cfg.anchor_bottom_heights) for cfg in anchor_configs]
    first_slot = sum(anchor_counts[:class_index])
    slots = list(range(first_slot, first_slot+anchor_counts[class_index]))
    with torch.inference_mode():
        coefficients, train_frames, matched = fit(model, datasets['train'], args.train_count, slots)
        args.output.mkdir()
        (args.output/'fit.json').write_text(json.dumps({
            'checkpoint_sha256': hashlib.sha256(CHECKPOINT.read_bytes()).hexdigest(), 'seed': SEED,
            'train_frames': train_frames, 'matched_anchors': matched, 'ridge': RIDGE, 'slots': slots,
            'log_length_clip': float(MAX_CORRECTION), 'coefficients': coefficients.tolist(),
        }, indent=2)+'\n')
        val = datasets['val']
        val_ids = np.linspace(0, len(val)-1, min(args.val_count, len(val)), dtype=int)
        val_predictions = score(model, val, val_ids, (0., *STRENGTHS), coefficients, slots)
        _, saved_val, _, val_hash = load_split('val', PREDICTIONS)
        # Compare the CPU run against the GPU result on the same evenly spaced
        # parity sample already used to validate the CPU runner.
        sampled = set(np.linspace(0, len(val)-1, 12, dtype=int))
        val_pairs = [(saved_val[item], prediction) for item, prediction in zip(val_ids, val_predictions[0.])
                     if item in sampled]
        metrics = compare([val.kitti_infos[i] for i in val_ids], val_predictions,
                          [pair[0] for pair in val_pairs], [pair[1] for pair in val_pairs])
        selected = max(STRENGTHS, key=lambda s: metrics[str(s)]['Pedestrian']['3d_ap_r40']['original'])
        (args.output/'val.json').write_text(json.dumps({
            'frame_ids': [val.sample_id_list[i] for i in val_ids], 'saved_baseline_sha256': val_hash,
            'selection_metric': 'Pedestrian Moderate 3D AP_R40 among tested correction strengths',
            'selected_strength': selected, 'metrics_percent': metrics,
        }, indent=2)+'\n')
        print(f'[selection] {selected}', flush=True)

        holdout = datasets['holdout']
        holdout_ids = np.linspace(0, len(holdout)-1, min(args.holdout_count, len(holdout)), dtype=int)
        _, saved_holdout, _, holdout_hash = load_split('holdout', ROOT/'outputs/three_class/holdout_epoch80/result.pkl')
        predictions = score(model, holdout, holdout_ids, (0., selected), coefficients, slots)
        metrics = compare([holdout.kitti_infos[i] for i in holdout_ids], predictions,
                          [saved_holdout[i] for i in holdout_ids], predictions[0.])
        report = {'frame_ids': [holdout.sample_id_list[i] for i in holdout_ids],
                  'saved_baseline_sha256': holdout_hash, 'selected_strength': selected, 'metrics_percent': metrics}
        (args.output/'holdout.json').write_text(json.dumps(report, indent=2)+'\n')
        with (args.output/'result.pkl').open('xb') as file:
            pickle.dump(predictions[selected], file)


if __name__ == '__main__':
    main()
