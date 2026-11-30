#!/usr/bin/env python3
"""Run a local matched PointPillars batch-size screening experiment on CPU."""
import argparse
from copy import deepcopy
import json
from pathlib import Path
import sys
from unittest.mock import patch

from easydict import EasyDict
import numpy as np
import torch
import yaml

from evaluate_pedestrian_anchor_cpu import counts_by_class
from evaluate_three_class_holdout import evaluate, load_split
from run_pedestrian_anchor_pilot import PREDICTIONS, frame_id, predict
from run_three_class_holdout import CHECKPOINT, CLASSES, DATA, MODEL_CONFIG, ROOT

sys.path.insert(0, str(ROOT/'external/OpenPCDet/tools'))

SEED = 666
BATCHES = (1, 2, 4)
TRAIN_FRAMES = 64
VAL_FRAMES = 160


def train(model, dataset, indices, config, batch_size):
    from train_utils.optimization import build_optimizer, build_scheduler

    model.train()
    optimizer = build_optimizer(model, config)
    steps = len(indices)//batch_size
    scheduler, _ = build_scheduler(optimizer, steps, 1, -1, config)
    losses = []
    for step in range(steps):
        start = step*batch_size
        batch = dataset.collate_batch([dataset[int(i)] for i in indices[start:start+batch_size]])
        for key in ('voxels', 'voxel_coords', 'voxel_num_points', 'gt_boxes'):
            batch[key] = torch.as_tensor(batch[key], dtype=torch.float32)
        scheduler.step(step, 0)
        optimizer.zero_grad()
        result, _, _ = model(batch)
        loss = result['loss']
        if not torch.isfinite(loss):
            raise ValueError(f'Non-finite loss for batch {batch_size}, step {step}')
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), config.GRAD_NORM_CLIP)
        optimizer.step()
        losses.append(float(loss.detach()))
        if step == 0 or (step+1) % max(1, 16//batch_size) == 0:
            print(f'[train] batch={batch_size}, frames={(step+1)*batch_size}/{len(indices)}', flush=True)
    return losses


def write_report(path, report):
    temporary = path.with_suffix('.partial')
    temporary.write_text(json.dumps(report, indent=2, allow_nan=False)+'\n')
    temporary.replace(path)


def summarize(infos, rows):
    return {'ap_r40': evaluate(infos, rows, np.ones(3), {}), 'counts_at_score_030': counts_by_class(infos, rows)}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--threads', type=int, default=4)
    parser.add_argument('--resume', action='store_true', help='Reuse finished batch comparisons in an earlier run')
    args = parser.parse_args()
    output = args.output.resolve()
    if (ROOT/'outputs/three_class' not in output.parents or args.threads < 1
            or output.exists() != args.resume):
        parser.error('Use a new output directory in Song/outputs/three_class')
    from pcdet.config import cfg_from_yaml_file
    from pcdet.datasets.kitti.kitti_dataset import KittiDataset
    from pcdet.models import build_network
    from pcdet.utils.common_utils import create_logger, set_random_seed

    torch.set_num_threads(args.threads)
    config = cfg_from_yaml_file(str(MODEL_CONFIG), EasyDict())
    reference = yaml.safe_load(MODEL_CONFIG.read_text())
    validation = KittiDataset(config.DATA_CONFIG, CLASSES, training=False, root_path=DATA)
    train_set = KittiDataset(config.DATA_CONFIG, CLASSES, training=True, root_path=DATA)
    positive = np.array(['Pedestrian' in info['annos']['name'] for info in train_set.kitti_infos])
    rng = np.random.default_rng(SEED)
    indices = np.r_[rng.choice(np.flatnonzero(positive), TRAIN_FRAMES//2, replace=False),
                    rng.choice(np.flatnonzero(~positive), TRAIN_FRAMES//2, replace=False)]
    rng.shuffle(indices)
    train_ids = [frame_id(train_set.kitti_infos[index]) for index in indices]
    infos, saved, ids, prior_hash = load_split('val', PREDICTIONS)
    if list(validation.sample_id_list) != ids or set(train_ids).intersection(ids):
        raise ValueError('PointPillars data splits differ')
    selected = np.linspace(0, len(ids)-1, VAL_FRAMES, dtype=int)
    subset_infos = [infos[index] for index in selected]
    log = output/'comparison.json'
    fixed_inputs = {'scope': 'CPU, one pass over fixed 64 training frames, full-network fine-tuning from epoch 80',
                    'seed': SEED, 'train_ids': train_ids, 'validation_ids': [ids[index] for index in selected],
                    'baseline_predictions_sha256': prior_hash}
    if args.resume:
        report = json.loads(log.read_text())
        if any(report[key] != value for key, value in fixed_inputs.items()):
            raise ValueError('Saved comparison inputs differ')
    else:
        output.mkdir(parents=True)
        report = {**fixed_inputs, 'baseline': summarize(subset_infos, [saved[index] for index in selected]), 'runs': []}
        write_report(log, report)
    finished = {run['batch'] for run in report['runs']}
    logger = create_logger()
    for batch_size in BATCHES:
        if batch_size in finished:
            continue
        set_random_seed(SEED)
        arm = deepcopy(config.OPTIMIZATION)
        arm.BATCH_SIZE_PER_GPU = batch_size
        arm.LR = reference['OPTIMIZATION']['LR']*batch_size
        dataset = KittiDataset(config.DATA_CONFIG, CLASSES, training=True, root_path=DATA)
        with patch.object(torch.Tensor, 'cuda', lambda tensor: tensor):
            model = build_network(config.MODEL, num_class=len(CLASSES), dataset=dataset)
        model.load_params_from_file(str(CHECKPOINT), logger=logger, to_cpu=True)
        model.dense_head.predict_boxes_when_training = False
        losses = train(model, dataset, indices, arm, batch_size)
        weights = output/f'batch{batch_size}.pth'
        torch.save({'model_state': model.state_dict(), 'epoch': 1}, weights)
        rows = predict(model, validation, selected)
        if [row['frame_id'] for row in rows] != report['validation_ids']:
            raise ValueError('Validation frames differ from the fixed comparison')
        result = {'batch': batch_size, 'peak_lr': arm.LR, 'losses': losses, 'checkpoint': weights.name,
                  **summarize(subset_infos, rows)}
        report['runs'].append(result)
        write_report(log, report)
        print(f'[result] batch={batch_size}, AP={result["ap_r40"]["Pedestrian"]["3d_ap_r40"]["original"]:.4f}', flush=True)
        del model


if __name__ == '__main__':
    main()
