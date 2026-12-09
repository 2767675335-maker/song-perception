#!/usr/bin/env python3
"""Run the trained three-class PointPillars checkpoint on KITTI holdout frames."""
import argparse
from contextlib import nullcontext
import hashlib
import json
from pathlib import Path
import pickle
import sys
import time
from unittest.mock import patch

import numpy as np
import torch

from analyze_three_class_pedestrians import DATA, ROOT, RUN

sys.path.insert(0, str(ROOT/'external/OpenPCDet'))

CLASSES = ['Car', 'Pedestrian', 'Cyclist']
CHECKPOINT = RUN/'ckpt/checkpoint_epoch_80.pth'
MODEL_CONFIG = DATA/'configs/pointpillars.yaml'


def nms_cpu(boxes, scores, thresh, pre_maxsize=None, **config):
    from pcdet.ops.iou3d_nms.iou3d_nms_utils import boxes_bev_iou_cpu

    order = scores.sort(descending=True).indices
    if pre_maxsize is not None:
        order = order[:pre_maxsize]
    selected = []
    limit = config.get('NMS_POST_MAXSIZE', len(order))
    while len(order) and len(selected) < limit:
        selected.append(int(order[0]))
        remaining = order[1:]
        if len(remaining) == 0:
            break
        iou = boxes_bev_iou_cpu(boxes[order[:1]], boxes[remaining])[0]
        order = remaining[iou <= thresh]
    return torch.tensor(selected, dtype=torch.long), None


def infer(split, device, threads, sample_count, checkpoint=CHECKPOINT, model_config=MODEL_CONFIG):
    from pcdet.config import cfg, cfg_from_yaml_file
    from pcdet.datasets.kitti.kitti_dataset import KittiDataset
    from pcdet.models import build_network
    from pcdet.ops.iou3d_nms import iou3d_nms_utils
    from pcdet.utils.common_utils import create_logger

    torch.set_num_threads(threads)
    cfg_from_yaml_file(str(model_config), cfg)
    if cfg.CLASS_NAMES != CLASSES or cfg.MODEL.NAME != 'PointPillar':
        raise ValueError('Unexpected checkpoint configuration')
    if cfg.MODEL.POST_PROCESSING.NMS_CONFIG.NMS_TYPE != 'nms_gpu':
        raise ValueError('Unexpected NMS configuration')
    cfg.DATA_CONFIG.DATA_SPLIT.test = split
    cfg.DATA_CONFIG.INFO_PATH.test = [f'kitti_infos_{split}.pkl']
    logger = create_logger()
    dataset = KittiDataset(cfg.DATA_CONFIG, CLASSES, training=False, root_path=DATA, logger=logger)
    frame_ids = [entry['point_cloud']['lidar_idx'] for entry in dataset.kitti_infos]
    if not frame_ids or frame_ids != dataset.sample_id_list or len(frame_ids) != len(set(frame_ids)):
        raise ValueError('Frame IDs in split and KITTI info file differ')
    if sample_count is None:
        indexes = range(len(frame_ids))
    else:
        indexes = np.linspace(0, len(frame_ids)-1, min(sample_count, len(frame_ids)), dtype=int)

    # Upstream constructs anchors and loss tensors with Tensor.cuda(). CPU
    # inference keeps them on CPU and restores the method before any forward.
    construction = patch.object(torch.Tensor, 'cuda', lambda tensor: tensor) if device == 'cpu' else nullcontext()
    with construction:
        model = build_network(cfg.MODEL, num_class=len(CLASSES), dataset=dataset)
    model.load_params_from_file(str(checkpoint), logger=logger, to_cpu=True)
    model.to(device).eval()
    nms = patch.object(iou3d_nms_utils, 'nms_gpu', nms_cpu) if device == 'cpu' else nullcontext()
    predictions = []
    started = time.monotonic()
    with nms, torch.inference_mode():
        for index, item in enumerate(indexes, 1):
            batch = dataset.collate_batch([dataset[int(item)]])
            # Model evaluation uses GT only to compute the auxiliary recall
            # meter, which invokes a GPU-only IoU kernel in upstream code.
            batch.pop('gt_boxes', None)
            for key in ('voxels', 'voxel_coords', 'voxel_num_points', 'image_shape'):
                dtype = torch.int32 if key == 'image_shape' else torch.float32
                batch[key] = torch.as_tensor(batch[key], dtype=dtype, device=device)
            result, _ = model(batch)
            predictions.extend(dataset.generate_prediction_dicts(batch, result, CLASSES))
            if index == 1 or index % 50 == 0 or index == len(indexes):
                print(f'[inference] {split} {index}/{len(indexes)} {time.monotonic()-started:.1f}s', flush=True)
    return predictions


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--split', choices=('val', 'holdout'), default='holdout')
    parser.add_argument('--device', choices=('cpu', 'cuda'), default='cpu')
    parser.add_argument('--threads', type=int, default=4)
    parser.add_argument('--sample-count', type=int, help='Evenly spaced frames for inference checks')
    parser.add_argument('--checkpoint', type=Path, default=CHECKPOINT)
    parser.add_argument('--model-config', type=Path, default=MODEL_CONFIG)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    if args.output.exists() or not args.output.parent.is_dir():
        parser.error('Specify a new output directory within an existing parent')
    if args.threads < 1 or (args.sample_count is not None and args.sample_count < 1):
        parser.error('Thread and sample counts must be positive')
    if args.device == 'cuda' and not torch.cuda.is_available():
        parser.error('CUDA is unavailable')
    checkpoint = args.checkpoint.resolve()
    model_config = args.model_config.resolve()
    if any(ROOT not in path.parents or not path.is_file() for path in (checkpoint, model_config)):
        parser.error('Use an existing Song checkpoint and model configuration')
    predictions = infer(args.split, args.device, args.threads, args.sample_count, checkpoint, model_config)
    args.output.mkdir()
    with (args.output/'result.pkl').open('xb') as file:
        pickle.dump(predictions, file)
    paths = (checkpoint, model_config, DATA/'configs/dataset.yaml',
             DATA/'ImageSets'/f'{args.split}.txt', DATA/f'kitti_infos_{args.split}.pkl')
    manifest = {'split': args.split, 'device': args.device, 'classes': CLASSES,
                'frame_ids': [prediction['frame_id'] for prediction in predictions],
                'inputs': {str(path.relative_to(ROOT)): hashlib.sha256(path.read_bytes()).hexdigest() for path in paths}}
    (args.output/'inference.json').write_text(json.dumps(manifest, indent=2)+'\n')


if __name__ == '__main__':
    main()
