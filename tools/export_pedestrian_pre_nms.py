#!/usr/bin/env python3
"""Export pre-score Scheme B pedestrian candidates for offline KITTI miss attribution."""
import argparse
import json
from pathlib import Path
import pickle

import numpy as np
import torch

from analyze_three_class_pedestrians import camera_boxes
from run_three_class_holdout import CLASSES, DATA, ROOT
from evaluate_pedestrian_refinement import sha256


def nearby_candidates(boxes, targets):
    predicted_radius = np.hypot(boxes[:, 3], boxes[:, 5]) * .5
    close = np.zeros(len(boxes), dtype=bool)
    for target in targets:
        label_radius = np.hypot(target[1], target[2]) * .5
        distance = np.hypot(boxes[:, 0] - target[3], boxes[:, 2] - target[5])
        close |= distance <= predicted_radius + label_radius + 1.e-4
    return close


@torch.inference_mode()
def collect(model, dataset):
    from pcdet.utils.box_utils import boxes3d_lidar_to_kitti_camera

    pedestrian = CLASSES.index('Pedestrian')
    for index, info in enumerate(dataset.kitti_infos):
        batch = dataset.collate_batch([dataset[index]])
        for key in ('voxels', 'voxel_coords', 'voxel_num_points', 'image_shape'):
            dtype = torch.int32 if key == 'image_shape' else torch.float32
            batch[key] = torch.as_tensor(batch[key], device='cuda', dtype=dtype)
        for module in model.module_list:
            batch = module(batch)
        scores, labels = batch['batch_cls_preds'][0].sigmoid().max(dim=1)
        pedestrian_boxes = batch['batch_box_preds'][0][labels == pedestrian]
        pedestrian_scores = scores[labels == pedestrian]
        gt = camera_boxes(info['annos'])
        boxes = boxes3d_lidar_to_kitti_camera(pedestrian_boxes.cpu().numpy(), batch['calib'][0])
        keep = torch.as_tensor(nearby_candidates(boxes, gt['boxes'][gt['name'] == 'Pedestrian']),
                               device='cuda')
        prediction = dataset.generate_prediction_dicts(batch, [{
            'pred_boxes': pedestrian_boxes[keep], 'pred_scores': pedestrian_scores[keep],
            'pred_labels': torch.full_like(pedestrian_scores[keep], pedestrian + 1, dtype=torch.long),
        }], CLASSES)[0]
        if prediction['frame_id'] != dataset.sample_id_list[index]:
            raise ValueError('Prediction frame does not match the split')
        if index % 50 == 0 or index + 1 == len(dataset):
            print(f'[decoded] {index + 1}/{len(dataset)}', flush=True)
        yield prediction


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--split', choices=('val', 'holdout'), default='holdout')
    parser.add_argument('--checkpoint', type=Path, required=True)
    parser.add_argument('--model-config', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    output = args.output.resolve()
    if (ROOT not in output.parents or output.exists() or output.with_suffix('.json').exists()
            or output.suffix != '.pkl'):
        parser.error('Use a new .pkl output filename under Song')
    if not all(path.is_file() for path in (args.checkpoint, args.model_config)):
        parser.error('Provide the Scheme B epoch-80 checkpoint and its actual inference config')
    if not torch.cuda.is_available():
        parser.error('Run this command in a terminal where PyTorch can access CUDA')

    from easydict import EasyDict
    from pcdet.config import cfg_from_yaml_file
    from pcdet.datasets.kitti.kitti_dataset import KittiDataset
    from pcdet.models import build_network
    from pcdet.utils.common_utils import create_logger

    config = cfg_from_yaml_file(str(args.model_config.resolve()), EasyDict())
    processors = config.DATA_CONFIG.DATA_PROCESSOR
    voxel = next(row for row in processors if row.NAME == 'transform_points_to_voxels')
    if (config.CLASS_NAMES != CLASSES or config.MODEL.NAME != 'PointPillar'
            or not np.allclose(voxel.VOXEL_SIZE[:2], (.12, .12))):
        raise ValueError('Expected the three-class Scheme B 0.12 m model configuration')
    info_path = DATA / f'kitti_infos_{args.split}.pkl'
    split_path = DATA / 'ImageSets' / f'{args.split}.txt'
    config.DATA_CONFIG.DATA_SPLIT.test = args.split
    config.DATA_CONFIG.INFO_PATH.test = [info_path.name]
    dataset = KittiDataset(config.DATA_CONFIG, CLASSES, training=False, root_path=DATA)
    ids = split_path.read_text().split()
    if dataset.sample_id_list != ids or [row['point_cloud']['lidar_idx'] for row in dataset.kitti_infos] != ids:
        raise ValueError('Unexpected dataset frame order')
    model = build_network(config.MODEL, num_class=len(CLASSES), dataset=dataset)
    model.load_params_from_file(str(args.checkpoint), logger=create_logger(), to_cpu=True)
    model.cuda().eval()
    rows = list(collect(model, dataset))
    with output.open('xb') as stream:
        pickle.dump(rows, stream, protocol=pickle.HIGHEST_PROTOCOL)
    report = {'split': args.split, 'frames': len(ids),
              'candidate_class': 'Pedestrian as top-scoring class before score thresholds and NMS',
              'export_scope': 'Conservative camera-space footprint filter around annotated pedestrians. '
                              'For overlap diagnostics only.',
              'sha256': {name: sha256(path) for name, path in {
                  'checkpoint': args.checkpoint, 'model_config': args.model_config, 'split': split_path,
                  'ground_truth': info_path, 'predictions': output,
              }.items()}}
    with output.with_suffix('.json').open('x') as stream:
        json.dump(report, stream, indent=2)
        stream.write('\n')


if __name__ == '__main__':
    main()
