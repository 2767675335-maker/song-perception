#!/usr/bin/env python3
"""Collect decoded PointPillars boxes with pedestrian evidence before class selection and NMS."""
import argparse
from hashlib import sha256
import json
from pathlib import Path
import pickle

import numpy as np
import torch

from audit_perception_precision import image_box_ious
from fit_pedestrian_length_head import features, setup
from run_three_class_holdout import CHECKPOINT, CLASSES, MODEL_CONFIG, ROOT


OUT = ROOT/'outputs/three_class'
CAMERA = OUT/'camera_corroboration'
PEDESTRIAN = CLASSES.index('Pedestrian')
MIN_CAMERA_SCORE = .35
MIN_LIDAR_SCORE = .05
MIN_PROJECTION_IOU = .30
MAX_PROPOSALS_PER_IMAGE_BOX = 12


def collect_frame(model, dataset, index, detections):
    from pcdet.utils import box_utils

    batch, _ = features(model, dataset, index)
    boxes = batch['batch_box_preds'][0]
    scores = batch['batch_cls_preds'][0].sigmoid()
    pedestrian = scores[:, PEDESTRIAN]
    possible = torch.where(pedestrian >= MIN_LIDAR_SCORE)[0]
    camera_boxes = box_utils.boxes3d_lidar_to_kitti_camera(boxes[possible].numpy().copy(), batch['calib'][0])
    projected = box_utils.boxes3d_kitti_camera_to_imageboxes(
        camera_boxes, batch['calib'][0], batch['image_shape'][0].numpy())
    overlap = image_box_ious(projected, np.asarray([item['bbox'] for item in detections]))
    ranking = pedestrian[possible].numpy()[:, None] * overlap
    selected = set()
    for column in range(overlap.shape[1]):
        matches = np.flatnonzero(overlap[:, column] >= MIN_PROJECTION_IOU)
        order = matches[np.argsort(-ranking[matches, column], kind='stable')[:MAX_PROPOSALS_PER_IMAGE_BOX]]
        selected.update(order.tolist())
    ids = possible[sorted(selected)]
    row, = dataset.generate_prediction_dicts(batch, [{
        'pred_boxes': boxes[ids], 'pred_scores': pedestrian[ids],
        'pred_labels': torch.full((len(ids),), PEDESTRIAN+1, dtype=torch.long),
    }], CLASSES)
    return row, scores[ids].numpy()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--split', choices=('val', 'holdout'), required=True)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--threads', type=int, default=4)
    args = parser.parse_args()
    output = args.output.resolve()
    if not output.parent.is_dir() or OUT not in output.parents or output.exists() or args.threads < 1:
        parser.error('Use a new output under Song/outputs/three_class and a positive thread count')
    torch.set_num_threads(args.threads)
    path = CAMERA/f'{args.split}.json'
    blob = path.read_bytes()
    camera = json.loads(blob)
    if camera['imgsz'] != 768 or camera['split'] != args.split:
        raise ValueError('The proposal filter requires the 768 camera predictions')
    model, datasets = setup()
    dataset = datasets[args.split]
    if list(camera['frames']) != dataset.sample_id_list:
        raise ValueError('Camera and LiDAR frames differ')
    eligible = []
    for index, (frame, detections) in enumerate(camera['frames'].items()):
        people = [item for item in detections if item['category'] == PEDESTRIAN and item['score'] >= MIN_CAMERA_SCORE]
        if people:
            eligible.append((index, frame, people))
    candidates = {}
    with torch.inference_mode():
        for count, (index, frame, people) in enumerate(eligible, 1):
            row, scores = collect_frame(model, dataset, index, people)
            if row['frame_id'] != frame:
                raise ValueError('Generated boxes belong to a different frame')
            candidates[frame] = (row, scores)
            if count == 1 or count % 50 == 0 or count == len(eligible):
                print(f'[{args.split}] {count}/{len(eligible)}', flush=True)
    packet = {'split': args.split, 'frames': dataset.sample_id_list, 'camera_sha256': sha256(blob).hexdigest(),
              'checkpoint_sha256': sha256(CHECKPOINT.read_bytes()).hexdigest(),
              'model_config_sha256': sha256(MODEL_CONFIG.read_bytes()).hexdigest(),
              'camera_score_min': MIN_CAMERA_SCORE, 'pedestrian_score_min': MIN_LIDAR_SCORE,
              'projection_iou_min': MIN_PROJECTION_IOU, 'per_image_box_limit': MAX_PROPOSALS_PER_IMAGE_BOX,
              'candidates': candidates}
    temporary = output.with_suffix('.partial')
    with temporary.open('xb') as stream:
        pickle.dump(packet, stream, protocol=pickle.HIGHEST_PROTOCOL)
    temporary.replace(output)
    print(f'[output] {output}', flush=True)


if __name__ == '__main__':
    main()
