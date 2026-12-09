#!/usr/bin/env python3
"""Compare original and resized pedestrian boxes on one saved KITTI inference run."""
import argparse
import hashlib
import json
from pathlib import Path
import pickle

import numpy as np

from analyze_three_class_pedestrians import DATA, ap_r40, camera_boxes, training_dimensions
from analyze_vehicle_results import functions, overlaps
from run_three_class_holdout import CLASSES, ROOT


def resize_pedestrians(prediction, frame, dimensions_hwl, blend_hwl=(1., 1., 1.)):
    pedestrians = prediction['name'] == 'Pedestrian'
    if not np.any(pedestrians):
        return prediction
    from pcdet.utils import box_utils, calibration_kitti

    calib = calibration_kitti.Calibration(str(DATA/'training/calib'/f"{prediction['frame_id']}.txt"))
    image_shape = frame['image']['image_shape']
    output = dict(prediction)
    for key in ('boxes_lidar', 'dimensions', 'location', 'bbox', 'rotation_y'):
        output[key] = prediction[key].copy()
    lidar = output['boxes_lidar']
    dimension_order = [2, 1, 0]
    original = lidar[pedestrians, 3:6]
    blend = np.asarray(blend_hwl)[dimension_order]
    lidar[pedestrians, 3:6] = original*(1-blend)+dimensions_hwl[dimension_order]*blend
    camera = box_utils.boxes3d_lidar_to_kitti_camera(lidar[pedestrians].copy(), calib)
    output['location'][pedestrians] = camera[:, :3]
    output['dimensions'][pedestrians] = camera[:, 3:6]
    output['rotation_y'][pedestrians] = camera[:, 6]
    output['bbox'][pedestrians] = box_utils.boxes3d_kitti_camera_to_imageboxes(camera, calib, image_shape)
    return output


def evaluate(infos, predictions, dimensions_hwl, variants=None, categories=CLASSES):
    evaluator = functions()
    classes = [(CLASSES.index(category), category) for category in categories]
    metrics = {1: 'bev_ap_r40', 2: '3d_ap_r40'}
    if variants is None:
        variants = {'pedestrian_size_prior': (1., 1., 1.)}
    variant_names = ('original', *variants)
    frames = {(variant, category, metric): [] for variant in variant_names
              for _, category in classes for metric in metrics}
    totals = dict.fromkeys(categories, 0)
    for info, prediction in zip(infos, predictions, strict=True):
        gt = camera_boxes(info['annos'])
        source = camera_boxes(prediction)
        matrices = {metric: overlaps(source, gt, metric) for metric in metrics}
        pedestrian = source['name'] == 'Pedestrian'
        gt_data = np.column_stack((gt['bbox'], gt['alpha']))
        for variant in variant_names:
            dt, selected = source, matrices
            if variant != 'original' and np.any(pedestrian):
                dt = camera_boxes(resize_pedestrians(prediction, info, dimensions_hwl, variants[variant]))
                selected = {metric: matrix.copy() for metric, matrix in matrices.items()}
                resized = {'name': dt['name'][pedestrian], 'boxes': dt['boxes'][pedestrian]}
                for metric, matrix in selected.items():
                    matrix[pedestrian] = overlaps(resized, gt, metric)
            dt_data = np.column_stack((dt['bbox'], dt['alpha'], dt['score']))
            for class_index, category in classes:
                eligible, ignored_gt, ignored_dt, dc = evaluator['clean_data'](gt, dt, class_index, 1)
                if variant == 'original':
                    totals[category] += eligible
                iou = .7 if category == 'Car' else .5
                args = (gt_data, dt_data, np.array(ignored_gt), np.array(ignored_dt), np.asarray(dc).reshape(-1, 4))
                for metric, matrix in selected.items():
                    frames[variant, category, metric].append((matrix, *args, metric, iou))
    return {category: {'eligible_gt': totals[category], **{
                label: {variant: ap_r40(frames[variant, category, metric], totals[category], evaluator)
                        for variant in variant_names}
                for metric, label in metrics.items()}}
            for category in categories}


def load_split(split, predictions_path):
    raw = predictions_path.read_bytes()
    predictions = pickle.loads(raw)
    with (DATA/f'kitti_infos_{split}.pkl').open('rb') as source:
        infos = pickle.load(source)
    ids = (DATA/'ImageSets'/f'{split}.txt').read_text().split()
    if (len(ids) != len(set(ids)) or [row['frame_id'] for row in predictions] != ids
            or [row['point_cloud']['lidar_idx'] for row in infos] != ids):
        raise ValueError('Predictions, KITTI info and split must contain the same ordered frames')
    return infos, predictions, ids, hashlib.sha256(raw).hexdigest()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--split', choices=('val', 'holdout'), default='holdout')
    parser.add_argument('--predictions', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    if args.output.exists():
        parser.error('Use a new output path')
    infos, predictions, ids, predictions_sha256 = load_split(args.split, args.predictions)
    dimensions = training_dimensions(ids)
    report = {'split': args.split, 'frames': len(ids), 'difficulty': 'Moderate',
              'training_size_hwl_m': dimensions.tolist(),
              'iou_threshold': {'Car': .7, 'Pedestrian': .5, 'Cyclist': .5},
              'method': 'CPU PointPillars box comparison with original scores and NMS selections. '
                        'Only pedestrian dimensions change after NMS. Camera projections and KITTI ignore flags are recomputed.',
              'predictions_sha256': predictions_sha256,
              'metrics_percent': evaluate(infos, predictions, dimensions)}
    with args.output.open('x', encoding='utf-8') as output:
        json.dump(report, output, ensure_ascii=False, indent=2)
        output.write('\n')
    print(args.output)


if __name__ == '__main__':
    main()
