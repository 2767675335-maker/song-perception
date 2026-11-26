#!/usr/bin/env python3
"""Locate the stage where PointPillars loses dense pedestrian candidates."""
import argparse
from collections import Counter, defaultdict
import hashlib
import json
from pathlib import Path
from unittest.mock import patch

import numpy as np
import torch

from analyze_three_class_pedestrians import camera_boxes, training_dimensions
from analyze_vehicle_results import overlaps
from evaluate_camera_lidar_balance import CAMERA, HOLDOUT
from evaluate_three_class_holdout import load_split
from fit_pedestrian_length_head import features, setup
from run_three_class_holdout import CHECKPOINT, CLASSES, MODEL_CONFIG, nms_cpu


PED = CLASSES.index('Pedestrian')
STAGES = ('decoded_box', 'pedestrian_class', 'score_threshold', 'nms_input_4096',
          'nms_output_500', 'kitti_eligible')


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def nms_stages(boxes, scores, config):
    from pcdet.models.model_utils.model_nms_utils import class_agnostic_nms
    from pcdet.ops.iou3d_nms import iou3d_nms_utils

    above_score = torch.where(scores >= config.SCORE_THRESH)[0]
    limit = min(len(above_score), config.NMS_CONFIG.NMS_PRE_MAXSIZE)
    entered = above_score[torch.topk(scores[above_score], k=limit).indices]
    with patch.object(iou3d_nms_utils, 'nms_gpu', nms_cpu):
        retained, retained_scores = class_agnostic_nms(scores, boxes, config.NMS_CONFIG, config.SCORE_THRESH)
    return entered, retained, retained_scores


def nearby_indices(boxes, target):
    # A circle containing each oriented footprint gives a safe early rejection.
    radius = np.hypot(boxes[:, 2], boxes[:, 1])/2 + np.hypot(target[2], target[1])/2
    close = np.hypot(boxes[:, 3]-target[3], boxes[:, 5]-target[5]) <= radius
    height_overlap = (np.minimum(boxes[:, 4], target[4])
                      > np.maximum(boxes[:, 4]-boxes[:, 0], target[4]-target[0]))
    return np.flatnonzero(close & height_overlap)


def trace_target(box, decoded, adjusted, scores, labels, entered, retained, calib, image_shape):
    from pcdet.ops.iou3d_nms.iou3d_nms_utils import boxes_bev_iou_cpu
    from pcdet.utils.box_utils import boxes3d_kitti_camera_to_imageboxes

    nearby = nearby_indices(adjusted, box)
    quality = overlaps({'name': labels[nearby], 'boxes': adjusted[nearby]},
                       {'name': ['Pedestrian'], 'boxes': box[None, :]})[:, 0]
    camera_boxes = adjusted[nearby][:, [3, 4, 5, 2, 0, 1, 6]]
    projected = boxes3d_kitti_camera_to_imageboxes(camera_boxes, calib, image_shape)
    evaluated = abs(projected[:, 3]-projected[:, 1]) >= 25
    ped = labels[nearby] == PED
    score_pass = scores[nearby] >= .10
    pre = np.isin(nearby, entered)
    post = np.isin(nearby, retained)
    masks = (np.ones(len(nearby), dtype=bool), ped, ped & score_pass, ped & pre,
             ped & post, ped & post & evaluated)
    traces = {}
    for threshold in (.10, .50):
        above = quality > threshold
        counts = {stage: int(np.count_nonzero(above & mask)) for stage, mask in zip(STAGES, masks, strict=True)}
        first_empty = next((stage for stage in STAGES if counts[stage] == 0), None)
        item = {'counts': counts, 'first_empty_stage': first_empty,
                'best_iou_after_stage': {stage: float(quality[mask].max(initial=0.))
                                        for stage, mask in zip(STAGES, masks, strict=True)}}
        if first_empty == 'nms_output_500':
            if len(retained) == 500:
                raise ValueError('NMS output cap reached; suppression cannot be isolated')
            contenders = nearby[above & ped & pre]
            best = contenders[np.argmax(scores[contenders])]
            candidates = retained[scores[retained] >= scores[best]]
            iou = boxes_bev_iou_cpu(decoded[[best]], decoded[candidates])[0].numpy()
            blocker = np.flatnonzero(iou > .01)
            if not len(blocker):
                raise ValueError('No retained blocker for a suppressed candidate')
            item['nms_blocker_class'] = CLASSES[labels[candidates[blocker[0]]]]
            item['suppressed_score'] = float(scores[best])
            item['blocker_bev_iou'] = float(iou[blocker[0]])
        traces[f'{threshold:.2f}'] = item
    return traces


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--limit', type=int, help='Only run this many target frames for a smoke check')
    args = parser.parse_args()
    if args.output.exists() or args.limit is not None and args.limit < 1:
        parser.error('Use a new output file and a positive smoke check limit')
    source = CAMERA/'dense_pedestrian_misses.json'
    audit = json.loads(source.read_text())
    infos, predictions, ids, baseline_digest = load_split('holdout', HOLDOUT)
    if audit['predictions_sha256'] != baseline_digest:
        raise ValueError('Mismatch between the miss audit and saved predictions')
    selected = defaultdict(list)
    for row in audit['targets']:
        if row['reason'] == 'no_close_eligible_candidate':
            selected[row['frame']].append(row)
    frames = [index for index, frame in enumerate(ids) if frame in selected]
    if args.limit is not None:
        frames = frames[:args.limit]
    prior = float(training_dimensions(ids)[2])
    blend = json.loads((CAMERA/'balance_v2.json').read_text())['policies']['Pedestrian']['length_blend']
    torch.set_num_threads(4)
    from pcdet.utils.box_utils import boxes3d_lidar_to_kitti_camera

    model, datasets = setup()
    dataset = datasets['holdout']
    config = model.model_cfg.POST_PROCESSING
    if (config.NMS_CONFIG.MULTI_CLASSES_NMS or config.OUTPUT_RAW_SCORE or config.SCORE_THRESH != .10
            or config.NMS_CONFIG.NMS_THRESH != .01 or config.NMS_CONFIG.NMS_POST_MAXSIZE != 500
            or config.NMS_CONFIG.NMS_PRE_MAXSIZE != 4096):
        raise ValueError('Unexpected PointPillars postprocessing configuration')
    records = []
    with torch.inference_mode():
        for step, index in enumerate(frames, 1):
            batch, _ = features(model, dataset, index)
            decoded = batch['batch_box_preds'][0].contiguous()
            scores, labels = batch['batch_cls_preds'][0].sigmoid().max(dim=1)
            entered, retained, retained_scores = nms_stages(decoded, scores, config)
            result = {'pred_boxes': decoded[retained], 'pred_scores': retained_scores,
                      'pred_labels': labels[retained]+1}
            actual = dataset.generate_prediction_dicts(batch, [result], CLASSES)[0]
            saved = predictions[index]
            np.testing.assert_array_equal(actual['name'], saved['name'])
            np.testing.assert_allclose(actual['boxes_lidar'], saved['boxes_lidar'], atol=.002, rtol=0.)
            np.testing.assert_allclose(actual['score'], saved['score'], atol=.0002, rtol=0.)
            if actual['frame_id'] != ids[index] or saved['frame_id'] != ids[index]:
                raise ValueError('Mismatched inference and label frame')
            adjusted = decoded.numpy().copy()
            adjusted[:, 3] += blend*(prior-adjusted[:, 3])
            calib = batch['calib'][0]
            adjusted = boxes3d_lidar_to_kitti_camera(adjusted, calib)[:, [4, 5, 3, 0, 1, 2, 6]]
            gt = camera_boxes(infos[index]['annos'])
            for row in selected[ids[index]]:
                label_index = row['target_index']
                if gt['name'][label_index] != 'Pedestrian':
                    raise ValueError('Expected a pedestrian label')
                stages = trace_target(gt['boxes'][label_index],
                                      decoded, adjusted, scores.numpy(), labels.numpy(),
                                      entered.numpy(), retained.numpy(), calib, infos[index]['image']['image_shape'])
                if stages['0.10']['counts']['kitti_eligible']:
                    raise ValueError(f'Reproduced prediction unexpectedly covers {ids[index]}/{label_index}')
                records.append({'frame': ids[index], 'target_index': label_index, 'stages': stages})
            if step == 1 or step % 10 == 0 or step == len(frames):
                print(f'[trace] {step}/{len(frames)} frames', flush=True)
    if len(records) != sum(len(selected[ids[index]]) for index in frames):
        raise ValueError('Target count changed during tracing')
    report = {'frames': len(frames), 'targets': len(records), 'device': 'CPU',
              'inputs_sha256': {'audit': digest(source), 'saved_predictions': baseline_digest,
                                'checkpoint': digest(CHECKPOINT), 'model_config': digest(MODEL_CONFIG)},
              'first_empty_stage_counts': {
                  threshold: dict(Counter(row['stages'][threshold]['first_empty_stage'] for row in records))
                  for threshold in ('0.10', '0.50')},
              'method': 'Apply the existing pedestrian length prior as a class-agnostic geometry probe only. '
                        'Use original class scores and raw LiDAR boxes for NMS. First empty stage counts targets, '
                        'not causal attribution to training. GT is only used to trace and evaluate candidates.',
              'rows': records}
    with args.output.open('x', encoding='utf-8') as output:
        json.dump(report, output, indent=2, allow_nan=False)
        output.write('\n')
    print(json.dumps(report['first_empty_stage_counts'], indent=2))


if __name__ == '__main__':
    main()
