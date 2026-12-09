#!/usr/bin/env python3
"""Regenerate three-class KITTI predictions and verify the pedestrian demo modes."""
import argparse
import json
from pathlib import Path
import subprocess
import sys
from tempfile import TemporaryDirectory

import cv2
import numpy as np
import torch

from analyze_three_class_pedestrians import training_dimensions
from audit_perception_precision import camera_overlap
from audit_remaining_pedestrian_misses import MODE, SCORE_REPORT
from build_perception_demo import DATA, REPORTS, WEIGHTS, read_detections
from evaluate_added_pedestrians import CAMERA, SOURCE, merge_frame, prepare_fusion_frame
from evaluate_pedestrian_cyclist_conflicts import MARGIN_REPORT, cyclist_support
from evaluate_pedestrian_score_margin import RULE_FIELDS, relaxed_candidates, score_gate_inputs
from evaluate_three_class_holdout import load_split, resize_pedestrians
from evaluate_three_class_nms import BASELINE, CLASSES, digest, same_predictions, select_boxes, write_report
from fit_pedestrian_length_head import setup
from run_three_class_holdout import CHECKPOINT, MODEL_CONFIG


DEMO = REPORTS.parent/'three_class/pedestrian_nms_filter/legacy_demo_reference.json'
TOOLS = Path(__file__).resolve().parent
DEFAULT_YOLO_PYTHON = Path(sys.executable).absolute().parents[2]/'song-yolo/bin/python'


def run_pointpillars(model, dataset, frame, image_shape, rules):
    calib = dataset.get_calib(frame)
    points = dataset.get_lidar(frame)
    if dataset.dataset_cfg.FOV_POINTS_ONLY:
        inside = dataset.get_fov_flag(calib.lidar_to_rect(points[:, :3]), image_shape, calib)
        points = points[inside]
    item = dataset.prepare_data({'points': points, 'frame_id': frame, 'calib': calib})
    item['image_shape'] = np.asarray(image_shape)
    batch = dataset.collate_batch([item])
    for key in ('voxels', 'voxel_coords', 'voxel_num_points', 'image_shape'):
        dtype = torch.int32 if key == 'image_shape' else torch.float32
        batch[key] = torch.as_tensor(batch[key], dtype=dtype)
    for network in model.module_list:
        batch = network(batch)
    boxes = batch['batch_box_preds'][0].contiguous()
    scores, labels = batch['batch_cls_preds'][0].sigmoid().max(dim=1)
    selected = select_boxes(boxes, scores, labels, model.model_cfg.POST_PROCESSING, rules)
    predictions = {name: dataset.generate_prediction_dicts(batch, [{
        'pred_boxes': boxes[keep], 'pred_scores': scores[keep], 'pred_labels': labels[keep]+1,
    }], CLASSES)[0] for name, keep in selected.items()}
    return predictions, calib


def compare_camera(camera, saved):
    if [row['category'] for row in camera] != [row['category'] for row in saved]:
        raise ValueError('Fresh YOLO classes or detection counts differ from the cache')
    for key, tolerance in (('score', .002), ('bbox', .10)):
        np.testing.assert_allclose([row[key] for row in camera], [row[key] for row in saved], atol=tolerance, rtol=0.)


def compare_demo(rows, saved):
    if len(rows) != len(saved):
        raise ValueError('Fresh fused prediction count differs from the demo')
    for actual, expected in zip(rows, saved, strict=True):
        if any(actual[key] != expected[key] for key in ('category', 'camera_match', 'recovered')):
            raise ValueError('Fresh fused prediction identity differs from the demo')
        for key, tolerance in (('score', .0002), ('bev', .05), ('edges', 1.)):
            np.testing.assert_allclose(actual[key], expected[key], atol=tolerance, rtol=0.)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--yolo-python', type=Path, default=DEFAULT_YOLO_PYTHON)
    parser.add_argument('--frames', nargs='+', help='Run a subset of the published demo frames')
    args = parser.parse_args()
    if args.output.exists() or not args.output.parent.is_dir() or not args.yolo_python.is_file():
        parser.error('Specify a new output path and the Python executable in the song-yolo environment')
    nms_path = SOURCE/'comparison.json'
    camera_path = CAMERA/'holdout.json'
    conflict_path = SCORE_REPORT.with_name('cyclist_conflicts.json')
    comparison, scores, margin, cached, demo = (
        json.loads(path.read_text()) for path in (nms_path, SCORE_REPORT, MARGIN_REPORT, camera_path, DEMO))
    conflicts = json.loads(conflict_path.read_text())
    if (comparison['inputs_sha256']['checkpoint'] != digest(CHECKPOINT)
            or comparison['inputs_sha256']['model_config'] != digest(MODEL_CONFIG)
            or comparison['inputs_sha256']['holdout_camera_cache'] != digest(camera_path)
            or cached['weights_sha256'] != digest(WEIGHTS)
            or margin['nms_comparison_sha256'] != digest(nms_path)
            or margin['point_filter_sha256'] != digest(SCORE_REPORT)
            or conflicts['score_margin_sha256'] != digest(MARGIN_REPORT)
            or demo['pedestrian_comparison']['source_sha256'] != digest(conflict_path)):
        raise ValueError('Weights, configuration or references changed since the experiments')
    reference = {row['id']: row for row in demo['frames']}
    frames = args.frames or list(reference)
    if len(frames) != len(set(frames)) or not set(frames) <= reference.keys():
        parser.error('Select distinct frame IDs from the published demo')
    policies = comparison['combined_policies']
    ped = policies['Pedestrian']
    threshold = scores['holdout']['modes'][MODE]['rule']['fused_score_min']
    selected = margin['holdout']['rules']['no_extra_fp']['rule']
    rule = tuple(selected[key] for key in RULE_FIELDS)
    vetoes = {}
    for item in conflicts['holdout']['rules']['no_extra_fp']['vetoed_boxes']:
        vetoes.setdefault(item['frame'], []).append(item['prediction_index'])
    variant = comparison['selected_alternative']
    rules = {BASELINE: None, variant: comparison['rules'][variant]}
    references = {}
    for name in rules:
        _, saved, ids, fingerprint = load_split('holdout', SOURCE/f'holdout_{name}.pkl')
        if fingerprint != comparison['holdout']['results'][name]['predictions_sha256']:
            raise ValueError(f'{name} prediction cache changed')
        references[name] = dict(zip(ids, saved, strict=True))
    dimensions = training_dimensions(ids)
    torch.set_num_threads(4)
    model, datasets = setup()
    dataset = datasets['holdout']
    records = []
    with TemporaryDirectory(prefix='song-three-class-acceptance-') as folder, torch.inference_mode():
        camera_output = Path(folder)/'camera'
        subprocess.run([str(args.yolo_python), str(TOOLS/'predict_yolo_three_class_splits.py'),
                        '--output', str(camera_output), '--holdout-frames', *frames], check=True)
        generated = json.loads((camera_output/'holdout.json').read_text())
        if generated['weights_sha256'] != cached['weights_sha256'] or list(generated['frames']) != frames:
            raise ValueError('Fresh YOLO output used a different model or frame list')
        for frame, yolo in generated['frames'].items():
            expected = reference[frame]
            compare_camera(yolo, cached['frames'][frame])
            image = DATA/'training/image_2'/f'{frame}.png'
            pixels = cv2.imread(str(image))
            shape = (expected['height'], expected['width'])
            if pixels is None or pixels.shape[:2] != shape or digest(image) != expected['image_sha256']:
                raise ValueError(f'Image changed for {frame}')
            predictions, calib = run_pointpillars(model, dataset, frame, shape, rules)
            for name, prediction in predictions.items():
                if not same_predictions(prediction, references[name][frame]):
                    raise ValueError(f'Fresh PointPillars output differs for {frame}, {name}')
            raw = predictions[BASELINE]
            union = merge_frame(raw, predictions[variant])
            evidence = camera_overlap(union['bbox'], union['name'], yolo, score_weighted=True)
            fusion = prepare_fusion_frame(union, len(raw['name']), policies, evidence)
            before, gap, origins, allowed = score_gate_inputs(fusion, union['score'], evidence, union['name'], ped, threshold)
            extra = relaxed_candidates(gap, union['location'][:, 2], evidence, origins, allowed, rule)
            indexes = np.flatnonzero(extra)
            veto = indexes[cyclist_support(union['bbox'][indexes], yolo) > evidence[indexes]]
            if veto.tolist() != sorted(vetoes.get(frame, [])):
                raise ValueError(f'Class conflict decision differs for {frame}')
            extra[veto] = False
            adjusted = resize_pedestrians(union, {'image': {'image_shape': shape}}, dimensions, (0., 0., ped['length_blend']))
            detections = read_detections(adjusted, calib, shape[1], shape[0])
            for name, mask in (('pedestrian_base', before), ('pedestrian_recovery', before | extra)):
                rows = [{**detections[i], 'camera_match': bool(evidence[i] > 0.), 'recovered': bool(extra[i])}
                        for i in np.flatnonzero(mask)]
                compare_demo(rows, expected[name])
            records.append({'frame': frame, 'yolo_count': len(yolo), 'pointpillars_count': len(raw['name']),
                            'base_count': int(before.sum()), 'added_pedestrians': int(extra.sum()),
                            'cyclist_veto_count': len(veto)})
            print(f'[PASS] {frame}: 2D={len(yolo)}, 3D={int(before.sum())}, added={int(extra.sum())}, vetoed={len(veto)}',
                  flush=True)
    write_report(args.output, {'status': 'passed', 'device': 'cpu', 'frame_count': len(records), 'frames': records,
                               'inputs_sha256': {'pointpillars': digest(CHECKPOINT), 'yolo': digest(WEIGHTS),
                                                 'pointpillars_config': digest(MODEL_CONFIG),
                                                 'demo_reference': digest(DEMO),
                                                 'score_margin': digest(MARGIN_REPORT),
                                                 'cyclist_conflicts': digest(conflict_path)}})


if __name__ == '__main__':
    main()
