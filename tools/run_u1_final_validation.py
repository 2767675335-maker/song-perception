#!/usr/bin/env python3
"""Refit and compare U1 + YOLO11m using the aligned PointPainting cache."""

import argparse
import hashlib
import json
import os
from pathlib import Path
import pickle
import subprocess
import sys
import tempfile

from evaluate_u1_val_fusion import (
    DEFAULT_BASE_YAML, DEFAULT_CKPT, DEFAULT_DATA, DEFAULT_PLANB_VAL,
    DEFAULT_TR_CAM, DEFAULT_VAL_CAM, DEFAULT_YOLO_W, ROOT,
)


UPGRADE = ROOT / 'outputs/three_class/upgrade_v2'
CACHE = UPGRADE / 'u1_uint8_labels_84216'
CACHE_MANIFEST = UPGRADE / 'u1_uint8_labels_84216_manifest.json'
VERIFIED_VAL = UPGRADE / 'u1_painting_84216_val.vSQkVnme'
WINDOWS = ROOT / 'outputs/three_class/final_selection/u1_val_fusion_summary.json'
SEG = UPGRADE / 'weights/yolov8s-seg.pt'


def read_json(path):
    return json.loads(path.read_text(encoding='utf-8'))


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def check_inputs():
    expected = {'status': 'complete', 'mode': 'uint8', 'ultralytics_version': '8.4.216',
                'imgsz': 1024, 'conf_thresh_all_classes': 0.15}
    manifest = read_json(CACHE_MANIFEST)
    if any(manifest[key] != value for key, value in expected.items()):
        raise ValueError('The new cache manifest does not match the verified painting configuration')
    for line in (VERIFIED_VAL / 'inputs.sha256').read_text().splitlines():
        fingerprint, path = line.split('  ', 1)
        if digest(ROOT / path) != fingerprint:
            raise ValueError(f'Verified Val input changed: {path}')

    camera_train, camera_val = map(read_json, (DEFAULT_TR_CAM, DEFAULT_VAL_CAM))
    val_ids = (DEFAULT_DATA / 'ImageSets/val.txt').read_text().split()
    train_ids = (DEFAULT_DATA / 'ImageSets/train.txt').read_text().split()
    train_subset = list(camera_train['frames'])
    with (DEFAULT_DATA / 'kitti_infos_val.pkl').open('rb') as stream:
        val_info_ids = [row['point_cloud']['lidar_idx'] for row in pickle.load(stream)]
    if (len(set(val_ids)) != 1218 or val_info_ids != val_ids
            or set(camera_val['frames']) != set(val_ids)):
        raise ValueError('Validation frames do not match the planned split')
    if len(train_subset) != 880 or not set(train_subset) <= set(train_ids) or set(train_subset) & set(val_ids):
        raise ValueError('The camera proposals must use the planned 880 training frames')
    camera_hash = digest(DEFAULT_YOLO_W)
    for split, packet in (('train', camera_train), ('val', camera_val)):
        if packet['split'] != split or packet['imgsz'] != 1024 or packet['weights_sha256'] != camera_hash:
            raise ValueError(f'{split} camera predictions do not match YOLO11m@1024')

    source = CACHE / 'velodyne_u8'
    for frame in train_subset + val_ids:
        cache_path = source / f'{frame}.u8'
        cloud = DEFAULT_DATA / 'training/velodyne' / f'{frame}.bin'
        if cache_path.stat().st_size * 16 != cloud.stat().st_size:
            raise ValueError(f'The painting cache does not match the point cloud for {frame}')
    for frame in val_ids:
        name = f'{frame}.u8'
        if (source / name).read_bytes() != (VERIFIED_VAL / 'new_cache/velodyne_u8' / name).read_bytes():
            raise ValueError(f'Painting for {frame} differs from the verified Val cache')
    return train_subset, val_ids


def compare(linux, windows):
    comparisons = {}
    for name, report in (('linux_u1_yolo11m', linux), ('windows_u1_yolov8s', windows)):
        pedestrian = report['val_winner']['val']
        comparisons[name] = {
            'fixed_car_cyclist': report['val_3class_comparison']['u1_fused_val_fixed_cc'],
            'tuned_car_cyclist': report['val_3class_comparison']['u1_fused_val_tuned_cc'],
            'pedestrian': pedestrian,
        }
    tuned = comparisons['linux_u1_yolo11m']['tuned_car_cyclist']
    ped = comparisons['linux_u1_yolo11m']['pedestrian']
    checks = {
        'val_fp_at_most_244': ped['fp'] <= 244,
        'car_ap_at_least_81_15': tuned['Car_3d'] >= 81.15,
        'cyclist_ap_at_least_76_82': tuned['Cyc_3d'] >= 76.82,
        'map_at_least_77_68': tuned['mAP_3d'] >= 77.68,
        'map_at_least_77_50_and_ped_ap_above_70_07_and_tp_at_least_835':
            tuned['mAP_3d'] >= 77.50 and ped['3d_ap_r40_percent'] > 70.07 and ped['tp'] >= 835,
    }
    meets_budget = (checks['val_fp_at_most_244'] and checks['car_ap_at_least_81_15']
                    and checks['cyclist_ap_at_least_76_82'])
    meets_accuracy = (checks['map_at_least_77_68']
                      or checks['map_at_least_77_50_and_ped_ap_above_70_07_and_tp_at_least_835'])
    passed = meets_budget and meets_accuracy
    result = {
        'split': 'val', 'frames': 1218, 'comparisons': comparisons, 'checks': checks,
        'winner': 'linux_u1_yolo11m' if passed else 'windows_u1_yolov8s',
    }
    if passed:
        result['linux_policy'] = {
            'car_cyclist_weights': linux['s1_car_cyc']['u1_fused_car_cyc_val_tuned_weights'],
            'pedestrian_ranking': {key: value for key, value in linux['ranking_val_best']['rule'].items()
                                   if key != 'score_threshold'},
            'pedestrian_geometry': {key: linux['val_winner'][key] for key in ('box_fit', 'blend', 'L', 'W')},
            'pedestrian_score_threshold': linux['val_winner']['val_th'],
        }
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--check', action='store_true', help='Check inputs without starting inference')
    args = parser.parse_args()
    train_ids, val_ids = check_inputs()
    windows = read_json(WINDOWS)
    print(f'[inputs] {len(train_ids)} train frames and {len(val_ids)} verified Val frames', flush=True)
    if args.check:
        return

    import torch

    if not torch.cuda.is_available():
        raise SystemExit('CUDA is unavailable. Run this command in the Linux terminal with GPU access.')
    out = Path(tempfile.mkdtemp(prefix='u1_yolo11m_84216_val.', dir=UPGRADE))
    print(f'[output] {out}', flush=True)
    scoped_cache = out / 'painting' / 'velodyne_u8'
    scoped_cache.mkdir(parents=True)
    for frame in train_ids + val_ids:
        name = f'{frame}.u8'
        (scoped_cache / name).symlink_to(CACHE / 'velodyne_u8' / name)
    env = dict(os.environ, PYTHONDONTWRITEBYTECODE='1', YOLO_CONFIG_DIR=str(out / 'ultralytics'))
    command = [
        sys.executable, '-B', str(ROOT / 'tools/evaluate_u1_val_fusion.py'),
        '--out-dir', str(out), '--u8-root', str(scoped_cache.parent),
    ]
    for stage in ('export', 'train-refiner', 'eval-val'):
        print(f'[stage] {stage}', flush=True)
        subprocess.run([*command, '--stage', stage], cwd=ROOT, env=env, check=True)

    summary = out / 'u1_val_fusion_summary.json'
    result = compare(read_json(summary), windows)
    inputs = (DEFAULT_CKPT, DEFAULT_BASE_YAML, SEG, CACHE_MANIFEST, DEFAULT_YOLO_W,
              DEFAULT_TR_CAM, DEFAULT_VAL_CAM, DEFAULT_PLANB_VAL, WINDOWS,
              ROOT / 'tools/evaluate_u1_val_fusion.py',
              DEFAULT_DATA / 'ImageSets/train.txt', DEFAULT_DATA / 'ImageSets/val.txt',
              DEFAULT_DATA / 'kitti_infos_train.pkl', DEFAULT_DATA / 'kitti_infos_val.pkl',
              summary, out / 'refiner.pt', out / 'robust_box_fit.json')
    result['sha256'] = {str(path.relative_to(ROOT)): digest(path) for path in inputs}
    result['painting_sha256'] = {frame: digest(scoped_cache / f'{frame}.u8') for frame in train_ids + val_ids}
    report = out / 'selection.json'
    report.write_text(json.dumps(result, indent=2) + '\n', encoding='utf-8')
    print(f'[done] {report}', flush=True)


if __name__ == '__main__':
    main()
