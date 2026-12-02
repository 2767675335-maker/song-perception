#!/usr/bin/env python3
# -*- coding: utf-8 -*-

from __future__ import annotations

import argparse
import shutil
from pathlib import Path

import yaml

PROJECT_ROOT = Path(__file__).resolve().parents[1]


def load_yaml(path: Path) -> dict:
    with path.open('r', encoding='utf-8') as handle:
        return yaml.safe_load(handle) or {}


def dump_yaml(path: Path, content: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open('w', encoding='utf-8') as handle:
        yaml.safe_dump(content, handle, allow_unicode=True, sort_keys=False, default_flow_style=False)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description='为 Song 项目准备 OpenPCDet 接入层')
    parser.add_argument('--openpcdet-root', type=Path, default=PROJECT_ROOT / 'external/OpenPCDet', help='OpenPCDet 仓库根目录')
    parser.add_argument('--force', action='store_true', help='已存在符号链接或配置时强制覆盖')
    return parser.parse_args()


def ensure_openpcdet_layout(openpcdet_root: Path) -> None:
    required = [
        openpcdet_root / 'tools/train.py',
        openpcdet_root / 'tools/test.py',
        openpcdet_root / 'pcdet',
    ]
    missing = [str(path) for path in required if not path.exists()]
    if missing:
        raise FileNotFoundError('OpenPCDet 目录不完整，缺少: ' + ', '.join(missing))


def relink(target: Path, source: Path, force: bool) -> None:
    if target.is_symlink() or target.is_file():
        if force or not target.exists() or target.resolve() != source.resolve():
            target.unlink(missing_ok=True)
        else:
            return
    elif target.exists():
        if not force:
            return
        shutil.rmtree(target)
    target.symlink_to(source.resolve())


def attach_dataset(openpcdet_root: Path, force: bool) -> list[tuple[Path, Path]]:
    local = load_yaml(PROJECT_ROOT / 'configs/dataset/kitti_pointpillars.yaml')
    source_root = Path(local['dataset']['root_dir'])
    if not source_root.is_absolute():
        source_root = PROJECT_ROOT / source_root
    target_root = openpcdet_root / 'data/kitti'
    target_root.mkdir(parents=True, exist_ok=True)

    pairs = [
        (target_root / 'training', source_root / 'training'),
        (target_root / 'ImageSets', source_root / 'ImageSets'),
    ]
    linked = []
    for target, source in pairs:
        source.mkdir(parents=True, exist_ok=True)
        relink(target, source, force)
        linked.append((target, source))
    return linked


def build_dataset_config(local_dataset_cfg: dict, openpcdet_root: Path = PROJECT_ROOT / "external/OpenPCDet") -> dict:
    point_cloud = local_dataset_cfg.get('point_cloud', {})
    features = local_dataset_cfg.get('features', {})
    return {
        'DATASET': 'KittiDataset',
        'DATA_PATH': str((openpcdet_root / 'data/kitti').resolve()),
        'CLASS_NAMES': local_dataset_cfg.get('dataset', {}).get('class_names', ['Car']),
        'POINT_CLOUD_RANGE': point_cloud.get('range', [0, -39.68, -3, 69.12, 39.68, 1]),
        'DATA_SPLIT': {'train': local_dataset_cfg.get('dataset', {}).get('train_split', 'train'),
                       'test': local_dataset_cfg.get('dataset', {}).get('val_split', 'val')},
        'INFO_PATH': {'train': ['kitti_infos_train.pkl'], 'test': ['kitti_infos_val.pkl']},
        'GET_ITEM_LIST': ['points'],
        'FOV_POINTS_ONLY': True,
        'DATA_AUGMENTOR': {
            'DISABLE_AUG_LIST': ['placeholder'],
            'AUG_CONFIG_LIST': [
                {
                    'NAME': 'gt_sampling',
                    'USE_ROAD_PLANE': False,
                    'DB_INFO_PATH': ['kitti_dbinfos_train.pkl'],
                    'PREPARE': {'filter_by_min_points': ['Car:5'], 'filter_by_difficulty': [-1]},
                    'SAMPLE_GROUPS': ['Car:15'],
                    'NUM_POINT_FEATURES': int(features.get('use_dim', 4)),
                    'DATABASE_WITH_FAKELIDAR': False,
                    'REMOVE_EXTRA_WIDTH': [0.0, 0.0, 0.0],
                    'LIMIT_WHOLE_SCENE': False,
                },
                {'NAME': 'random_world_flip', 'ALONG_AXIS_LIST': ['x']},
                {'NAME': 'random_world_rotation', 'WORLD_ROT_ANGLE': [-0.78539816, 0.78539816]},
                {'NAME': 'random_world_scaling', 'WORLD_SCALE_RANGE': [0.95, 1.05]},
            ],
        },
        'POINT_FEATURE_ENCODING': {
            'encoding_type': features.get('point_feature_encoding', 'absolute_coordinates_encoding'),
            'used_feature_list': ['x', 'y', 'z', 'intensity'],
            'src_feature_list': ['x', 'y', 'z', 'intensity'],
        },
        'DATA_PROCESSOR': [
            {'NAME': 'mask_points_and_boxes_outside_range', 'REMOVE_OUTSIDE_BOXES': True},
            {'NAME': 'shuffle_points', 'SHUFFLE_ENABLED': {'train': True, 'test': False}},
            {
                'NAME': 'transform_points_to_voxels',
                'VOXEL_SIZE': point_cloud.get('voxel_size', [0.16, 0.16, 4.0]),
                'MAX_POINTS_PER_VOXEL': point_cloud.get('max_points_per_voxel', 32),
                'MAX_NUMBER_OF_VOXELS': point_cloud.get('max_voxels', {'train': 16000, 'test': 40000}),
            },
        ],
    }


def build_model_config(local_dataset_cfg: dict, local_model_cfg: dict, local_train_cfg: dict, dataset_cfg_path: Path) -> dict:
    dataset = local_dataset_cfg.get('dataset', {})
    model = local_model_cfg.get('model', {})
    vfe = model.get('vfe', {})
    backbone = model.get('backbone_2d', {})
    dense_head = model.get('dense_head', {})
    post = local_model_cfg.get('post_processing', {})
    runtime = local_train_cfg.get('runtime', {})
    optimizer = local_train_cfg.get('optimizer', {})

    class_names = dataset.get('class_names', ['Car'])
    return {
        'CLASS_NAMES': class_names,
        'DATA_CONFIG': {'_BASE_CONFIG_': str(dataset_cfg_path.resolve())},
        'MODEL': {
            'NAME': model.get('name', 'PointPillar'),
            'VFE': {
                'NAME': vfe.get('name', 'PillarVFE'),
                'WITH_DISTANCE': vfe.get('with_distance', False),
                'USE_ABSLOTE_XYZ': vfe.get('use_absolute_xyz', True),
                'USE_NORM': vfe.get('use_norm', True),
                'NUM_FILTERS': vfe.get('num_filters', [64]),
            },
            'MAP_TO_BEV': {'NAME': 'PointPillarScatter', 'NUM_BEV_FEATURES': 64},
            'BACKBONE_2D': {
                'NAME': backbone.get('name', 'BaseBEVBackbone'),
                'LAYER_NUMS': backbone.get('layer_nums', [3, 5, 5]),
                'LAYER_STRIDES': backbone.get('layer_strides', [2, 2, 2]),
                'NUM_FILTERS': backbone.get('num_filters', [64, 128, 256]),
                'UPSAMPLE_STRIDES': backbone.get('upsample_strides', [1, 2, 4]),
                'NUM_UPSAMPLE_FILTERS': backbone.get('num_upsample_filters', [128, 128, 128]),
            },
            'DENSE_HEAD': {
                'NAME': dense_head.get('name', 'AnchorHeadSingle'),
                'CLASS_AGNOSTIC': False,
                'USE_DIRECTION_CLASSIFIER': dense_head.get('use_direction_classifier', True),
                'DIR_OFFSET': dense_head.get('dir_offset', 0.78539),
                'DIR_LIMIT_OFFSET': dense_head.get('dir_limit_offset', 0.0),
                'NUM_DIR_BINS': dense_head.get('num_dir_bins', 2),
                'ANCHOR_GENERATOR_CONFIG': [
                    {
                        'class_name': 'Car',
                        'anchor_sizes': [[3.9, 1.6, 1.56]],
                        'anchor_rotations': [0, 1.57],
                        'anchor_bottom_heights': [-1.78],
                        'align_center': False,
                        'feature_map_stride': 2,
                        'matched_threshold': 0.6,
                        'unmatched_threshold': 0.45,
                    }
                ],
                'TARGET_ASSIGNER_CONFIG': {
                    'NAME': 'AxisAlignedTargetAssigner',
                    'POS_FRACTION': -1.0,
                    'SAMPLE_SIZE': 512,
                    'NORM_BY_NUM_EXAMPLES': False,
                    'MATCH_HEIGHT': False,
                    'BOX_CODER': 'ResidualCoder',
                },
                'LOSS_CONFIG': {
                    'LOSS_WEIGHTS': {
                        'cls_weight': 1.0,
                        'loc_weight': 2.0,
                        'dir_weight': 0.2,
                        'code_weights': [1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0],
                    }
                },
            },
            'POST_PROCESSING': {
                'RECALL_THRESH_LIST': post.get('recall_thresh_list', [0.3, 0.5, 0.7]),
                'SCORE_THRESH': post.get('score_thresh', 0.1),
                'OUTPUT_RAW_SCORE': False,
                'EVAL_METRIC': 'kitti',
                'NMS_CONFIG': {
                    'MULTI_CLASSES_NMS': False,
                    'NMS_TYPE': 'nms_gpu',
                    'NMS_THRESH': post.get('nms_thresh', 0.01),
                    'NMS_PRE_MAXSIZE': 4096,
                    'NMS_POST_MAXSIZE': 500,
                },
            },
        },
        'OPTIMIZATION': {
            'BATCH_SIZE_PER_GPU': runtime.get('batch_size', 4),
            'NUM_EPOCHS': runtime.get('epochs', 80),
            'OPTIMIZER': optimizer.get('name', 'adam_onecycle'),
            'LR': optimizer.get('lr', 0.003),
            'WEIGHT_DECAY': optimizer.get('weight_decay', 0.01),
            'MOMENTUM': 0.9,
            'MOMS': [0.95, 0.85],
            'PCT_START': 0.4,
            'DIV_FACTOR': 10,
            'DECAY_STEP_LIST': [35, 45],
            'LR_DECAY': 0.1,
            'LR_CLIP': 0.0000001,
            'LR_WARMUP': False,
            'WARMUP_EPOCH': 1,
            'GRAD_NORM_CLIP': 10,
            'USE_AMP': False,
        },
    }


def main() -> None:
    args = parse_args()
    ensure_openpcdet_layout(args.openpcdet_root)

    local_dataset_cfg = load_yaml(PROJECT_ROOT / 'configs/dataset/kitti_pointpillars.yaml')
    local_model_cfg = load_yaml(PROJECT_ROOT / 'configs/model/pointpillars_car.yaml')
    local_train_cfg = load_yaml(PROJECT_ROOT / 'configs/train/pointpillars_train.yaml')

    dataset_cfg_path = args.openpcdet_root / 'tools/cfgs/dataset_configs/song_kitti_dataset.yaml'
    model_cfg_path = args.openpcdet_root / 'tools/cfgs/custom_models/song_pointpillar_car.yaml'
    dataset_cfg_path.parent.mkdir(parents=True, exist_ok=True)
    model_cfg_path.parent.mkdir(parents=True, exist_ok=True)

    dump_yaml(dataset_cfg_path, build_dataset_config(local_dataset_cfg, args.openpcdet_root))
    dump_yaml(model_cfg_path, build_model_config(local_dataset_cfg, local_model_cfg, local_train_cfg, dataset_cfg_path))
    linked = attach_dataset(args.openpcdet_root, args.force)

    print(f'[dataset_cfg] {dataset_cfg_path}')
    print(f'[model_cfg] {model_cfg_path}')
    for target, source in linked:
        print(f'[data_link] {target} -> {source.resolve()}')
    print('[next] cd ' + str(args.openpcdet_root))
    print('[next] python -m pcdet.datasets.kitti.kitti_dataset create_kitti_infos ' + str(dataset_cfg_path))


if __name__ == '__main__':
    main()
