#!/usr/bin/env python3
"""Train SECOND + PointPainting (8-channel float32 COCO YOLOv8s-seg masks + Dropout + Jitter).

Non-controlled comparison run (bs=4 AMP, max_lr=3e-3, car+bus+truck mapping, 20% dropout + 30% jitter).
Evaluates ONLY on Validation split at milestones {40, 60, 70, 80} and never accesses Holdout.
"""
from __future__ import annotations

import argparse
import copy
import datetime
import json
import os
import random
import sys
import time
from pathlib import Path

import numpy as np
import yaml

ROOT = Path(__file__).resolve().parents[1]
DEFAULT_PAINTED_DATA = ROOT / 'outputs/three_class/upgrade_v2/painted_kitti_float32'
DEFAULT_BASE_YAML = ROOT / 'configs/second_pointpainting_float32.yaml'
DEFAULT_OUT_DIR = ROOT / 'outputs/three_class/upgrade_v2/pointpainting_second_bs4_amp_seed666'

CLASSES = ['Car', 'Pedestrian', 'Cyclist']
POINT_FEATURES_8 = ['x', 'y', 'z', 'intensity', 'p_car', 'p_ped', 'p_cyc', 'p_bg']


def apply_float32_painting_aug(
    pts_8ch: np.ndarray,
    drop_prob: float = 0.20,
    jitter_prob: float = 0.30,
    rng: np.random.Generator | None = None,
) -> np.ndarray:
    """Apply whole-frame painting dropout or mild confidence scaling while maintaining [0, 1] & p_bg consistency."""
    if len(pts_8ch) == 0 or pts_8ch.shape[1] != 8:
        return pts_8ch
    r = float(rng.random()) if rng is not None else float(np.random.rand())
    out = pts_8ch.copy()
    if r < drop_prob:
        out[:, 4:7] = 0.0
        out[:, 7] = 1.0
    elif r < drop_prob + jitter_prob:
        scale = float(rng.uniform(0.80, 1.05)) if rng is not None else float(np.random.uniform(0.80, 1.05))
        out[:, 4:7] = np.clip(out[:, 4:7] * np.float32(scale), 0.0, 1.0)
        out[:, 7] = np.clip(1.0 - out[:, 4:7].max(axis=1), 0.0, 1.0)
    return out


def build_second_configs(
    base_yaml: Path | None = DEFAULT_BASE_YAML,
    data_root: Path = DEFAULT_PAINTED_DATA,
    dataset_yaml: Path | None = None,
) -> tuple[dict, dict]:
    """Build SECOND 8-channel float32 DATA_CONFIG and MODEL dicts from YAML or canonical defaults."""
    if base_yaml is not None and base_yaml.is_file():
        base = yaml.safe_load(base_yaml.read_text(encoding='utf-8'))
        if '_BASE_CONFIG_' in base.get('DATA_CONFIG', {}) and dataset_yaml is not None and dataset_yaml.is_file():
            ds_cfg = yaml.safe_load(dataset_yaml.read_text(encoding='utf-8'))
            for k, v in base['DATA_CONFIG'].items():
                if k != '_BASE_CONFIG_':
                    ds_cfg[k] = copy.deepcopy(v)
        else:
            ds_cfg = copy.deepcopy(base['DATA_CONFIG'])
            ds_cfg.pop('_BASE_CONFIG_', None)
        model_cfg = copy.deepcopy(base['MODEL'])
    else:
        ds_cfg = {
            'DATASET': 'KittiDataset', 'CLASS_NAMES': list(CLASSES),
            'POINT_CLOUD_RANGE': [0.0, -40.0, -3.0, 70.4, 40.0, 1.0],
            'DATA_SPLIT': {'train': 'train', 'test': 'val'},
            'INFO_PATH': {'train': ['kitti_infos_train.pkl'], 'test': ['kitti_infos_val.pkl']},
            'GET_ITEM_LIST': ['points'], 'FOV_POINTS_ONLY': True,
            'DATA_AUGMENTOR': {'DISABLE_AUG_LIST': ['placeholder'], 'AUG_CONFIG_LIST': [
                {'NAME': 'gt_sampling', 'USE_ROAD_PLANE': False, 'DB_INFO_PATH': ['kitti_dbinfos_train.pkl'],
                 'PREPARE': {'filter_by_min_points': ['Car:5', 'Pedestrian:5', 'Cyclist:5'], 'filter_by_difficulty': [-1]},
                 'SAMPLE_GROUPS': ['Car:15', 'Pedestrian:25', 'Cyclist:15'], 'NUM_POINT_FEATURES': 8,
                 'DATABASE_WITH_FAKELIDAR': False, 'REMOVE_EXTRA_WIDTH': [0.0, 0.0, 0.0], 'LIMIT_WHOLE_SCENE': False},
                {'NAME': 'random_world_flip', 'ALONG_AXIS_LIST': ['x']},
                {'NAME': 'random_world_rotation', 'WORLD_ROT_ANGLE': [-0.78539816, 0.78539816]},
                {'NAME': 'random_world_scaling', 'WORLD_SCALE_RANGE': [0.95, 1.05]},
            ]},
            'DATA_PROCESSOR': [
                {'NAME': 'mask_points_and_boxes_outside_range', 'REMOVE_OUTSIDE_BOXES': True},
                {'NAME': 'shuffle_points', 'SHUFFLE_ENABLED': {'train': True, 'test': False}},
                {'NAME': 'transform_points_to_voxels', 'VOXEL_SIZE': [0.05, 0.05, 0.1],
                 'MAX_POINTS_PER_VOXEL': 5, 'MAX_NUMBER_OF_VOXELS': {'train': 16000, 'test': 40000}},
            ],
        }
        model_cfg = {'NAME': 'SECONDNet', 'VFE': {'NAME': 'MeanVFE'}, 'BACKBONE_3D': {'NAME': 'VoxelBackBone8x'},
                     'MAP_TO_BEV': {'NAME': 'HeightCompression', 'NUM_BEV_FEATURES': 256}}

    ds_cfg['DATA_PATH'] = str(data_root)
    ds_cfg['POINT_FEATURE_ENCODING'] = {
        'encoding_type': 'absolute_coordinates_encoding',
        'used_feature_list': list(POINT_FEATURES_8),
        'src_feature_list': list(POINT_FEATURES_8),
    }
    return ds_cfg, model_cfg


def create_second_dataset(ds_cfg: dict, data_root: Path, training: bool, logger, drop_prob: float = 0.20, jitter_prob: float = 0.30):
    """Instantiate 8-channel float32 KittiDataset lazily."""
    if str(ROOT / 'external/OpenPCDet') not in sys.path:
        sys.path.insert(0, str(ROOT / 'external/OpenPCDet'))
    from easydict import EasyDict
    from pcdet.datasets.kitti.kitti_dataset import KittiDataset

    class PaintedKittiDataset(KittiDataset):
        def __init__(self, *args, **kwargs):
            self.drop_prob = float(kwargs.pop('drop_prob', 0.20))
            self.jitter_prob = float(kwargs.pop('jitter_prob', 0.30))
            super().__init__(*args, **kwargs)

        def get_lidar(self, idx):
            lidar_file = self.root_split_path / 'velodyne' / f'{idx}.bin'
            return np.fromfile(str(lidar_file), dtype=np.float32).reshape(-1, 8)

        def prepare_data(self, data_dict):
            if self.training:
                assert 'gt_boxes' in data_dict
                gt_boxes_mask = np.array([n in self.class_names for n in data_dict['gt_names']], dtype=np.bool_)
                data_dict = self.data_augmentor.forward(data_dict={**data_dict, 'gt_boxes_mask': gt_boxes_mask})
                data_dict['points'] = apply_float32_painting_aug(data_dict['points'], self.drop_prob, self.jitter_prob)
            if data_dict.get('gt_boxes', None) is not None:
                selected = [i for i, n in enumerate(data_dict['gt_names']) if n in self.class_names]
                gt_names = data_dict['gt_names'][selected]
                gt_classes = np.array([self.class_names.index(n) + 1 for n in gt_names], dtype=np.int32)
                data_dict['gt_boxes'] = np.concatenate(
                    (data_dict['gt_boxes'][selected], gt_classes.reshape(-1, 1).astype(np.float32)), axis=1
                )
                if data_dict.get('gt_boxes2d', None) is not None:
                    data_dict['gt_boxes2d'] = data_dict['gt_boxes2d'][selected]
            if data_dict.get('points', None) is not None:
                data_dict = self.point_feature_encoder.forward(data_dict)
            data_dict = self.data_processor.forward(data_dict=data_dict)
            if self.training and len(data_dict['gt_boxes']) == 0:
                return self.__getitem__(np.random.randint(self.__len__()))
            data_dict.pop('gt_names', None)
            return data_dict

    return PaintedKittiDataset(
        dataset_cfg=EasyDict(ds_cfg), class_names=CLASSES, root_path=data_root,
        training=training, logger=logger, drop_prob=drop_prob, jitter_prob=jitter_prob,
    )


def evaluate_val(model, val_ds, val_loader) -> dict:
    import torch
    from pcdet.models import load_data_to_gpu
    model.eval()
    det_annos = []
    with torch.inference_mode():
        for batch in val_loader:
            load_data_to_gpu(batch)
            with torch.amp.autocast('cuda', enabled=True):
                pred_dicts, _ = model(batch)
            det_annos.extend(val_ds.generate_prediction_dicts(batch, pred_dicts, CLASSES))
    result_str, result_dict = val_ds.evaluation(det_annos, CLASSES, eval_metric='kitti')
    model.train()
    return {
        'Car_3d_mod': round(float(result_dict.get('Car_3d/moderate_R40', 0.0)), 4),
        'Car_bev_mod': round(float(result_dict.get('Car_bev/moderate_R40', 0.0)), 4),
        'Ped_3d_mod': round(float(result_dict.get('Pedestrian_3d/moderate_R40', 0.0)), 4),
        'Ped_bev_mod': round(float(result_dict.get('Pedestrian_bev/moderate_R40', 0.0)), 4),
        'Cyc_3d_mod': round(float(result_dict.get('Cyclist_3d/moderate_R40', 0.0)), 4),
        'Cyc_bev_mod': round(float(result_dict.get('Cyclist_bev/moderate_R40', 0.0)), 4),
        'mAP_3d_mod': round((
            float(result_dict.get('Car_3d/moderate_R40', 0.0))
            + float(result_dict.get('Pedestrian_3d/moderate_R40', 0.0))
            + float(result_dict.get('Cyclist_3d/moderate_R40', 0.0))
        ) / 3.0, 4),
        'raw_report': result_str,
    }


def save_ckpt_atomic(state: dict, path: Path):
    import torch
    tmp = path.with_suffix('.pth.tmp')
    torch.save(state, str(tmp))
    os.replace(str(tmp), str(path))


def train(args: argparse.Namespace):
    import torch
    from easydict import EasyDict
    from torch.utils.data import DataLoader
    sys.path.insert(0, str(ROOT / 'external/OpenPCDet'))
    from pcdet.models import build_network, load_data_to_gpu
    from pcdet.utils.common_utils import create_logger

    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    torch.cuda.manual_seed_all(args.seed)

    out_dir, ckpt_dir = args.out_dir, args.out_dir / 'ckpt'
    out_dir.mkdir(parents=True, exist_ok=True)
    ckpt_dir.mkdir(parents=True, exist_ok=True)
    logger = create_logger(log_file=str(out_dir / 'train.log'))
    ds_cfg, model_cfg = build_second_configs(args.base_yaml, args.data_root)
    (out_dir / 'pointpainting_second.yaml').write_text(
        yaml.safe_dump({'CLASS_NAMES': CLASSES, 'DATA_CONFIG': ds_cfg, 'MODEL': model_cfg}, sort_keys=False), encoding='utf-8'
    )
    train_ds = create_second_dataset(ds_cfg, args.data_root, True, logger, args.drop_prob, args.jitter_prob)
    val_ds = create_second_dataset(ds_cfg, args.data_root, False, logger, 0.0, 0.0)
    train_loader = DataLoader(train_ds, batch_size=args.batch_size, pin_memory=True, num_workers=args.workers,
                              shuffle=True, collate_fn=train_ds.collate_batch, drop_last=True, persistent_workers=True)
    val_loader = DataLoader(val_ds, batch_size=4, pin_memory=True, num_workers=2, shuffle=False, collate_fn=val_ds.collate_batch)

    model = build_network(model_cfg=EasyDict(model_cfg), num_class=len(CLASSES), dataset=train_ds).cuda()
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.max_lr / 10.0, weight_decay=0.01, betas=(0.9, 0.99))
    scheduler = torch.optim.lr_scheduler.OneCycleLR(
        optimizer, max_lr=args.max_lr, total_steps=len(train_loader) * args.epochs,
        pct_start=0.4, div_factor=10.0, final_div_factor=1e4, anneal_strategy='cos',
    )
    scaler = torch.amp.GradScaler('cuda', enabled=True)

    start_epoch, history, prior_elapsed_h = 0, [], 0.0
    latest_ckpt, hist_path = ckpt_dir / 'latest.pth', out_dir / 'metrics_history.json'
    if latest_ckpt.is_file():
        ck = torch.load(str(latest_ckpt), map_location='cuda', weights_only=False)
        model.load_state_dict(ck['model_state'])
        optimizer.load_state_dict(ck['optimizer_state'])
        scheduler.load_state_dict(ck['scheduler_state'])
        scaler.load_state_dict(ck['scaler_state'])
        start_epoch = int(ck['epoch'])
        if hist_path.is_file():
            history = [r for r in json.loads(hist_path.read_text(encoding='utf-8')) if int(r.get('epoch', 0)) <= start_epoch]
        prior_elapsed_h = sum(float(r.get('epoch_sec', 0.0)) for r in history) / 3600.0

    t_start, nan_skips = time.monotonic(), 0
    for epoch in range(start_epoch + 1, args.epochs + 1):
        model.train()
        ep_t0, ep_losses = time.monotonic(), []
        torch.cuda.reset_peak_memory_stats()
        for batch in train_loader:
            load_data_to_gpu(batch)
            optimizer.zero_grad(set_to_none=True)
            with torch.amp.autocast('cuda', enabled=True):
                ret_dict, _, _ = model(batch)
                loss = ret_dict['loss'].mean()
            if not torch.isfinite(loss):
                nan_skips += 1
                continue
            scaler.scale(loss).backward()
            scaler.unscale_(optimizer)
            torch.nn.utils.clip_grad_norm_(model.parameters(), 10.0)
            scaler.step(optimizer)
            scaler.update()
            scheduler.step()
            ep_losses.append(float(loss.detach().cpu()))

        ep_sec = time.monotonic() - ep_t0
        rec = {
            'epoch': epoch, 'mean_loss': round(float(np.mean(ep_losses)), 4),
            'lr': round(float(optimizer.param_groups[0]['lr']), 6), 'epoch_sec': round(ep_sec, 1),
            'peak_vram_mb': round(torch.cuda.max_memory_allocated() / (1024 * 1024), 1), 'nan_skips': nan_skips,
        }
        state = {'epoch': epoch, 'model_state': model.state_dict(), 'optimizer_state': optimizer.state_dict(),
                 'scheduler_state': scheduler.state_dict(), 'scaler_state': scaler.state_dict()}
        save_ckpt_atomic(state, latest_ckpt)
        if epoch in {20, 40, 60, 70, 75, 80}:
            save_ckpt_atomic(state, ckpt_dir / f'checkpoint_epoch_{epoch}.pth')
        if epoch in {40, 60, 70, 80}:
            val_res = evaluate_val(model, val_ds, val_loader)
            rec['val'] = {k: v for k, v in val_res.items() if k != 'raw_report'}
            (out_dir / f'val_report_ep{epoch}.txt').write_text(val_res['raw_report'], encoding='utf-8')
        history.append(rec)
        hist_path.write_text(json.dumps(history, ensure_ascii=False, indent=2) + '\n', encoding='utf-8')
        elapsed_h = prior_elapsed_h + (time.monotonic() - t_start) / 3600.0
        eta_h = (ep_sec * (args.epochs - epoch)) / 3600.0
        status = {'status': 'complete' if epoch == args.epochs else 'training',
                  'updated_at': datetime.datetime.now().isoformat(timespec='seconds'),
                  'epoch': epoch, 'total_epochs': args.epochs, 'elapsed_hours': round(elapsed_h, 2),
                  'eta_hours': round(eta_h, 2), 'latest': rec}
        (out_dir / 'status.json').write_text(json.dumps(status, ensure_ascii=False, indent=2) + '\n', encoding='utf-8')


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--data-root', type=Path, default=DEFAULT_PAINTED_DATA)
    ap.add_argument('--base-yaml', type=Path, default=DEFAULT_BASE_YAML)
    ap.add_argument('--out-dir', type=Path, default=DEFAULT_OUT_DIR)
    ap.add_argument('--batch-size', type=int, default=4)
    ap.add_argument('--epochs', type=int, default=80)
    ap.add_argument('--max-lr', type=float, default=0.003)
    ap.add_argument('--drop-prob', type=float, default=0.20)
    ap.add_argument('--jitter-prob', type=float, default=0.30)
    ap.add_argument('--workers', type=int, default=4)
    ap.add_argument('--seed', type=int, default=666)
    return ap.parse_args(argv)


if __name__ == '__main__':
    train(parse_args())
