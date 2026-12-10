#!/usr/bin/env python3
"""Train U1: PointPainting (uint8 on-the-fly 4-ch one-hot + Painting Dropout) + PointPillars 0.12 m.

All hyperparameters match Plan B (bs=2, AMP, max_lr=1.5e-3, max_voxels=30000, Ped:25, 80 epochs, seed=666).
Evaluates ONLY on the Validation split at milestones {40, 60, 70, 80} and never accesses Holdout.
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
DEFAULT_DATA = ROOT / 'data/processed/kitti_three_class_seed666'
DEFAULT_U8_ROOT = ROOT / 'outputs/three_class/upgrade_v2/u1_uint8_labels'
DEFAULT_BASE_YAML = ROOT / 'configs/planb_pointpillar_012.yaml'
DEFAULT_OUT_DIR = ROOT / 'outputs/three_class/upgrade_v2/u1_pointpainting_pp012_bs2_amp_seed666'

CLASSES = ['Car', 'Pedestrian', 'Cyclist']
POINT_FEATURES_8 = ['x', 'y', 'z', 'intensity', 'is_car', 'is_ped', 'is_cyc', 'is_bg']

U8_TO_ONEHOT = np.array([
    [0.0, 0.0, 0.0, 1.0],  # 0 = Background
    [1.0, 0.0, 0.0, 0.0],  # 1 = Car
    [0.0, 1.0, 0.0, 0.0],  # 2 = Pedestrian
    [0.0, 0.0, 1.0, 0.0],  # 3 = Cyclist
], dtype=np.float32)


def attach_onehot_from_u8(pts_4ch: np.ndarray, u8_labels: np.ndarray) -> np.ndarray:
    """Expand (N, 4) point cloud and uint8 semantic labels into (N, 8) float32 points."""
    if len(pts_4ch) == 0:
        return np.zeros((0, 8), dtype=np.float32)
    oh = U8_TO_ONEHOT[np.clip(u8_labels, 0, 3)]
    return np.concatenate([pts_4ch.astype(np.float32), oh], axis=1)


def apply_painting_dropout(pts_8ch: np.ndarray, drop_prob: float, rng: np.random.Generator | None = None) -> np.ndarray:
    """With probability drop_prob, zero foreground painting channels and set is_bg=1.0."""
    if len(pts_8ch) == 0 or pts_8ch.shape[1] != 8 or drop_prob <= 0.0:
        return pts_8ch
    r = float(rng.random()) if rng is not None else float(np.random.rand())
    if r < drop_prob:
        out = pts_8ch.copy()
        out[:, 4:7] = 0.0
        out[:, 7] = 1.0
        return out
    return pts_8ch


def build_u1_configs(
    base_yaml: Path = DEFAULT_BASE_YAML,
    data_root: Path = DEFAULT_DATA,
    dataset_yaml: Path | None = None,
) -> tuple[dict, dict]:
    """Build U1 8-channel DATA_CONFIG and MODEL dicts from a Plan B YAML and data root."""
    base = yaml.safe_load(base_yaml.read_text(encoding='utf-8'))
    ds_base_path = dataset_yaml or (data_root / 'configs/dataset.yaml')
    if '_BASE_CONFIG_' in base.get('DATA_CONFIG', {}) and ds_base_path.is_file():
        ds_cfg = yaml.safe_load(ds_base_path.read_text(encoding='utf-8'))
        for k, v in base['DATA_CONFIG'].items():
            if k != '_BASE_CONFIG_':
                ds_cfg[k] = copy.deepcopy(v)
    else:
        ds_cfg = copy.deepcopy(base['DATA_CONFIG'])
        ds_cfg.pop('_BASE_CONFIG_', None)
    ds_cfg['DATA_PATH'] = str(data_root)
    ds_cfg['POINT_FEATURE_ENCODING'] = {
        'encoding_type': 'absolute_coordinates_encoding',
        'used_feature_list': list(POINT_FEATURES_8),
        'src_feature_list': list(POINT_FEATURES_8),
    }
    for aug in ds_cfg.get('DATA_AUGMENTOR', {}).get('AUG_CONFIG_LIST', []):
        if aug.get('NAME') == 'gt_sampling':
            aug['NUM_POINT_FEATURES'] = 4
    model_cfg = copy.deepcopy(base['MODEL'])
    return ds_cfg, model_cfg


def create_u1_dataset(
    ds_cfg: dict,
    data_root: Path,
    u8_root: Path,
    training: bool,
    logger,
    paint_drop_prob: float = 0.20,
    calib_cache_dir: Path | None = None,
):
    """Instantiate the U1PaintedKittiDataset subclass lazily (imports OpenPCDet inside)."""
    if str(ROOT / 'external/OpenPCDet') not in sys.path:
        sys.path.insert(0, str(ROOT / 'external/OpenPCDet'))
    from easydict import EasyDict
    from pcdet.datasets.augmentor.database_sampler import DataBaseSampler
    from pcdet.datasets.kitti.kitti_dataset import KittiDataset
    from pcdet.utils import box_utils

    class U8DataBaseSampler(DataBaseSampler):
        def add_sampled_boxes_to_scene(self, data_dict, sampled_gt_boxes, total_valid_sampled_dict, mv_height=None, sampled_gt_boxes2d=None):
            gt_boxes_mask = data_dict['gt_boxes_mask']
            gt_boxes = data_dict['gt_boxes'][gt_boxes_mask]
            gt_names = data_dict['gt_names'][gt_boxes_mask]
            points = data_dict['points']
            if self.sampler_cfg.get('USE_ROAD_PLANE', False) and mv_height is None:
                sampled_gt_boxes, mv_height = self.put_boxes_on_road_planes(
                    sampled_gt_boxes, data_dict['road_plane'], data_dict['calib']
                )
                data_dict.pop('calib')
                data_dict.pop('road_plane')

            obj_points_list = []
            gt_u8_dir = u8_root / 'gt_database_u8'
            for idx, info in enumerate(total_valid_sampled_dict):
                file_path = self.root_path / 'gt_database' / Path(info['path']).name
                obj_4 = np.fromfile(str(file_path), dtype=np.float32).reshape([-1, 4])
                if obj_4.shape[0] != info['num_points_in_gt']:
                    obj_4 = np.fromfile(str(file_path), dtype=np.float64).reshape(-1, 4).astype(np.float32)
                obj_u8 = np.fromfile(str(gt_u8_dir / f"{Path(info['path']).stem}.u8"), dtype=np.uint8)
                obj_points = attach_onehot_from_u8(obj_4, obj_u8)
                obj_points[:, :3] += info['box3d_lidar'][:3].astype(np.float32)
                if self.sampler_cfg.get('USE_ROAD_PLANE', False):
                    obj_points[:, 2] -= mv_height[idx]
                obj_points_list.append(obj_points)

            obj_points = np.concatenate(obj_points_list, axis=0)
            sampled_gt_names = np.array([x['name'] for x in total_valid_sampled_dict])
            large_sampled_gt_boxes = box_utils.enlarge_box3d(
                sampled_gt_boxes[:, 0:7], extra_width=self.sampler_cfg.REMOVE_EXTRA_WIDTH
            )
            points = box_utils.remove_points_in_boxes3d(points, large_sampled_gt_boxes)
            points = np.concatenate([obj_points[:, :points.shape[-1]], points], axis=0)
            data_dict['gt_boxes'] = np.concatenate([gt_boxes, sampled_gt_boxes], axis=0)
            data_dict['gt_names'] = np.concatenate([gt_names, sampled_gt_names], axis=0)
            data_dict['points'] = points
            if self.sampler_cfg.get('USE_ROAD_PLANE', False):
                data_dict.pop('gt_boxes_mask')
            return data_dict

    class U1PaintedKittiDataset(KittiDataset):
        def __init__(self, *args, **kwargs):
            self.drop_prob = float(kwargs.pop('paint_drop_prob', 0.20))
            super().__init__(*args, **kwargs)
            if self.training and self.data_augmentor is not None:
                for i, aug in enumerate(self.data_augmentor.data_augmentor_queue):
                    if isinstance(aug, DataBaseSampler):
                        self.data_augmentor.data_augmentor_queue[i] = U8DataBaseSampler(
                            root_path=self.root_path, sampler_cfg=aug.sampler_cfg,
                            class_names=self.class_names, logger=self.logger,
                        )

        def get_lidar(self, idx):
            pts4 = np.fromfile(str(self.root_split_path / 'velodyne' / f'{idx}.bin'), dtype=np.float32).reshape(-1, 4)
            u8 = np.fromfile(str(u8_root / 'velodyne_u8' / f'{idx}.u8'), dtype=np.uint8)
            assert len(u8) == len(pts4), f'u8 length mismatch for {idx}: {len(u8)} vs {len(pts4)}'
            return attach_onehot_from_u8(pts4, u8)

        def get_calib(self, idx):
            if calib_cache_dir is not None:
                fast_calib = calib_cache_dir / f'{idx}.txt'
                if fast_calib.is_file():
                    from pcdet.utils import calibration_kitti
                    return calibration_kitti.Calibration(fast_calib)
            return super().get_calib(idx)

        def prepare_data(self, data_dict):
            if self.training:
                assert 'gt_boxes' in data_dict
                gt_boxes_mask = np.array([n in self.class_names for n in data_dict['gt_names']], dtype=np.bool_)
                data_dict = self.data_augmentor.forward(data_dict={**data_dict, 'gt_boxes_mask': gt_boxes_mask})
                data_dict['points'] = apply_painting_dropout(data_dict['points'], self.drop_prob)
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

    return U1PaintedKittiDataset(
        dataset_cfg=EasyDict(ds_cfg), class_names=CLASSES, root_path=data_root,
        training=training, logger=logger, paint_drop_prob=paint_drop_prob,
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
    ds_cfg, model_cfg = build_u1_configs(args.base_yaml, args.data_root)
    (out_dir / 'u1_pointpainting_pp012.yaml').write_text(
        yaml.safe_dump({'CLASS_NAMES': CLASSES, 'DATA_CONFIG': ds_cfg, 'MODEL': model_cfg}, sort_keys=False), encoding='utf-8'
    )
    train_ds = create_u1_dataset(ds_cfg, args.data_root, args.u8_root, True, logger, args.drop_prob, args.calib_cache_dir)
    val_ds = create_u1_dataset(ds_cfg, args.data_root, args.u8_root, False, logger, 0.0, args.calib_cache_dir)
    train_loader = DataLoader(train_ds, batch_size=args.batch_size, pin_memory=True, num_workers=args.workers,
                              shuffle=True, collate_fn=train_ds.collate_batch, drop_last=True, persistent_workers=True)
    val_loader = DataLoader(val_ds, batch_size=2, pin_memory=True, num_workers=2, shuffle=False, collate_fn=val_ds.collate_batch)

    model = build_network(model_cfg=EasyDict(model_cfg), num_class=len(CLASSES), dataset=train_ds).cuda()
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.max_lr / 10.0, weight_decay=0.01, betas=(0.9, 0.99))
    scheduler = torch.optim.lr_scheduler.OneCycleLR(
        optimizer, max_lr=args.max_lr, total_steps=len(train_loader) * args.epochs,
        pct_start=0.4, div_factor=10.0, final_div_factor=1e4, anneal_strategy='cos',
    )
    scaler = torch.amp.GradScaler('cuda', enabled=True)

    start_epoch, history, prior_elapsed_h = 0, [], 0.0
    latest_ckpt, hist_path = ckpt_dir / 'latest.pth', out_dir / 'metrics_history.json'
    resume_ckpt = latest_ckpt if latest_ckpt.is_file() else None
    if resume_ckpt is None:
        ep_ckpts = sorted(ckpt_dir.glob('checkpoint_epoch_*.pth'), key=lambda p: int(p.stem.split('_')[-1]))
        resume_ckpt = ep_ckpts[-1] if ep_ckpts else None
    if resume_ckpt is not None:
        ck = torch.load(str(resume_ckpt), map_location='cuda', weights_only=False)
        model.load_state_dict(ck['model_state'])
        optimizer.load_state_dict(ck['optimizer_state'])
        scheduler.load_state_dict(ck['scheduler_state'])
        scaler.load_state_dict(ck['scaler_state'])
        start_epoch = int(ck['epoch'])
        if hist_path.is_file():
            history = [r for r in json.loads(hist_path.read_text(encoding='utf-8')) if int(r.get('epoch', 0)) <= start_epoch]
        prior_elapsed_h = sum(float(r.get('epoch_sec', 0.0)) for r in history) / 3600.0

    stop_epoch = getattr(args, 'stop_after_epoch', None) or args.epochs
    t_start, nan_skips = time.monotonic(), 0
    for epoch in range(start_epoch + 1, stop_epoch + 1):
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
        eta_h = (ep_sec * (stop_epoch - epoch)) / 3600.0
        run_status = 'complete' if epoch == args.epochs else 'training'
        if epoch == stop_epoch and stop_epoch < args.epochs:
            run_status = 'stopped'
        status = {'status': run_status,
                  'updated_at': datetime.datetime.now().isoformat(timespec='seconds'),
                  'epoch': epoch, 'total_epochs': args.epochs, 'elapsed_hours': round(elapsed_h, 2),
                  'eta_hours': round(eta_h, 2), 'latest': rec}
        if stop_epoch < args.epochs:
            status['stop_after_epoch'] = stop_epoch
        (out_dir / 'status.json').write_text(json.dumps(status, ensure_ascii=False, indent=2) + '\n', encoding='utf-8')
        logger.info(f"[U1 ep {epoch:02d}/{args.epochs}] loss={rec['mean_loss']:.4f} lr={rec['lr']:.6f} vram={rec['peak_vram_mb']:.0f}MB")


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--data-root', type=Path, default=DEFAULT_DATA)
    ap.add_argument('--u8-root', type=Path, default=DEFAULT_U8_ROOT)
    ap.add_argument('--base-yaml', type=Path, default=DEFAULT_BASE_YAML)
    ap.add_argument('--out-dir', type=Path, default=DEFAULT_OUT_DIR)
    ap.add_argument('--calib-cache-dir', type=Path, default=None)
    ap.add_argument('--batch-size', type=int, default=2)
    ap.add_argument('--epochs', type=int, default=80)
    ap.add_argument('--stop-after-epoch', type=int,
                    help='Stop after this epoch while keeping --epochs as the OneCycle schedule length.')
    ap.add_argument('--max-lr', type=float, default=0.0015)
    ap.add_argument('--drop-prob', type=float, default=0.20)
    ap.add_argument('--workers', type=int, default=4)
    ap.add_argument('--seed', type=int, default=666)
    args = ap.parse_args(argv)
    if args.stop_after_epoch is not None and not 1 <= args.stop_after_epoch <= args.epochs:
        ap.error('--stop-after-epoch must be between 1 and --epochs')
    return args


if __name__ == '__main__':
    train(parse_args())
