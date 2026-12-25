#!/usr/bin/env python3
"""Train Painted Voxel R-CNN (3-class U1 uint8 on-the-fly 8-ch + 20% Painting Dropout).

Evaluates ONLY on the Validation split (1,218 frames) and never accesses Holdout.
Supports Google Drive atomic mirroring (--mirror-dir) and seamless session resume.
"""
from __future__ import annotations

import argparse
import copy
import datetime
import json
import os
import pickle
import random
import shutil
import sys
import time
from pathlib import Path

import numpy as np
import yaml

ROOT = Path(__file__).resolve().parents[1]
TOOLS_DIR = ROOT / 'tools'
if str(TOOLS_DIR) not in sys.path:
    sys.path.insert(0, str(TOOLS_DIR))

from train_pointpainting_u1 import (  # noqa: E402
    CLASSES,
    POINT_FEATURES_8,
    create_u1_dataset,
    save_ckpt_atomic,
)

DEFAULT_CONFIG_YAML = ROOT / 'configs/painted_voxel_rcnn_3class_u1.yaml'
DEFAULT_DATA = ROOT / 'data/processed/kitti_three_class_seed666'
DEFAULT_U8_ROOT = ROOT / 'outputs/three_class/upgrade_v2/u1_uint8_labels'
DEFAULT_OUT_DIR = ROOT / 'outputs/three_class/upgrade_v2/painted_voxel_rcnn_u1_seed666'


def parse_milestones(raw: str) -> set[int]:
    """Parse comma-separated positive epoch integers into a set."""
    items = [s.strip() for s in str(raw).split(',') if s.strip()]
    return {int(x) for x in items}


def load_voxel_rcnn_configs(config_yaml: Path, data_root: Path) -> tuple[dict, dict, dict]:
    """Load and validate DATA_CONFIG, MODEL, and OPTIMIZATION dicts for Painted VoxelRCNN/PVRCNN."""
    cfg = yaml.safe_load(config_yaml.read_text(encoding='utf-8'))
    ds_cfg = copy.deepcopy(cfg['DATA_CONFIG'])
    ds_cfg.pop('_BASE_CONFIG_', None)
    ds_cfg['DATA_PATH'] = str(data_root)

    feat_enc = ds_cfg.get('POINT_FEATURE_ENCODING', {})
    used_feats = list(feat_enc.get('used_feature_list', []))
    src_feats = list(feat_enc.get('src_feature_list', []))
    if used_feats != list(POINT_FEATURES_8) or src_feats != list(POINT_FEATURES_8):
        raise ValueError(
            f'Expected 8-channel U1 features {POINT_FEATURES_8}, got used={used_feats}, src={src_feats}'
        )

    model_cfg = copy.deepcopy(cfg['MODEL'])
    if model_cfg.get('NAME') not in ('VoxelRCNN', 'PVRCNN', 'CenterPoint', 'PartA2Net'):
        raise ValueError(
            f"Expected MODEL.NAME in ('VoxelRCNN', 'PVRCNN', 'CenterPoint', 'PartA2Net'), got {model_cfg.get('NAME')!r}"
        )

    opt_cfg = copy.deepcopy(cfg.get('OPTIMIZATION', {}))
    return ds_cfg, model_cfg, opt_cfg


def sync_file_to_mirror(src: Path, out_dir: Path, mirror_dir: Path | None) -> Path | None:
    """Atomically copy a file under out_dir to the matching relative path under mirror_dir."""
    if mirror_dir is None or not src.is_file():
        return None
    rel = src.resolve().relative_to(out_dir.resolve())
    dst = mirror_dir / rel
    dst.parent.mkdir(parents=True, exist_ok=True)
    tmp = dst.with_name(dst.name + '.tmp')
    shutil.copy2(str(src), str(tmp))
    os.replace(str(tmp), str(dst))
    return dst


def restore_from_mirror_if_needed(out_dir: Path, mirror_dir: Path | None, logger=None) -> Path | None:
    """Restore latest checkpoint and logs from mirror_dir when out_dir has no checkpoint yet."""
    if mirror_dir is None or not mirror_dir.is_dir():
        return None

    local_ckpt_dir = out_dir / 'ckpt'
    local_latest = local_ckpt_dir / 'latest.pth'
    if local_latest.is_file():
        return local_latest
    local_ep = sorted(local_ckpt_dir.glob('checkpoint_epoch_*.pth'), key=lambda p: int(p.stem.split('_')[-1]))
    if local_ep:
        return local_ep[-1]

    mirror_ckpt_dir = mirror_dir / 'ckpt'
    mirror_latest = mirror_ckpt_dir / 'latest.pth'
    src_ckpt = mirror_latest if mirror_latest.is_file() else None
    if src_ckpt is None and mirror_ckpt_dir.is_dir():
        mirror_ep = sorted(
            mirror_ckpt_dir.glob('checkpoint_epoch_*.pth'),
            key=lambda p: int(p.stem.split('_')[-1]),
        )
        src_ckpt = mirror_ep[-1] if mirror_ep else None
    if src_ckpt is None:
        return None

    local_ckpt_dir.mkdir(parents=True, exist_ok=True)
    dst_ckpt = local_ckpt_dir / src_ckpt.name
    shutil.copy2(str(src_ckpt), str(dst_ckpt))

    for extra_rel in ('ckpt/best_val.pth', 'metrics_history.json', 'status.json'):
        mirror_extra = mirror_dir / extra_rel
        if mirror_extra.is_file():
            dst_extra = out_dir / extra_rel
            dst_extra.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(str(mirror_extra), str(dst_extra))

    if logger is not None:
        logger.info(f'Restored checkpoint {src_ckpt} from mirror_dir={mirror_dir} into {dst_ckpt}')
    return dst_ckpt


def evaluate_val_voxel_rcnn(
    model,
    val_ds,
    val_loader,
    use_amp: bool = False,
    max_batches: int = 0,
) -> tuple[dict, list[dict]]:
    """Run Val-only inference and optionally compute full KITTI Moderate 3D AP_R40 metrics."""
    import torch
    from pcdet.models import load_data_to_gpu

    model.eval()
    det_annos: list[dict] = []
    batches_run = 0
    with torch.inference_mode():
        for batch in val_loader:
            load_data_to_gpu(batch)
            with torch.amp.autocast('cuda', enabled=use_amp):
                pred_dicts, _ = model(batch)
            det_annos.extend(val_ds.generate_prediction_dicts(batch, pred_dicts, CLASSES))
            batches_run += 1
            if max_batches > 0 and batches_run >= max_batches:
                break

    if max_batches > 0:
        total_preds = sum(int(len(a.get('name', []))) for a in det_annos)
        model.train()
        return {
            'smoke_eval': True,
            'batches_run': batches_run,
            'num_frames': len(det_annos),
            'total_preds': total_preds,
            'raw_report': (
                f'[SMOKE VAL] batches={batches_run}, frames={len(det_annos)}, total_preds={total_preds}\n'
            ),
        }, det_annos

    result_str, result_dict = val_ds.evaluation(det_annos, CLASSES, eval_metric='kitti')
    car_3d = float(result_dict.get('Car_3d/moderate_R40', 0.0))
    ped_3d = float(result_dict.get('Pedestrian_3d/moderate_R40', 0.0))
    cyc_3d = float(result_dict.get('Cyclist_3d/moderate_R40', 0.0))
    model.train()
    return {
        'Car_3d_mod': round(car_3d, 4),
        'Car_bev_mod': round(float(result_dict.get('Car_bev/moderate_R40', 0.0)), 4),
        'Ped_3d_mod': round(ped_3d, 4),
        'Ped_bev_mod': round(float(result_dict.get('Pedestrian_bev/moderate_R40', 0.0)), 4),
        'Cyc_3d_mod': round(cyc_3d, 4),
        'Cyc_bev_mod': round(float(result_dict.get('Cyclist_bev/moderate_R40', 0.0)), 4),
        'mAP_3d_mod': round((car_3d + ped_3d + cyc_3d) / 3.0, 4),
        'raw_report': result_str,
    }, det_annos


def train(args: argparse.Namespace):
    """Run Painted Voxel R-CNN training with Val-only eval and atomic mirror backup."""
    import torch
    from easydict import EasyDict
    from torch.utils.data import DataLoader

    openpcdet_root = str(ROOT / 'external/OpenPCDet')
    if openpcdet_root not in sys.path:
        sys.path.insert(0, openpcdet_root)
    from pcdet.models import build_network, load_data_to_gpu
    from pcdet.utils.common_utils import create_logger

    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    torch.cuda.manual_seed_all(args.seed)

    out_dir = args.out_dir
    ckpt_dir = out_dir / 'ckpt'
    out_dir.mkdir(parents=True, exist_ok=True)
    ckpt_dir.mkdir(parents=True, exist_ok=True)
    if args.mirror_dir is not None:
        (args.mirror_dir / 'ckpt').mkdir(parents=True, exist_ok=True)

    logger = create_logger(log_file=str(out_dir / 'train.log'))
    ds_cfg, model_cfg, opt_cfg = load_voxel_rcnn_configs(args.config, args.data_root)

    cfg_snapshot = {
        'CLASS_NAMES': CLASSES,
        'DATA_CONFIG': ds_cfg,
        'MODEL': model_cfg,
        'OPTIMIZATION': {
            **opt_cfg,
            'BATCH_SIZE_PER_GPU': args.batch_size,
            'NUM_EPOCHS': args.epochs,
            'LR': args.max_lr,
            'USE_AMP': bool(args.use_amp),
            'PAINT_DROP_PROB': float(args.drop_prob),
            'SEED': int(args.seed),
        },
    }
    model_name = model_cfg['NAME']
    cfg_filename = 'painted_voxel_rcnn_resolved.yaml' if model_name == 'VoxelRCNN' else f'painted_{model_name.lower()}_resolved.yaml'
    cfg_path = out_dir / cfg_filename
    cfg_path.write_text(yaml.safe_dump(cfg_snapshot, sort_keys=False), encoding='utf-8')
    sync_file_to_mirror(cfg_path, out_dir, args.mirror_dir)

    train_ds = create_u1_dataset(
        ds_cfg, args.data_root, args.u8_root, True, logger, args.drop_prob, args.calib_cache_dir
    )
    val_ds = create_u1_dataset(
        ds_cfg, args.data_root, args.u8_root, False, logger, 0.0, args.calib_cache_dir
    )

    loader_kwargs = {
        'pin_memory': True,
        'num_workers': args.workers,
        'persistent_workers': args.workers > 0,
    }
    train_loader = DataLoader(
        train_ds,
        batch_size=args.batch_size,
        shuffle=True,
        collate_fn=train_ds.collate_batch,
        drop_last=True,
        **loader_kwargs,
    )
    val_batch_size = min(2, max(1, args.batch_size))
    val_workers = min(2, args.workers)
    val_loader = DataLoader(
        val_ds,
        batch_size=val_batch_size,
        pin_memory=True,
        num_workers=val_workers,
        shuffle=False,
        collate_fn=val_ds.collate_batch,
    )

    model = build_network(model_cfg=EasyDict(model_cfg), num_class=len(CLASSES), dataset=train_ds).cuda()
    steps_per_epoch = min(len(train_loader), args.smoke_steps) if args.smoke_steps > 0 else len(train_loader)
    if steps_per_epoch <= 0:
        raise RuntimeError(f'Empty train_loader ({len(train_loader)} batches)')

    total_steps = steps_per_epoch * args.epochs
    optimizer = torch.optim.AdamW(
        model.parameters(), lr=args.max_lr / 10.0, weight_decay=0.01, betas=(0.9, 0.99)
    )
    scheduler = torch.optim.lr_scheduler.OneCycleLR(
        optimizer,
        max_lr=args.max_lr,
        total_steps=total_steps,
        pct_start=0.4,
        div_factor=10.0,
        final_div_factor=1e4,
        anneal_strategy='cos',
    )
    scaler = torch.amp.GradScaler('cuda', enabled=args.use_amp)

    restore_from_mirror_if_needed(out_dir, args.mirror_dir, logger=logger)
    start_epoch, history, prior_elapsed_h, best_val_map = 0, [], 0.0, -1.0
    latest_ckpt = ckpt_dir / 'latest.pth'
    hist_path = out_dir / 'metrics_history.json'

    resume_ckpt = latest_ckpt if latest_ckpt.is_file() else None
    if resume_ckpt is None:
        ep_ckpts = sorted(ckpt_dir.glob('checkpoint_epoch_*.pth'), key=lambda p: int(p.stem.split('_')[-1]))
        resume_ckpt = ep_ckpts[-1] if ep_ckpts else None
    if resume_ckpt is not None:
        ck = torch.load(str(resume_ckpt), map_location='cuda', weights_only=False)
        model.load_state_dict(ck['model_state'])
        optimizer.load_state_dict(ck['optimizer_state'])
        ck_sched = ck['scheduler_state']
        ck_total_steps = int(ck_sched.get('total_steps', total_steps))
        ck_last_epoch = int(ck_sched.get('last_epoch', 0))
        remaining_steps = steps_per_epoch * max(0, args.epochs - int(ck['epoch']))
        if ck_total_steps == total_steps and ck_last_epoch + remaining_steps <= total_steps:
            scheduler.load_state_dict(ck_sched)
        else:
            for group in optimizer.param_groups:
                group['initial_lr'] = args.max_lr / 10.0
                group['max_lr'] = args.max_lr
                group['min_lr'] = args.max_lr / (10.0 * 1e4)
            progress = min(1.0, float(ck_last_epoch) / max(1, ck_total_steps))
            resume_step = min(max(0, total_steps - remaining_steps), int(round(progress * total_steps)))
            scheduler = torch.optim.lr_scheduler.OneCycleLR(
                optimizer,
                max_lr=args.max_lr,
                total_steps=total_steps,
                pct_start=0.4,
                div_factor=10.0,
                final_div_factor=1e4,
                anneal_strategy='cos',
                last_epoch=resume_step - 1 if resume_step > 0 else -1,
            )
            logger.info(
                f'Re-aligned OneCycleLR total_steps {ck_total_steps} -> {total_steps} (resume_step={resume_step})'
            )
        if ck.get('scaler_state') is not None:
            scaler.load_state_dict(ck['scaler_state'])
        start_epoch = int(ck['epoch'])
        best_val_map = float(ck.get('best_val_map', -1.0))
        if hist_path.is_file():
            history = [
                r for r in json.loads(hist_path.read_text(encoding='utf-8'))
                if int(r.get('epoch', 0)) <= start_epoch
            ]
        prior_elapsed_h = sum(float(r.get('epoch_sec', 0.0)) for r in history) / 3600.0
        for row in history:
            val_map = float(row.get('val', {}).get('mAP_3d_mod', -1.0))
            if val_map > best_val_map:
                best_val_map = val_map
        logger.info(f'Resumed from {resume_ckpt} (epoch={start_epoch}, best_val_map={best_val_map:.4f})')

    save_milestones = parse_milestones(args.save_milestones)
    eval_milestones = parse_milestones(args.eval_milestones)
    param_count = sum(p.numel() for p in model.parameters())
    logger.info(
        f'Painted {model_name} params={param_count:,}, bs={args.batch_size}, lr={args.max_lr}, '
        f'amp={args.use_amp}, epochs={args.epochs}, steps_per_epoch={steps_per_epoch}'
    )

    t_start, nan_skips = time.monotonic(), 0
    for epoch in range(start_epoch + 1, args.epochs + 1):
        model.train()
        ep_t0, ep_losses = time.monotonic(), []
        torch.cuda.reset_peak_memory_stats()
        for step_idx, batch in enumerate(train_loader, 1):
            load_data_to_gpu(batch)
            optimizer.zero_grad(set_to_none=True)
            with torch.amp.autocast('cuda', enabled=args.use_amp):
                ret_dict, _, _ = model(batch)
                loss = ret_dict['loss'].mean()
            if not torch.isfinite(loss):
                nan_skips += 1
                optimizer.zero_grad(set_to_none=True)
                continue
            scaler.scale(loss).backward()
            scaler.unscale_(optimizer)
            torch.nn.utils.clip_grad_norm_(model.parameters(), 10.0)
            scaler.step(optimizer)
            scaler.update()
            scheduler.step()
            ep_losses.append(float(loss.detach().cpu()))
            if args.smoke_steps > 0 and step_idx >= args.smoke_steps:
                break

        if not ep_losses:
            raise RuntimeError(f'Epoch {epoch} produced no finite training steps (nan_skips={nan_skips})')

        ep_sec = time.monotonic() - ep_t0
        rec: dict = {
            'epoch': epoch,
            'steps': len(ep_losses),
            'mean_loss': round(float(np.mean(ep_losses)), 4),
            'lr': round(float(optimizer.param_groups[0]['lr']), 6),
            'epoch_sec': round(ep_sec, 1),
            'peak_vram_mb': round(torch.cuda.max_memory_allocated() / (1024 * 1024), 1),
            'nan_skips': nan_skips,
        }

        state = {
            'epoch': epoch,
            'best_val_map': best_val_map,
            'model_state': model.state_dict(),
            'optimizer_state': optimizer.state_dict(),
            'scheduler_state': scheduler.state_dict(),
            'scaler_state': scaler.state_dict(),
        }
        save_ckpt_atomic(state, latest_ckpt)
        sync_file_to_mirror(latest_ckpt, out_dir, args.mirror_dir)

        if epoch in save_milestones:
            ep_path = ckpt_dir / f'checkpoint_epoch_{epoch}.pth'
            save_ckpt_atomic(state, ep_path)
            sync_file_to_mirror(ep_path, out_dir, args.mirror_dir)

        do_smoke_eval = args.smoke_eval_batches > 0 and epoch == args.epochs
        if epoch in eval_milestones or do_smoke_eval:
            max_b = args.smoke_eval_batches if do_smoke_eval else 0
            val_res, det_annos = evaluate_val_voxel_rcnn(
                model, val_ds, val_loader, use_amp=args.use_amp, max_batches=max_b
            )
            rec['val'] = {k: v for k, v in val_res.items() if k != 'raw_report'}
            report_path = out_dir / f'val_report_ep{epoch}.txt'
            report_path.write_text(val_res['raw_report'], encoding='utf-8')
            sync_file_to_mirror(report_path, out_dir, args.mirror_dir)

            preds_path = out_dir / f'val_preds_ep{epoch}.pkl'
            preds_tmp = preds_path.with_suffix('.pkl.tmp')
            preds_tmp.write_bytes(pickle.dumps(det_annos))
            os.replace(str(preds_tmp), str(preds_path))
            sync_file_to_mirror(preds_path, out_dir, args.mirror_dir)

            if 'mAP_3d_mod' in val_res and float(val_res['mAP_3d_mod']) > best_val_map:
                best_val_map = float(val_res['mAP_3d_mod'])
                state['best_val_map'] = best_val_map
                best_path = ckpt_dir / 'best_val.pth'
                save_ckpt_atomic(state, best_path)
                sync_file_to_mirror(best_path, out_dir, args.mirror_dir)
                save_ckpt_atomic(state, latest_ckpt)
                sync_file_to_mirror(latest_ckpt, out_dir, args.mirror_dir)
                logger.info(f'[BEST VAL] ep {epoch}: mAP={best_val_map:.4f}%')

        history.append(rec)
        hist_path.write_text(json.dumps(history, ensure_ascii=False, indent=2) + '\n', encoding='utf-8')
        sync_file_to_mirror(hist_path, out_dir, args.mirror_dir)

        elapsed_h = prior_elapsed_h + (time.monotonic() - t_start) / 3600.0
        eta_h = (ep_sec * (args.epochs - epoch)) / 3600.0
        status = {
            'status': 'complete' if epoch == args.epochs else 'training',
            'updated_at': datetime.datetime.now().isoformat(timespec='seconds'),
            'epoch': epoch,
            'total_epochs': args.epochs,
            'best_val_map': round(best_val_map, 4) if best_val_map >= 0 else None,
            'elapsed_hours': round(elapsed_h, 2),
            'eta_hours': round(eta_h, 2),
            'latest': rec,
        }
        status_path = out_dir / 'status.json'
        status_path.write_text(json.dumps(status, ensure_ascii=False, indent=2) + '\n', encoding='utf-8')
        sync_file_to_mirror(status_path, out_dir, args.mirror_dir)
        sync_file_to_mirror(out_dir / 'train.log', out_dir, args.mirror_dir)

        val_msg = f" val={rec['val']}" if 'val' in rec else ''
        logger.info(
            f"[{model_name}-U1 ep {epoch:02d}/{args.epochs}] loss={rec['mean_loss']:.4f} "
            f"lr={rec['lr']:.6f} vram={rec['peak_vram_mb']:.0f}MB sec={rec['epoch_sec']:.1f}{val_msg}"
        )


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--config', type=Path, default=DEFAULT_CONFIG_YAML)
    ap.add_argument('--data-root', type=Path, default=DEFAULT_DATA)
    ap.add_argument('--u8-root', type=Path, default=DEFAULT_U8_ROOT)
    ap.add_argument('--out-dir', type=Path, default=DEFAULT_OUT_DIR)
    ap.add_argument('--mirror-dir', type=Path, default=None, help='Optional backup mirror dir (e.g. Google Drive)')
    ap.add_argument('--calib-cache-dir', type=Path, default=None)
    ap.add_argument('--batch-size', type=int, default=4)
    ap.add_argument('--epochs', type=int, default=80)
    ap.add_argument('--max-lr', type=float, default=0.003)
    ap.add_argument('--drop-prob', type=float, default=0.20)
    ap.add_argument('--workers', type=int, default=4)
    ap.add_argument('--seed', type=int, default=666)
    ap.add_argument('--use-amp', action='store_true', help='Enable CUDA AMP (FP32 is default for pointnet2_stack stability)')
    ap.add_argument('--save-milestones', default='20,40,60,70,75,80')
    ap.add_argument('--eval-milestones', default='40,60,70,80')
    ap.add_argument('--smoke-steps', type=int, default=0, help='Cap training batches per epoch for smoke testing')
    ap.add_argument('--smoke-eval-batches', type=int, default=0, help='Cap Val inference batches at final epoch for smoke testing')
    return ap.parse_args(argv)


if __name__ == '__main__':
    train(parse_args())
