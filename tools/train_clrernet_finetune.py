#!/usr/bin/env python3
"""Pure-PyTorch end-to-end unfrozen CLRerNet DLA-34 fine-tuning (zero mmcv/mmdet)."""
from __future__ import annotations

import argparse
import importlib.util
import json
import math
from pathlib import Path
import random
import runpy
import sys
import time
from types import ModuleType, SimpleNamespace

import cv2
import numpy as np
import torch
from torch import nn
import torch.nn.functional as F
from torch.utils.data import DataLoader, Dataset

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT / 'tools') not in sys.path:
    sys.path.insert(0, str(ROOT / 'tools'))

from run_clrernet_cpu import ConvModule, Registry, SOURCE, WEIGHTS, lane_nms, module


class SmoothL1Loss(nn.Module):
    """Minimal drop-in replacement for mmdet SmoothL1Loss."""

    def __init__(self, beta: float = 1.0, reduction: str = 'mean', loss_weight: float = 1.0):
        super().__init__()
        self.beta = float(beta)
        self.reduction = reduction
        self.loss_weight = float(loss_weight)

    def forward(self, pred: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
        return F.smooth_l1_loss(pred, target, beta=self.beta, reduction=self.reduction) * self.loss_weight


def _load_source(path: str):
    name = '.'.join(path.split('/')[:-1] + [Path(path).stem])
    spec = importlib.util.spec_from_file_location(name, SOURCE / path)
    result = importlib.util.module_from_spec(spec)
    sys.modules[name] = result
    spec.loader.exec_module(result)
    return result


def load_trainable_model(weights: str | Path | None = None, device: str = 'cuda') -> nn.Module:
    """Build CLRerNet DLA-34 with real official losses & DynamicTopkAssigner (no mmcv/mmdet)."""
    weights_path = Path(weights) if weights is not None else WEIGHTS
    models, tasks = Registry(), Registry()
    models['SmoothL1Loss'] = SmoothL1Loss

    module('mmcv.cnn', ConvModule=ConvModule)
    module('mmcv.cnn.bricks.transformer', build_attention=models.build)
    module('mmdet.registry', MODELS=models, TASK_UTILS=tasks)
    module('mmdet.structures', SampleList=list)
    module('mmdet.models.dense_heads.base_dense_head', BaseDenseHead=nn.Module)
    module('mmdet.models.task_modules.assigners.base_assigner', BaseAssigner=object)
    module('nms', nms=lane_nms)
    module('libs.utils.lane_utils', Lane=SimpleNamespace)

    focal_mod = _load_source('libs/models/losses/focal_loss.py')
    iou_mod = _load_source('libs/models/losses/iou_loss.py')
    module(
        'libs.models.losses',
        LaneIoULoss=iou_mod.LaneIoULoss,
        CLRNetIoULoss=iou_mod.CLRNetIoULoss,
        KorniaFocalLoss=focal_mod.KorniaFocalLoss,
    )
    _load_source('libs/core/bbox/match_costs/match_cost.py')
    _load_source('libs/core/bbox/assigners/dynamic_topk_assigner.py')
    for path in (
        'libs/models/backbones/dla.py',
        'libs/models/necks/clrernet_fpn.py',
        'libs/core/anchor/anchor_generator.py',
        'libs/models/layers/attentions.py',
        'libs/models/dense_heads/seg_decoder.py',
        'libs/models/dense_heads/clrernet_head.py',
    ):
        _load_source(path)

    config = runpy.run_path(str(SOURCE / 'configs/clrernet/base_clrernet.py'))['model']
    config['backbone']['pretrained'] = False
    head = config['bbox_head']
    head['loss_seg'] = {'loss_weight': 0}
    head['attention'] = SimpleNamespace(**head['attention'])
    head['train_cfg'] = config['train_cfg']
    head['test_cfg'] = SimpleNamespace(**config['test_cfg'])

    model = nn.Module()
    model.backbone = models.build(config['backbone'])
    model.neck = models.build(config['neck'])
    model.bbox_head = models.build(head)

    state = torch.load(weights_path, map_location='cpu', weights_only=True)['state_dict']
    model.load_state_dict(state, strict=True)
    return model.to(device)


def encode_lanes_to_target(
    polylines_xy: list[list[list[float]]],
    img_w: int = 800,
    img_h: int = 320,
    max_lanes: int = 4,
    num_points: int = 72,
) -> torch.Tensor:
    """Encode cropped 800x320 polylines into CLRerNet's [max_lanes, 78] target tensor.

    Matches `external/clrernet/CLRerNet-0.3.0/libs/datasets/pipelines/lane_formatting.py`.
    Empty `polylines_xy` returns a pure-negative target (col 0 = 1, col 1 = 0).
    """
    n_strips = num_points - 1
    strip_size = img_h / n_strips
    offsets_ys = np.arange(img_h, -1, -strip_size, dtype=np.float32)

    lanes = np.full((max_lanes, 2 + 1 + 1 + 2 + num_points), -1e5, dtype=np.float32)
    lanes[:, 0] = 1.0
    lanes[:, 1] = 0.0

    slot = 0
    for raw_pts in polylines_xy:
        if slot >= max_lanes:
            break
        pts = np.asarray(raw_pts, dtype=np.float32)
        if pts.ndim != 2 or pts.shape[1] != 2 or len(pts) < 2:
            continue
        # Sort ascending by y and deduplicate identical y rows
        order = np.argsort(pts[:, 1])
        pts = pts[order]
        unique_y, uniq_idx = np.unique(pts[:, 1], return_index=True)
        if len(unique_y) < 2:
            continue
        xs = pts[uniq_idx, 0]
        ys = unique_y

        # Only sample rows inside the polyline's y span
        min_y, max_y = float(ys[0]), float(ys[-1])
        sample_xs = np.interp(offsets_ys, ys, xs)
        in_span = (offsets_ys >= min_y) & (offsets_ys <= max_y)
        if not np.any(in_span):
            continue

        # Extrapolate below max_y if the lane starts above the bottom row?
        # Keep strict inside-image rows for CLRerNet [y0, length]
        valid = in_span & (sample_xs >= 0.0) & (sample_xs < float(img_w))
        if int(np.sum(valid)) < 2:
            continue

        first_valid = int(np.argmax(valid))
        last_valid = len(valid) - 1 - int(np.argmax(valid[::-1]))
        # Outside image rows before start (bottom rows not covered by valid lane)
        xs_outside = np.full(first_valid, -1e5, dtype=np.float32)
        # Re-interpolate inside [first_valid : last_valid + 1]
        inside_ys = offsets_ys[first_valid : last_valid + 1]
        xs_inside = np.interp(inside_ys, ys, xs).astype(np.float32)
        # Clip any minor interior excursion outside image bounds
        xs_inside = np.clip(xs_inside, 0.0, float(img_w - 1))
        if len(xs_inside) <= 1:
            continue

        thetas = []
        for i in range(1, len(xs_inside)):
            theta = math.atan(i * strip_size / (float(xs_inside[i] - xs_inside[0]) + 1e-5)) / math.pi
            theta = theta if theta > 0 else 1.0 - abs(theta)
            thetas.append(theta)
        theta_far = float(sum(thetas) / len(thetas))

        all_xs = np.concatenate([xs_outside, xs_inside])
        count = min(len(all_xs), num_points)
        lanes[slot, 0] = 0.0
        lanes[slot, 1] = 1.0
        lanes[slot, 2] = 1.0 - len(xs_outside) / float(n_strips)
        lanes[slot, 3] = float(xs_inside[0])
        lanes[slot, 4] = theta_far
        lanes[slot, 5] = float(len(xs_inside))
        lanes[slot, 6 : 6 + count] = all_xs[:count]
        slot += 1

    return torch.from_numpy(lanes)


def _crop_and_rescale(
    image: np.ndarray,
    polylines: list[list[list[float]]],
    crop_ratio: float,
    out_w: int = 800,
    out_h: int = 320,
) -> tuple[np.ndarray, list[list[list[float]]]]:
    h, w = image.shape[:2]
    cut_y = int(round(max(0.0, min(0.65, crop_ratio)) * h))
    cropped = image[cut_y:, :, :]
    ch, cw = cropped.shape[:2]
    resized = cv2.resize(cropped, (out_w, out_h), interpolation=cv2.INTER_LINEAR)
    sx = out_w / float(cw)
    sy = out_h / float(ch)
    scaled_lines: list[list[list[float]]] = []
    for line in polylines:
        pts = [[float(x) * sx, (float(y) - cut_y) * sy] for x, y in line]
        scaled_lines.append(pts)
    return resized, scaled_lines


def _apply_augment(
    image: np.ndarray,
    polylines: list[list[list[float]]],
    out_w: int,
    rng: random.Random,
) -> tuple[np.ndarray, list[list[list[float]]]]:
    # Random horizontal flip
    if rng.random() < 0.5:
        image = np.ascontiguousarray(image[:, ::-1, :])
        polylines = [[[float(out_w - 1) - x, y] for x, y in line] for line in polylines]
    # Random brightness / contrast jitter
    if rng.random() < 0.7:
        alpha = rng.uniform(0.75, 1.25)
        beta = rng.uniform(-22.0, 22.0)
        image = np.clip(image.astype(np.float32) * alpha + beta, 0, 255).astype(np.uint8)
    # Mild color tint jitter
    if rng.random() < 0.3:
        gains = np.array([rng.uniform(0.9, 1.1) for _ in range(3)], dtype=np.float32)
        image = np.clip(image.astype(np.float32) * gains, 0, 255).astype(np.uint8)
    return image, polylines


def _read_culane_lines(path: Path) -> list[list[list[float]]]:
    if not path.is_file():
        return []
    lines: list[list[list[float]]] = []
    for row in path.read_text(encoding='utf-8', errors='ignore').splitlines():
        vals = [float(v) for v in row.strip().split()]
        if len(vals) >= 4 and len(vals) % 2 == 0:
            pts = [[vals[i], vals[i + 1]] for i in range(0, len(vals), 2)]
            lines.append(pts)
    return lines


class MixedLaneDataset(Dataset):
    """Unified dataset mixing Song manifest/annotations sets with optional CULane lists."""

    def __init__(
        self,
        samples: list[dict],
        img_w: int = 800,
        img_h: int = 320,
        train: bool = True,
        seed: int = 666,
    ):
        self.samples = samples
        self.img_w = img_w
        self.img_h = img_h
        self.train = train
        self.rng = random.Random(seed)

    def __len__(self) -> int:
        return len(self.samples)

    def __getitem__(self, idx: int):
        item = self.samples[idx]
        image = cv2.imread(str(item['image_path']))
        if image is None:
            raise FileNotFoundError(f"Failed to read image: {item['image_path']}")
        polylines = item['polylines']
        if polylines is None:
            polylines = _read_culane_lines(item['lines_path'])

        crop_ratio = item['crop_ratio']
        if self.train:
            crop_ratio = crop_ratio + self.rng.uniform(-0.02, 0.02)

        image, polylines = _crop_and_rescale(image, polylines, crop_ratio, self.img_w, self.img_h)
        if self.train:
            image, polylines = _apply_augment(image, polylines, self.img_w, self.rng)

        # Match DetDataPreprocessor: mean=0, std=255, bgr_to_rgb=False
        img_tensor = torch.from_numpy(image).permute(2, 0, 1).contiguous().float() / 255.0
        target = encode_lanes_to_target(polylines, img_w=self.img_w, img_h=self.img_h)
        return img_tensor, target, item.get('is_song_negative', False)


def collate_lane_batch(batch):
    imgs = torch.stack([b[0] for b in batch], dim=0)
    metas = [SimpleNamespace(lanes=b[1], img_shape=(imgs.shape[2], imgs.shape[3], 3)) for b in batch]
    is_neg = [b[2] for b in batch]
    return imgs, metas, is_neg


def load_song_samples(
    manifest_path: Path,
    annotations_path: Path,
    img_root: Path,
    repeat: int = 1,
    crop_ratio: float = 0.35,
) -> list[dict]:
    manifest = json.loads(manifest_path.read_text(encoding='utf-8'))
    ann = json.loads(annotations_path.read_text(encoding='utf-8'))
    ann_frames = ann.get('frames', {})
    base: list[dict] = []
    for row in manifest.get('frames', []):
        fid = row['frame']
        if fid not in ann_frames:
            continue
        entry = ann_frames[fid]
        fname = row.get('source_file') or Path(row.get('image', f'{fid}.png')).name
        img_path = img_root / fname
        if not img_path.is_file():
            raise FileNotFoundError(f'Missing Song lane image: {img_path}')
        lines = [ln['points'] for ln in entry.get('lines', []) if ln.get('points')]
        base.append({
            'image_path': img_path,
            'polylines': lines,
            'lines_path': None,
            'crop_ratio': crop_ratio,
            'is_song_negative': len(lines) == 0,
        })
    return base * max(1, int(repeat))


def load_culane_samples(
    culane_root: Path,
    list_path: Path,
    max_samples: int = 4000,
    seed: int = 666,
    crop_ratio: float = 270.0 / 590.0,
) -> list[dict]:
    rows = [r.strip().split()[0].lstrip('/') for r in list_path.read_text(encoding='utf-8').splitlines() if r.strip()]
    rng = random.Random(seed)
    if max_samples > 0 and len(rows) > max_samples:
        rows = rng.sample(rows, max_samples)
    samples: list[dict] = []
    for rel in rows:
        img_path = culane_root / rel
        if not img_path.is_file():
            continue
        lines_path = img_path.with_suffix('.lines.txt')
        samples.append({
            'image_path': img_path,
            'polylines': None,
            'lines_path': lines_path,
            'crop_ratio': crop_ratio,
            'is_song_negative': False,
        })
    return samples


@torch.no_grad()
def evaluate_negative_fp(model: nn.Module, neg_samples: list[dict], device: str, conf_thresh: float = 0.41) -> dict:
    if not neg_samples:
        return {'neg_frames': 0, 'neg_pred_lanes': 0, 'mean_fp_per_frame': 0.0}
    was_training = model.training
    model.eval()
    total_fp = 0
    for item in neg_samples:
        image = cv2.imread(str(item['image_path']))
        if image is None:
            continue
        cropped, _ = _crop_and_rescale(image, [], item['crop_ratio'], 800, 320)
        x = torch.from_numpy(cropped).permute(2, 0, 1).unsqueeze(0).to(device).float() / 255.0
        feats = model.neck(model.backbone(x))
        cfg = model.bbox_head.test_cfg
        old_conf = cfg.conf_threshold
        try:
            cfg.conf_threshold = conf_thresh
            out = model.bbox_head.predict(feats, [SimpleNamespace(metainfo={})])
        finally:
            cfg.conf_threshold = old_conf
        total_fp += len(out[0])
    if was_training:
        model.train()
    n = len(neg_samples)
    return {
        'neg_frames': n,
        'neg_pred_lanes': total_fp,
        'mean_fp_per_frame': round(total_fp / float(max(1, n)), 4),
    }


def save_checkpoint(model: nn.Module, path: Path, epoch: int, metrics: dict):
    path.parent.mkdir(parents=True, exist_ok=True)
    torch.save(
        {
            'state_dict': model.state_dict(),
            'epoch': epoch,
            'metrics': metrics,
        },
        path,
    )


def parse_args():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument(
        '--song-dataset',
        nargs=4,
        action='append',
        metavar=('MANIFEST', 'ANNOTATIONS', 'IMG_ROOT', 'REPEAT'),
        default=[],
        help='Add a Song manifest/annotations lane dataset (repeatable).',
    )
    ap.add_argument('--culane-root', type=Path, default=None)
    ap.add_argument('--culane-list', type=Path, default=None)
    ap.add_argument('--culane-max-samples', type=int, default=4000)
    ap.add_argument('--weights', type=Path, default=WEIGHTS)
    ap.add_argument('--output', type=Path, required=True)
    ap.add_argument('--epochs', type=int, default=15)
    ap.add_argument('--batch-size', type=int, default=8)
    ap.add_argument('--lr', type=float, default=1e-4)
    ap.add_argument('--backbone-lr-mult', type=float, default=0.2)
    ap.add_argument('--weight-decay', type=float, default=1e-4)
    ap.add_argument('--warmup-epochs', type=int, default=1)
    ap.add_argument('--workers', type=int, default=2)
    ap.add_argument('--amp', action='store_true')
    ap.add_argument('--seed', type=int, default=666)
    ap.add_argument('--device', type=str, default='cuda' if torch.cuda.is_available() else 'cpu')
    return ap.parse_args()


def main():
    args = parse_args()
    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)

    samples: list[dict] = []
    neg_eval_samples: list[dict] = []
    for manifest_s, ann_s, img_root_s, rep_s in args.song_dataset:
        unique = load_song_samples(Path(manifest_s), Path(ann_s), Path(img_root_s), repeat=1)
        neg_eval_samples.extend([s for s in unique if s['is_song_negative']])
        samples.extend(unique * max(1, int(rep_s)))
    if args.culane_root and args.culane_list:
        culane = load_culane_samples(
            args.culane_root, args.culane_list, max_samples=args.culane_max_samples, seed=args.seed
        )
        print(f'[data] loaded {len(culane)} CULane samples from {args.culane_list}', flush=True)
        samples.extend(culane)

    if not samples:
        raise ValueError('No training samples provided! Pass --song-dataset and/or --culane-root/--culane-list.')

    n_neg = sum(1 for s in samples if s['is_song_negative'])
    print(f'[data] total={len(samples)} (song_neg_repeats={n_neg}, unique_song_neg_eval={len(neg_eval_samples)})', flush=True)

    dataset = MixedLaneDataset(samples, train=True, seed=args.seed)
    loader = DataLoader(
        dataset,
        batch_size=args.batch_size,
        shuffle=True,
        num_workers=args.workers,
        pin_memory=(args.device.startswith('cuda')),
        collate_fn=collate_lane_batch,
        drop_last=False,
    )

    model = load_trainable_model(weights=args.weights, device=args.device)
    backbone_params = list(model.backbone.parameters())
    head_params = list(model.neck.parameters()) + list(model.bbox_head.parameters())
    optimizer = torch.optim.AdamW(
        [
            {'params': backbone_params, 'lr': args.lr * args.backbone_lr_mult},
            {'params': head_params, 'lr': args.lr},
        ],
        weight_decay=args.weight_decay,
    )

    total_epochs = max(1, args.epochs)

    def lr_lambda(ep: int) -> float:
        if ep < args.warmup_epochs:
            return float(ep + 1) / float(max(1, args.warmup_epochs))
        progress = float(ep - args.warmup_epochs) / float(max(1, total_epochs - args.warmup_epochs))
        return max(0.05, 0.5 * (1.0 + math.cos(math.pi * progress)))

    scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, lr_lambda)
    use_amp = bool(args.amp and args.device.startswith('cuda'))
    scaler = torch.amp.GradScaler('cuda', enabled=use_amp)

    args.output.mkdir(parents=True, exist_ok=True)
    history: list[dict] = []
    best_score = float('inf')

    # Baseline Song negative FP before training
    base_neg = evaluate_negative_fp(model, neg_eval_samples, args.device)
    print(f'[eval] epoch 0 (pretrained): {base_neg}', flush=True)
    history.append({'epoch': 0, **base_neg})

    for epoch in range(1, total_epochs + 1):
        t0 = time.time()
        model.train()
        sums = {'loss_total': 0.0, 'loss_cls': 0.0, 'loss_reg_xytl': 0.0, 'loss_iou': 0.0}
        steps = 0

        for imgs, metas, _ in loader:
            imgs = imgs.to(args.device, non_blocking=True)
            optimizer.zero_grad(set_to_none=True)
            with torch.amp.autocast('cuda', enabled=use_amp):
                feats = model.neck(model.backbone(imgs))
                loss_dict = model.bbox_head.loss(feats, metas)
                loss = sum(loss_dict.values())
            if not torch.isfinite(loss):
                raise RuntimeError(f'Non-finite loss at epoch {epoch}: {loss_dict}')
            scaler.scale(loss).backward()
            scaler.unscale_(optimizer)
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            scaler.step(optimizer)
            scaler.update()

            sums['loss_total'] += float(loss.item())
            for k in ('loss_cls', 'loss_reg_xytl', 'loss_iou'):
                if k in loss_dict:
                    sums[k] += float(loss_dict[k].item())
            steps += 1

        scheduler.step()
        avg = {k: round(v / float(max(1, steps)), 5) for k, v in sums.items()}
        neg_metrics = evaluate_negative_fp(model, neg_eval_samples, args.device)
        elapsed = round(time.time() - t0, 2)
        record = {
            'epoch': epoch,
            'elapsed_s': elapsed,
            'lr_head': round(optimizer.param_groups[1]['lr'], 8),
            **avg,
            **neg_metrics,
        }
        history.append(record)
        print(f'[epoch {epoch:02d}/{total_epochs}] {record}', flush=True)

        save_checkpoint(model, args.output / 'latest.pth', epoch, record)
        score = neg_metrics['neg_pred_lanes'] if neg_eval_samples else avg['loss_total']
        if score <= best_score:
            best_score = score
            save_checkpoint(model, args.output / 'best.pth', epoch, record)
        (args.output / 'metrics_history.json').write_text(
            json.dumps(history, indent=2, ensure_ascii=False) + '\n', encoding='utf-8'
        )

    print(f'[done] saved checkpoints & metrics to {args.output}', flush=True)


if __name__ == '__main__':
    main()
