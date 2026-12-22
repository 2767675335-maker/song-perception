#!/usr/bin/env python3
"""Train native high-res (512x960) SegFormer-B2 for Song visible lane markings."""
from __future__ import annotations

import argparse
import json
import random
import sys
import time
from pathlib import Path

import cv2
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader, Dataset

IMG_H, IMG_W = 512, 960
IMAGENET_MEAN = np.array([0.485, 0.456, 0.406], dtype=np.float32)
IMAGENET_STD = np.array([0.229, 0.224, 0.225], dtype=np.float32)
DEFAULT_BACKBONE = 'nvidia/segformer-b2-finetuned-cityscapes-1024-1024'


def read_culane_lines(path: Path) -> list[list[list[float]]]:
    if not path.is_file():
        return []
    lines = []
    for row in path.read_text(encoding='utf-8', errors='ignore').splitlines():
        vals = [float(v) for v in row.strip().split()]
        if len(vals) >= 4 and len(vals) % 2 == 0:
            lines.append([[vals[i], vals[i + 1]] for i in range(0, len(vals), 2)])
    return lines


def build_three_state_mask(
    image_bgr: np.ndarray,
    polylines: list[list[list[float]]],
    *,
    is_culane: bool = False,
    thickness: int = 5,
    paint_contrast_thr: float = 6.0,
) -> np.ndarray:
    """Build target mask in {0: bg, 1: visible lane, -1: ignore gap on CULane curves}."""
    h, w = image_bgr.shape[:2]
    mask = np.zeros((h, w), dtype=np.float32)
    if not polylines:
        return mask

    if not is_culane:
        for pts in polylines:
            arr = np.rint(np.asarray(pts, dtype=np.float64)).astype(np.int32)
            if len(arr) >= 2:
                cv2.polylines(mask, [arr], False, 1.0, thickness)
        return mask

    # For CULane full curves: mark positive where local bright ridge confirms visible paint;
    # mark -1 (ignore) on occluded/dark asphalt gaps in daytime so model learns visible segments!
    y_luma = cv2.cvtColor(image_bgr, cv2.COLOR_BGR2YCrCb)[:, :, 0].astype(np.float32)
    road_luma = float(y_luma[int(h * 0.45) :, :].mean())
    is_dark_night = road_luma < 52.0
    if is_dark_night:
        for pts in polylines:
            arr = np.rint(np.asarray(pts, dtype=np.float64)).astype(np.int32)
            if len(arr) >= 2:
                cv2.polylines(mask, [arr], False, 1.0, thickness)
        return mask

    lightness = cv2.cvtColor(image_bgr, cv2.COLOR_BGR2HLS)[:, :, 1].astype(np.float32)
    for pts_raw in polylines:
        xy = np.asarray(pts_raw, dtype=np.float64)
        if len(xy) < 2:
            continue
        dist = np.r_[0.0, np.linalg.norm(np.diff(xy, axis=0), axis=1).cumsum()]
        if dist[-1] < 8.0:
            continue
        offs = np.arange(0.0, dist[-1] + 0.01, 2.0)
        pts = np.column_stack([np.interp(offs, dist, xy[:, 0]), np.interp(offs, dist, xy[:, 1])])
        dirs = np.gradient(pts, axis=0)
        norms = np.maximum(np.linalg.norm(dirs, axis=1, keepdims=True), 1e-4)
        normal = np.column_stack([-dirs[:, 1], dirs[:, 0]]) / norms
        coords = pts[:, None, :] + normal[:, None, :] * np.arange(-12, 13)[None, :, None]
        mx, my = coords[:, :, 0].astype(np.float32), coords[:, :, 1].astype(np.float32)
        prof = cv2.remap(lightness, mx, my, cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)
        ridge = prof[:, 10:15].max(axis=1)
        left = np.median(prof[:, 2:7], axis=1)
        right = np.median(prof[:, 18:23], axis=1)
        contrast = ridge - np.maximum(left, right)
        is_vis = contrast >= paint_contrast_thr

        # First paint full curve as ignore (-1), then overwrite visible portions with 1.0
        cv2.polylines(mask, [np.rint(pts).astype(np.int32)], False, -1.0, thickness)
        for i in range(len(pts) - 1):
            if is_vis[i] or is_vis[i + 1]:
                p0 = (int(round(pts[i, 0])), int(round(pts[i, 1])))
                p1 = (int(round(pts[i + 1, 0])), int(round(pts[i + 1, 1])))
                cv2.line(mask, p0, p1, 1.0, thickness)
    return mask


def masked_bce_dice_loss(logits: torch.Tensor, target: torch.Tensor, pos_weight: float = 6.0) -> torch.Tensor:
    """Compute BCE + Soft Dice strictly over valid pixels (target >= 0, ignoring -1)."""
    valid = target >= 0.0
    if not valid.any():
        return logits.sum() * 0.0
    l_valid = logits[valid]
    t_valid = target[valid]
    pw = torch.tensor(pos_weight, device=logits.device, dtype=logits.dtype)
    bce = F.binary_cross_entropy_with_logits(l_valid, t_valid, pos_weight=pw)

    probs = torch.sigmoid(logits) * valid.float()
    tgt = torch.clamp(target, min=0.0) * valid.float()
    inter = (probs * tgt).sum()
    denom = probs.sum() + tgt.sum() + 1.0
    dice = 1.0 - (2.0 * inter + 1.0) / denom
    return bce + dice


class VisibleLaneSegDataset(Dataset):
    def __init__(self, samples: list[dict], train: bool = True, seed: int = 666, thickness: int = 5, overexposure_aug: bool = False):
        self.samples = samples
        self.train = train
        self.rng = random.Random(seed)
        self.thickness = int(thickness)
        self.overexposure_aug = bool(overexposure_aug)

    def __len__(self) -> int:
        return len(self.samples)

    def __getitem__(self, idx: int):
        item = self.samples[idx]
        img = cv2.imread(str(item['image_path']))
        if img is None:
            raise FileNotFoundError(item['image_path'])
        oh, ow = img.shape[:2]
        img = cv2.resize(img, (IMG_W, IMG_H), interpolation=cv2.INTER_LINEAR)

        polys_raw = item['polylines']
        if polys_raw is None:
            polys_raw = read_culane_lines(item['lines_path'])
        # Scale polylines from original coordinates (or 960x540 for KITTI pseudo) to (IMG_W, IMG_H)
        src_w = float(item.get('src_w') or ow)
        src_h = float(item.get('src_h') or oh)
        sx, sy = IMG_W / src_w, IMG_H / src_h
        polys = [[[float(x) * sx, float(y) * sy] for x, y in ln] for ln in polys_raw]

        mask = build_three_state_mask(img, polys, is_culane=item.get('is_culane', False), thickness=self.thickness)

        if self.train:
            if self.rng.random() < 0.5:
                img = np.ascontiguousarray(img[:, ::-1, :])
                mask = np.ascontiguousarray(mask[:, ::-1])
            if self.rng.random() < 0.7:
                alpha = self.rng.uniform(0.70, 1.30)
                beta = self.rng.uniform(-25.0, 25.0)
                img = np.clip(img.astype(np.float32) * alpha + beta, 0, 255).astype(np.uint8)
            if self.overexposure_aug and self.rng.random() < 0.30:
                if self.rng.random() < 0.5:
                    gamma = self.rng.uniform(0.45, 1.65)
                    lut = np.clip(((np.arange(256, dtype=np.float32) / 255.0) ** gamma) * 255.0, 0, 255).astype(np.uint8)
                    img = cv2.LUT(img, lut)
                else:
                    alpha = self.rng.uniform(1.15, 1.55)
                    beta = self.rng.uniform(25.0, 70.0)
                    img = np.clip(img.astype(np.float32) * alpha + beta, 0, 255).astype(np.uint8)

        rgb = cv2.cvtColor(img, cv2.COLOR_BGR2RGB).astype(np.float32) / 255.0
        rgb = (rgb - IMAGENET_MEAN) / IMAGENET_STD
        tensor_x = torch.from_numpy(rgb).permute(2, 0, 1).contiguous()
        tensor_y = torch.from_numpy(mask).unsqueeze(0).contiguous()
        return tensor_x, tensor_y


def load_song_dataset(manifest_path: Path, ann_path: Path, img_root: Path, repeat: int = 1) -> list[dict]:
    m = json.loads(manifest_path.read_text(encoding='utf-8'))
    a = json.loads(ann_path.read_text(encoding='utf-8'))
    af = a.get('frames', {})
    src_size = a.get('image_size') or [960, 540]
    base = []
    for entry in m.get('frames', []):
        fid = entry['frame']
        if fid not in af:
            continue
        fname = entry.get('source_file') or f'{fid}.png'
        img_p = img_root / fname
        if not img_p.is_file():
            raise FileNotFoundError(f'Missing Song image: {img_p}')
        lines = [
            ln['points'] if isinstance(ln, dict) else ln
            for ln in af[fid].get('lines', [])
            if (ln.get('points') if isinstance(ln, dict) else ln)
        ]
        base.append({
            'image_path': img_p,
            'polylines': lines,
            'lines_path': None,
            'src_w': src_size[0],
            'src_h': src_size[1],
            'is_culane': False,
            'is_neg': len(lines) == 0,
        })
    return base * max(1, int(repeat))


def load_culane_dataset(culane_root: Path, list_path: Path, max_samples: int = 4000, seed: int = 666) -> list[dict]:
    rows = [r.strip().split()[0].lstrip('/') for r in list_path.read_text(encoding='utf-8').splitlines() if r.strip()]
    rng = random.Random(seed)
    if max_samples > 0 and len(rows) > max_samples:
        rows = rng.sample(rows, max_samples)
    out = []
    for rel in rows:
        img_p = culane_root / rel
        if not img_p.is_file():
            continue
        out.append({
            'image_path': img_p,
            'polylines': None,
            'lines_path': img_p.with_suffix('.lines.txt'),
            'is_culane': True,
            'is_neg': False,
        })
    return out


def load_tusimple_dataset(tusimple_root: Path, max_samples: int = 2000, seed: int = 666) -> list[dict]:
    """Load TuSimple JSONL highway lane annotations as 3-state visible-paint samples."""
    label_files = sorted(tusimple_root.rglob('label_data_*.json'))
    if not label_files:
        return []
    candidates = []
    for lf in label_files:
        base_dir = lf.parent
        for row in lf.read_text(encoding='utf-8', errors='ignore').splitlines():
            row = row.strip()
            if not row:
                continue
            try:
                rec = json.loads(row)
            except json.JSONDecodeError:
                continue
            raw_file = rec.get('raw_file')
            h_samples = rec.get('h_samples') or []
            lanes = rec.get('lanes') or []
            if not raw_file or not h_samples or not lanes:
                continue
            polys = []
            for xs in lanes:
                pts = [[float(x), float(y)] for x, y in zip(xs, h_samples) if x >= 0]
                if len(pts) >= 2:
                    polys.append(pts)
            if polys:
                candidates.append((base_dir / raw_file, polys))
    rng = random.Random(seed)
    if max_samples > 0 and len(candidates) > max_samples:
        rng.shuffle(candidates)
    out = []
    for img_p, polys in candidates:
        if max_samples > 0 and len(out) >= max_samples:
            break
        if not img_p.is_file():
            continue
        out.append({
            'image_path': img_p,
            'polylines': polys,
            'lines_path': None,
            'src_w': None,
            'src_h': None,
            'is_culane': True,
            'is_neg': False,
        })
    return out


def build_lane_model(arch: str, backbone: str):
    """Instantiate segmentation model and return (model, encoder_params, decoder_params)."""
    if arch == 'segformer':
        from transformers import SegformerForSemanticSegmentation

        model = SegformerForSemanticSegmentation.from_pretrained(
            backbone, num_labels=1, ignore_mismatched_sizes=True
        )
        return model, list(model.segformer.parameters()), list(model.decode_head.parameters())
    if arch == 'upernet_convnext':
        from transformers import UperNetForSemanticSegmentation

        model = UperNetForSemanticSegmentation.from_pretrained(
            backbone, num_labels=1, ignore_mismatched_sizes=True, use_auxiliary_head=False
        )
        return model, list(model.backbone.parameters()), list(model.decode_head.parameters())
    raise ValueError(f'Unsupported arch: {arch}')


def eval_curb_negatives(model: nn.Module, neg_samples: list[dict], device: torch.device) -> dict:
    if not neg_samples:
        return {'neg_frames': 0, 'mean_fp_frac': 0.0}
    ds = VisibleLaneSegDataset(neg_samples, train=False)
    was_train = model.training
    model.eval()
    fp_fracs = []
    with torch.no_grad():
        for i in range(len(ds)):
            x, _ = ds[i]
            x = x.unsqueeze(0).to(device)
            logits = model(pixel_values=x).logits
            logits = F.interpolate(logits, size=(IMG_H, IMG_W), mode='bilinear', align_corners=False)
            pred = (torch.sigmoid(logits) >= 0.50).float()
            fp_fracs.append(float(pred.mean().item()))
    if was_train:
        model.train()
    return {
        'neg_frames': len(neg_samples),
        'mean_fp_frac': round(float(np.mean(fp_fracs)), 6),
    }


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--song-dataset', nargs=4, action='append', metavar=('MANIFEST', 'ANN', 'IMG_ROOT', 'REPEAT'), default=[])
    ap.add_argument('--culane-root', type=Path, default=None)
    ap.add_argument('--culane-list', type=Path, default=None)
    ap.add_argument('--culane-max-samples', type=int, default=4000)
    ap.add_argument('--tusimple-root', type=Path, default=None)
    ap.add_argument('--tusimple-max-samples', type=int, default=2000)
    ap.add_argument('--arch', choices=['segformer', 'upernet_convnext'], default='segformer')
    ap.add_argument('--backbone', type=str, default=DEFAULT_BACKBONE)
    ap.add_argument('--thickness', type=int, default=5, help='Lane polyline mask thickness in pixels (use 3 for thin centerlines)')
    ap.add_argument('--overexposure-aug', action='store_true', help='Add strong gamma/glare overexposure aug for bright highways')
    ap.add_argument('--data-parallel', action='store_true', help='Enable nn.DataParallel across multiple GPUs')
    ap.add_argument('--epochs', type=int, default=15)
    ap.add_argument('--batch-size', type=int, default=8)
    ap.add_argument('--grad-accum', type=int, default=1, help='Gradient accumulation steps')
    ap.add_argument('--lr', type=float, default=1e-4)
    ap.add_argument('--backbone-lr-mult', type=float, default=0.2)
    ap.add_argument('--workers', type=int, default=2)
    ap.add_argument('--amp', action='store_true')
    ap.add_argument('--seed', type=int, default=666)
    ap.add_argument('--output', type=Path, required=True)
    args = ap.parse_args()

    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

    samples = []
    neg_eval = []
    for mp, ap_p, ir, rep in args.song_dataset:
        uniq = load_song_dataset(Path(mp), Path(ap_p), Path(ir), repeat=1)
        neg_eval.extend([s for s in uniq if s['is_neg']])
        samples.extend(uniq * max(1, int(rep)))
    if args.culane_root and args.culane_list:
        cul = load_culane_dataset(args.culane_root, args.culane_list, max_samples=args.culane_max_samples, seed=args.seed)
        print(f'[data] loaded {len(cul)} CULane samples', flush=True)
        samples.extend(cul)
    if args.tusimple_root:
        tus = load_tusimple_dataset(args.tusimple_root, max_samples=args.tusimple_max_samples, seed=args.seed)
        print(f'[data] loaded {len(tus)} TuSimple samples', flush=True)
        samples.extend(tus)
    assert samples, 'No training samples provided!'
    print(f'[data] total={len(samples)} (neg_eval_unique={len(neg_eval)})', flush=True)

    use_drop_last = bool(args.arch == 'upernet_convnext' or args.data_parallel)
    loader = DataLoader(
        VisibleLaneSegDataset(samples, train=True, seed=args.seed, thickness=args.thickness, overexposure_aug=args.overexposure_aug),
        batch_size=args.batch_size, shuffle=True, num_workers=args.workers,
        pin_memory=(device.type == 'cuda'), drop_last=use_drop_last,
    )

    raw_model, enc_params, dec_params = build_lane_model(args.arch, args.backbone)
    raw_model = raw_model.to(device)
    use_dp = bool(args.data_parallel and device.type == 'cuda' and torch.cuda.device_count() > 1)
    train_model = nn.DataParallel(raw_model) if use_dp else raw_model
    if use_dp:
        print(f'[model] DataParallel enabled across {torch.cuda.device_count()} GPUs (arch={args.arch})', flush=True)

    opt = torch.optim.AdamW(
        [{'params': enc_params, 'lr': args.lr * args.backbone_lr_mult}, {'params': dec_params, 'lr': args.lr}],
        weight_decay=1e-4,
    )
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=max(1, args.epochs), eta_min=args.lr * 0.05)
    scaler = torch.amp.GradScaler('cuda', enabled=(args.amp and device.type == 'cuda'))

    args.output.mkdir(parents=True, exist_ok=True)
    raw_model.config.save_pretrained(args.output)
    history = []
    best_loss = float('inf')

    accum_steps = max(1, int(args.grad_accum))
    for ep in range(1, args.epochs + 1):
        t0 = time.perf_counter()
        train_model.train()
        loss_sum = 0.0
        steps = 0
        opt.zero_grad(set_to_none=True)
        for step_idx, (x, y) in enumerate(loader, start=1):
            x, y = x.to(device, non_blocking=True), y.to(device, non_blocking=True)
            with torch.amp.autocast('cuda', enabled=(args.amp and device.type == 'cuda')):
                logits = train_model(pixel_values=x).logits
                logits = F.interpolate(logits, size=(IMG_H, IMG_W), mode='bilinear', align_corners=False)
                raw_loss = masked_bce_dice_loss(logits, y)
                loss = raw_loss / float(accum_steps)
            scaler.scale(loss).backward()
            if step_idx % accum_steps == 0 or step_idx == len(loader):
                scaler.unscale_(opt)
                torch.nn.utils.clip_grad_norm_(raw_model.parameters(), 5.0)
                scaler.step(opt)
                scaler.update()
                opt.zero_grad(set_to_none=True)
            loss_sum += float(raw_loss.item())
            steps += 1
        sched.step()
        avg_loss = loss_sum / float(max(1, steps))
        neg_stats = eval_curb_negatives(raw_model, neg_eval, device)
        rec = {
            'epoch': ep,
            'elapsed_s': round(time.perf_counter() - t0, 1),
            'lr_head': round(float(opt.param_groups[1]['lr']), 7),
            'loss': round(avg_loss, 5),
            **neg_stats,
        }
        history.append(rec)
        print(f'[epoch {ep:02d}/{args.epochs}] {rec}', flush=True)
        ckpt_obj = {
            'state_dict': raw_model.state_dict(),
            'epoch': ep,
            'metrics': rec,
            'arch': args.arch,
            'backbone': args.backbone,
        }
        torch.save(ckpt_obj, args.output / 'latest.pth')
        if avg_loss < best_loss:
            best_loss = avg_loss
            torch.save(ckpt_obj, args.output / 'best.pth')
        (args.output / 'metrics_history.json').write_text(json.dumps(history, indent=2) + '\n', encoding='utf-8')
    print(f'[done] best_loss={best_loss:.5f} -> {args.output}', flush=True)


if __name__ == '__main__':
    main()
