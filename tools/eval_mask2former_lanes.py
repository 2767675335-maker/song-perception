#!/usr/bin/env python3
"""Zero-shot benchmark of Mask2Former (Mapillary Vistas) for Song visible lane segments."""
from __future__ import annotations

import argparse
from collections import Counter
import json
import sys
import time
from pathlib import Path

import cv2
import numpy as np
import torch
import torch.nn.functional as F

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
if str(ROOT / 'tools') not in sys.path:
    sys.path.insert(0, str(ROOT / 'tools'))

from evaluate_lane_holdout import counts, metrics, rasterize

SIZE = (960, 540)
KITTI_IMG = ROOT / 'data/processed/kitti_format/training/image_2'
OUT_DIR = ROOT / 'outputs/road_training/lane_mask2former_zero_shot'
LANE_GENERAL_ID = 24
DEFAULT_MODEL_DIR = Path('/mnt/c/Users/27676/AI/hf_cache/mask2former-swin-large-mapillary-vistas-semantic')


def load_blind_set(name: str, manifest_path: Path, ann_path: Path, img_dir: Path):
    m = json.loads(manifest_path.read_text(encoding='utf-8'))
    a = json.loads(ann_path.read_text(encoding='utf-8'))
    ann_frames = a.get('frames', {})
    rows = []
    for entry in m['frames']:
        fid = entry['frame']
        if fid not in ann_frames:
            continue
        fname = entry.get('source_file') or f'{fid}.png'
        img = cv2.imread(str(img_dir / fname))
        if img is None:
            raise FileNotFoundError(img_dir / fname)
        if img.shape[1] != SIZE[0] or img.shape[0] != SIZE[1]:
            img = cv2.resize(img, SIZE, interpolation=cv2.INTER_AREA)
        gt_lines = [
            ln['points'] if isinstance(ln, dict) else ln
            for ln in ann_frames[fid].get('lines', [])
            if (ln.get('points') if isinstance(ln, dict) else ln)
        ]
        rows.append({'frame': fid, 'image': img, 'gt': gt_lines, 'ref': rasterize(gt_lines)})
    return name, rows


def infer_semantic_prob(model, processor, bgr_img: np.ndarray, device: torch.device, dtype: torch.dtype):
    """Return (lane_prob_hw float32 in [0,1], argmax_hw int64) at bgr_img HxW."""
    rgb = cv2.cvtColor(bgr_img, cv2.COLOR_BGR2RGB)
    h, w = bgr_img.shape[:2]
    inputs = processor(images=rgb, return_tensors='pt')
    pixel_values = inputs['pixel_values'].to(device=device, dtype=dtype)
    pixel_mask = inputs.get('pixel_mask')
    if pixel_mask is not None:
        pixel_mask = pixel_mask.to(device=device)
    with torch.no_grad():
        outputs = model(pixel_values=pixel_values, pixel_mask=pixel_mask)
        mask_cls = F.softmax(outputs.class_queries_logits.float(), dim=-1)[..., :-1]  # [B, Q, C]
        mask_pred = outputs.masks_queries_logits.float().sigmoid()  # [B, Q, Hm, Wm]
        sem = torch.einsum('bqc,bqhw->bchw', mask_cls, mask_pred)  # [B, C, Hm, Wm]
        sem = F.interpolate(sem, size=(h, w), mode='bilinear', align_corners=False)[0]
        lane_prob = sem[LANE_GENERAL_ID].clamp(0.0, 1.0).cpu().numpy()
        argmax_map = sem.argmax(dim=0).cpu().numpy().astype(np.int32)
    return lane_prob, argmax_map


def infer_multiscale(model, processor, bgr_img: np.ndarray, device: torch.device, dtype: torch.dtype, road_top_frac: float = 0.36):
    """Full image + lower road crop blended for distant thin lane markings."""
    full_prob, full_argmax = infer_semantic_prob(model, processor, bgr_img, device, dtype)
    h, w = bgr_img.shape[:2]
    y0 = int(round(h * road_top_frac))
    crop = bgr_img[y0:, :, :]
    crop_prob, crop_argmax = infer_semantic_prob(model, processor, crop, device, dtype)
    merged_prob = full_prob.copy()
    merged_prob[y0:, :] = np.maximum(merged_prob[y0:, :], crop_prob)
    merged_argmax = full_argmax.copy()
    # Promote crop lane predictions where full missed it
    promote = (crop_argmax == LANE_GENERAL_ID)
    merged_argmax[y0:, :][promote] = LANE_GENERAL_ID
    return full_prob, full_argmax, merged_prob, merged_argmax


def _polyline_length(pts: np.ndarray) -> float:
    if len(pts) < 2:
        return 0.0
    return float(np.linalg.norm(np.diff(pts, axis=0), axis=1).sum())


def _simplify_and_clip(pts: np.ndarray, w: int, h: int, step: int = 3) -> np.ndarray:
    if len(pts) > 2:
        idx = list(range(0, len(pts), step))
        if idx[-1] != len(pts) - 1:
            idx.append(len(pts) - 1)
        pts = pts[idx]
    pts[:, 0] = np.clip(pts[:, 0], 0.0, float(w - 1))
    pts[:, 1] = np.clip(pts[:, 1], 0.0, float(h - 1))
    return pts


def decode_mask_to_segments(
    mask: np.ndarray,
    min_area: int = 24,
    min_length: float = 16.0,
    min_angle_deg: float = 10.0,
    max_row_jump: float = 16.0,
    max_row_width: int = 85,
) -> list[list[list[float]]]:
    """Convert a binary lane-marking mask into Song visible painted polyline segments."""
    h, w = mask.shape[:2]
    num_labels, labels, stats, _ = cv2.connectedComponentsWithStats(mask.astype(np.uint8), connectivity=8)
    segments: list[list[list[float]]] = []
    for cid in range(1, num_labels):
        area = int(stats[cid, cv2.CC_STAT_AREA])
        if area < min_area:
            continue
        x0 = int(stats[cid, cv2.CC_STAT_LEFT])
        y0 = int(stats[cid, cv2.CC_STAT_TOP])
        bw = int(stats[cid, cv2.CC_STAT_WIDTH])
        bh = int(stats[cid, cv2.CC_STAT_HEIGHT])
        if bh < 4 and bw < 16:
            continue

        ys_all, xs_all = np.nonzero(labels[y0:y0 + bh, x0:x0 + bw] == cid)
        ys_all = ys_all + y0
        xs_all = xs_all + x0
        if len(ys_all) < min_area:
            continue

        # Reject wide filled blobs (e.g., arrows, solid crosswalk patches) and near-horizontal stop bars
        pts_raw = np.column_stack([xs_all.astype(np.float64), ys_all.astype(np.float64)])
        centered = pts_raw - pts_raw.mean(axis=0, keepdims=True)
        cov = np.cov(centered.T)
        eigvals, eigvecs = np.linalg.eigh(cov)
        major_vec = eigvecs[:, 1]
        minor_std = float(np.sqrt(max(eigvals[0], 1e-6)))
        major_std = float(np.sqrt(max(eigvals[1], 1e-6)))
        angle_from_horiz = float(np.degrees(np.arctan2(abs(major_vec[1]), abs(major_vec[0]))))
        if angle_from_horiz < min_angle_deg and bh < 18:
            continue
        # If component is almost circular/fat blob, skip
        if major_std / minor_std < 1.8 and area > 200:
            continue

        # Row-wise centerline extraction along y
        unique_ys = np.unique(ys_all)
        if len(unique_ys) >= 4:
            sub_pts: list[list[float]] = []
            prev_x = None
            prev_y = None
            for y in unique_ys:
                row_xs = xs_all[ys_all == y]
                if len(row_xs) == 0 or (row_xs.max() - row_xs.min()) > max_row_width:
                    if len(sub_pts) >= 2:
                        arr = _simplify_and_clip(np.asarray(sub_pts, dtype=np.float64), w, h)
                        if _polyline_length(arr) >= min_length:
                            segments.append(arr.tolist())
                    sub_pts = []
                    prev_x, prev_y = None, None
                    continue
                cx = float(row_xs.mean())
                if prev_x is not None and (abs(cx - prev_x) > max_row_jump or (y - prev_y) > 4):
                    if len(sub_pts) >= 2:
                        arr = _simplify_and_clip(np.asarray(sub_pts, dtype=np.float64), w, h)
                        if _polyline_length(arr) >= min_length:
                            segments.append(arr.tolist())
                    sub_pts = []
                sub_pts.append([cx, float(y)])
                prev_x, prev_y = cx, int(y)
            if len(sub_pts) >= 2:
                arr = _simplify_and_clip(np.asarray(sub_pts, dtype=np.float64), w, h)
                if _polyline_length(arr) >= min_length:
                    segments.append(arr.tolist())
        else:
            # Very shallow longitudinal segment: trace endpoints along major PCA axis
            proj = centered @ major_vec
            p_min = pts_raw.mean(axis=0) + proj.min() * major_vec
            p_max = pts_raw.mean(axis=0) + proj.max() * major_vec
            arr = _simplify_and_clip(np.vstack([p_min, p_max]), w, h, step=1)
            if _polyline_length(arr) >= min_length:
                segments.append(arr.tolist())

    return segments


def draw_lines(img: np.ndarray, lines: list[list[list[float]]], color: tuple[int, int, int], title: str) -> np.ndarray:
    canvas = img.copy()
    for pts in lines:
        arr = np.rint(np.asarray(pts, dtype=np.float64)).astype(np.int32)
        if len(arr) >= 2:
            cv2.polylines(canvas, [arr], False, color, 2, cv2.LINE_AA)
    cv2.putText(canvas, f'{title} ({len(lines)})', (10, 26), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 0, 0), 4, cv2.LINE_AA)
    cv2.putText(canvas, f'{title} ({len(lines)})', (10, 26), cv2.FONT_HERSHEY_SIMPLEX, 0.7, color, 2, cv2.LINE_AA)
    return canvas


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--model-dir', type=Path, default=DEFAULT_MODEL_DIR)
    ap.add_argument('--out-dir', type=Path, default=OUT_DIR)
    ap.add_argument('--smoke-only', action='store_true')
    ap.add_argument('--cpu', action='store_true')
    args = ap.parse_args()

    from transformers import AutoImageProcessor, Mask2FormerForUniversalSegmentation

    args.out_dir.mkdir(parents=True, exist_ok=True)
    device = torch.device('cpu' if args.cpu or not torch.cuda.is_available() else 'cuda')
    dtype = torch.float16 if device.type == 'cuda' else torch.float32
    print(f'Loading Mask2Former from {args.model_dir} on {device} ({dtype})...', flush=True)
    processor = AutoImageProcessor.from_pretrained(str(args.model_dir), local_files_only=True)
    model = Mask2FormerForUniversalSegmentation.from_pretrained(
        str(args.model_dir),
        local_files_only=True,
        torch_dtype=dtype,
    ).to(device)
    model.eval()
    id2label = model.config.id2label
    print('Check labels:', {k: id2label[k] for k in (2, 13, 23, 24, 55) if k in id2label}, flush=True)
    assert id2label[LANE_GENERAL_ID] == 'Lane Marking - General', id2label[LANE_GENERAL_ID]

    if args.smoke_only:
        dummy = cv2.imread(str(KITTI_IMG / '004993.png'))
        dummy = cv2.resize(dummy, SIZE, interpolation=cv2.INTER_AREA)
        if device.type == 'cuda':
            torch.cuda.reset_peak_memory_stats()
        t0 = time.perf_counter()
        prob, amax = infer_semantic_prob(model, processor, dummy, device, dtype)
        dt = (time.perf_counter() - t0) * 1000.0
        peak_mb = torch.cuda.max_memory_allocated() / 1e6 if device.type == 'cuda' else 0.0
        segs = decode_mask_to_segments(amax == LANE_GENERAL_ID)
        print(f'Smoke OK: {dt:.1f} ms, peak_vram={peak_mb:.1f} MB, lane_px={(amax == LANE_GENERAL_ID).sum()}, prob_max={prob.max():.3f}, segs={len(segs)}', flush=True)
        return

    sets = [
        load_blind_set(
            'lane_independent_kitti_audit_v2',
            ROOT / 'outputs/road_training/lane_independent_kitti/blind/manifest.json',
            ROOT / 'outputs/road_training/lane_independent_kitti/annotations_assistant_audit_v2.json',
            KITTI_IMG,
        ),
        load_blind_set(
            'lane_day_kitti_six_drives_1211',
            ROOT / 'data/processed/lane_day_kitti_six_drives_1211/manifest.json',
            ROOT / 'data/processed/lane_day_kitti_six_drives_1211/annotations.json',
            KITTI_IMG,
        ),
        load_blind_set(
            'lane_day_kitti_reserve_1211',
            ROOT / 'data/processed/lane_day_kitti_reserve_1211/manifest.json',
            ROOT / 'data/processed/lane_day_kitti_reserve_1211/annotations.json',
            KITTI_IMG,
        ),
    ]
    neg_name, neg_rows = load_blind_set(
        'lane_kitti_curb_negatives_train',
        ROOT / 'data/processed/lane_kitti_curb_negatives_train/manifest.json',
        ROOT / 'data/processed/lane_kitti_curb_negatives_train/annotations.json',
        KITTI_IMG,
    )

    # Also evaluate codex annotations on the same 12 frames
    codex_ann = json.loads((ROOT / 'outputs/road_training/lane_independent_kitti/annotations_codex.json').read_text(encoding='utf-8'))['frames']
    codex_refs = {
        fid: rasterize([ln['points'] if isinstance(ln, dict) else ln for ln in entry.get('lines', []) if (ln.get('points') if isinstance(ln, dict) else ln)])
        for fid, entry in codex_ann.items()
    }

    # Cache predictions once per frame (fast!)
    cache_blind: dict[str, dict] = {}
    t_all = time.perf_counter()
    for name, rows in sets:
        for r in rows:
            fp, fa, mp, ma = infer_multiscale(model, processor, r['image'], device, dtype)
            cache_blind[r['frame']] = {
                'full_prob': fp, 'full_argmax': fa,
                'ms_prob': mp, 'ms_argmax': ma,
                'ref': r['ref'], 'set': name, 'image': r['image'], 'gt': r['gt'],
            }
    infer_ms = (time.perf_counter() - t_all) * 1000.0 / max(1, len(cache_blind))
    print(f'Inferred 22 blind frames (full+crop multiscale) in avg {infer_ms:.1f} ms/frame', flush=True)

    cache_neg: dict[str, dict] = {}
    for r in neg_rows:
        fp, fa, mp, ma = infer_multiscale(model, processor, r['image'], device, dtype)
        cache_neg[r['frame']] = {'full_prob': fp, 'full_argmax': fa, 'ms_prob': mp, 'ms_argmax': ma}
    print(f'Inferred {len(cache_neg)} curb-negative frames', flush=True)

    variants = [
        ('full_argmax', lambda d: d['full_argmax'] == LANE_GENERAL_ID),
        ('full_p0.30', lambda d: d['full_prob'] >= 0.30),
        ('full_p0.40', lambda d: d['full_prob'] >= 0.40),
        ('full_p0.50', lambda d: d['full_prob'] >= 0.50),
        ('ms_argmax', lambda d: d['ms_argmax'] == LANE_GENERAL_ID),
        ('ms_p0.30', lambda d: d['ms_prob'] >= 0.30),
        ('ms_p0.40', lambda d: d['ms_prob'] >= 0.40),
        ('ms_p0.50', lambda d: d['ms_prob'] >= 0.50),
    ]

    summary = {'avg_ms_per_frame_multiscale': round(infer_ms, 2), 'variants': {}}
    best_name, best_f1 = None, -1.0
    for vname, mask_fn in variants:
        per_set = {}
        agg = Counter()
        codex_tot = Counter()
        for sname, rows in sets:
            tot = Counter()
            for r in rows:
                d = cache_blind[r['frame']]
                segs = decode_mask_to_segments(mask_fn(d))
                tot.update(counts(rasterize(segs), d['ref']))
                if sname == 'lane_independent_kitti_audit_v2' and r['frame'] in codex_refs:
                    codex_tot.update(counts(rasterize(segs), codex_refs[r['frame']]))
            per_set[sname] = metrics(tot)
            agg.update(tot)
        per_set['lane_independent_kitti_codex'] = metrics(codex_tot)
        per_set['AGG_22FR'] = metrics(agg)
        neg_fp = 0
        for fid, d in cache_neg.items():
            neg_fp += len(decode_mask_to_segments(mask_fn(d)))
        per_set['curb_neg_21fr_fp'] = neg_fp
        summary['variants'][vname] = per_set
        a = per_set['AGG_22FR']
        c = per_set['lane_independent_kitti_codex']
        print(
            f"[Mask2Former {vname:11s}] AGG_22FR F1={a['f1']:.4f} (P={a['precision']:.4f} R={a['recall']:.4f} TP={a['tp']} FP={a['fp']} FN={a['fn']}) "
            f"| ind12_codex F1={c['f1']:.4f} | curb21_FP={neg_fp}",
            flush=True,
        )
        if a['f1'] > best_f1:
            best_f1 = a['f1']
            best_name = vname

    summary['best_variant'] = best_name
    out_json = args.out_dir / 'mask2former_zero_shot_eval.json'
    out_json.write_text(json.dumps(summary, indent=2) + '\n', encoding='utf-8')
    print(f'Best variant: {best_name} (AGG_22FR F1={best_f1:.4f}) -> saved {out_json}', flush=True)

    # Save visual comparison grid for first 8 blind frames using best variant
    best_fn = dict(variants)[best_name]
    vis_rows = []
    for fid in list(cache_blind.keys())[:8]:
        d = cache_blind[fid]
        segs = decode_mask_to_segments(best_fn(d))
        p_gt = draw_lines(d['image'], d['gt'], (255, 0, 255), f'{fid} GT')
        p_m2f = draw_lines(d['image'], segs, (0, 255, 0), f'M2F {best_name}')
        # Overlay probability heatmap tint
        heat = (np.clip(d['ms_prob'], 0, 1) * 255).astype(np.uint8)
        heat_c = cv2.applyColorMap(heat, cv2.COLORMAP_JET)
        p_heat = cv2.addWeighted(d['image'], 0.6, heat_c, 0.4, 0)
        vis_rows.append(np.hstack([p_gt, p_m2f, p_heat]))
    vis_path = args.out_dir / 'visual_compare_top8.jpg'
    cv2.imwrite(str(vis_path), np.vstack(vis_rows), [int(cv2.IMWRITE_JPEG_QUALITY), 88])
    print('Saved visual grid:', vis_path, flush=True)


if __name__ == '__main__':
    main()
