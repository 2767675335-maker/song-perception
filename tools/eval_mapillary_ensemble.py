#!/usr/bin/env python3
"""Stage 5: Evaluate Mask2Former Semantic + Panoptic + hflip TTA (low-RAM exact 2-model cache)."""
from __future__ import annotations

from collections import Counter
import gc
import json
import sys
import time
from pathlib import Path

import cv2
import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
if str(ROOT / 'tools') not in sys.path:
    sys.path.insert(0, str(ROOT / 'tools'))

from evaluate_clrernet_paint_trim import supported_fragments
from evaluate_lane_holdout import counts, metrics, rasterize
from src.models.lane_mapillary import (
    CLASS_LANE_GENERAL,
    CROSSWALK_IDS,
    NON_ROAD_EDGE_IDS,
    ROAD_CONTEXT_IDS,
    CLASS_RAIL_TRACK,
    MapillaryLaneDetector,
    decode_lane_segments,
)

SIZE = (960, 540)
KITTI_IMG = ROOT / 'data/processed/kitti_format/training/image_2'
OUT_DIR = ROOT / 'outputs/road_training/lane_mask2former_zero_shot'
SEM_DIR = Path('/mnt/c/Users/27676/AI/hf_cache/mask2former-swin-large-mapillary-vistas-semantic')
PAN_DIR = Path('/mnt/c/Users/27676/AI/hf_cache/mask2former-swin-large-mapillary-vistas-panoptic')

# Keep only the exact 11 classes needed by lane decoding + semantic guards (6x less RAM!)
KEEP_IDS = sorted(set(ROAD_CONTEXT_IDS) | set(NON_ROAD_EDGE_IDS) | set(CROSSWALK_IDS) | {CLASS_RAIL_TRACK, CLASS_LANE_GENERAL})
KEEP_ID_MAP = {cid: idx for idx, cid in enumerate(KEEP_IDS)}
LANE_IDX = KEEP_ID_MAP[CLASS_LANE_GENERAL]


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


def infer_compact_sem(det: MapillaryLaneDetector, bgr_img: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Return (lane_prob float16 [H,W], compact_sem uint8 [K,H,W] + max_other uint8 [H,W]) -> low RAM."""
    import torch.nn.functional as F

    def _single(crop_bgr: np.ndarray) -> torch.Tensor:
        rgb = cv2.cvtColor(crop_bgr, cv2.COLOR_BGR2RGB)
        ch, cw = crop_bgr.shape[:2]
        inputs = det.processor(images=rgb, return_tensors='pt')
        pv = inputs['pixel_values'].to(device=det.device, dtype=det.dtype)
        pm = inputs.get('pixel_mask')
        if pm is not None:
            pm = pm.to(device=det.device)
        with torch.no_grad():
            outputs = det.model(pixel_values=pv, pixel_mask=pm)
            mask_cls = F.softmax(outputs.class_queries_logits.float(), dim=-1)[..., :-1]
            mask_pred = outputs.masks_queries_logits.float().sigmoid()
            sem = torch.einsum('bqc,bqhw->bchw', mask_cls, mask_pred)
            sem = F.interpolate(sem, size=(ch, cw), mode='bilinear', align_corners=False)[0]
        return sem

    full_sem = _single(bgr_img)
    h = bgr_img.shape[0]
    y0 = int(round(h * det.road_top_frac))
    crop_sem = _single(bgr_img[y0:, :, :])
    full_sem[:, y0:, :] = 0.5 * (full_sem[:, y0:, :] + crop_sem)
    full_sem[CLASS_LANE_GENERAL, y0:, :] = torch.maximum(full_sem[CLASS_LANE_GENERAL, y0:, :], crop_sem[CLASS_LANE_GENERAL])

    # Compress to uint8 probabilities for the 11 lane/guard classes + max prob of all other classes
    c_total = full_sem.shape[0]
    other_mask = torch.ones(c_total, dtype=torch.bool, device=full_sem.device)
    for cid in KEEP_IDS:
        other_mask[cid] = False
    other_max = full_sem[other_mask].max(dim=0, keepdim=True).values
    kept = full_sem[KEEP_IDS]
    packed = torch.cat([kept, other_max], dim=0).clamp(0.0, 1.0).mul(255.0).round().to(torch.uint8).cpu().numpy()
    return packed  # [len(KEEP_IDS)+1, H, W] uint8 (~6.2 MB/fr)


def cache_model_compact(model_dir: Path, blind_rows: list[dict], neg_rows: list[dict], label: str):
    """Run one model sequentially (orig + hflip), storing only ~530 MB total RAM (safe in WSL2!)."""
    det = MapillaryLaneDetector(model_dir=model_dir, multiscale=True, road_top_frac=0.36)
    id2label = det.model.config.id2label
    assert id2label[CLASS_LANE_GENERAL] == 'Lane Marking - General', id2label[CLASS_LANE_GENERAL]
    t0 = time.perf_counter()
    blind_orig, blind_hflip_avg = {}, {}
    for r in blind_rows:
        fid, img = r['frame'], r['image']
        o = infer_compact_sem(det, img)
        flipped = np.ascontiguousarray(img[:, ::-1, :])
        f = infer_compact_sem(det, flipped)[:, :, ::-1].copy()
        blind_orig[fid] = o
        blind_hflip_avg[fid] = ((o.astype(np.uint16) + f.astype(np.uint16)) // 2).astype(np.uint8)
    ms_per_fr = (time.perf_counter() - t0) * 1000.0 / (2 * len(blind_rows))
    print(f'[{label}] cached 22 blind (orig + hflip avg), avg {ms_per_fr:.1f} ms/pass', flush=True)

    neg_orig, neg_hflip_avg = {}, {}
    for r in neg_rows:
        fid, img = r['frame'], r['image']
        o = infer_compact_sem(det, img)
        flipped = np.ascontiguousarray(img[:, ::-1, :])
        f = infer_compact_sem(det, flipped)[:, :, ::-1].copy()
        neg_orig[fid] = o
        neg_hflip_avg[fid] = ((o.astype(np.uint16) + f.astype(np.uint16)) // 2).astype(np.uint8)
    print(f'[{label}] cached {len(neg_rows)} curb-neg frames', flush=True)

    del det
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    return blind_orig, blind_hflip_avg, neg_orig, neg_hflip_avg, ms_per_fr


def unpack_and_decode(packed: np.ndarray, img: np.ndarray, mode: str) -> list:
    lp = packed[LANE_IDX].astype(np.float32) / 255.0
    local_argmax = packed.argmax(axis=0)
    mask = local_argmax == LANE_IDX
    # Map compact indices back to original Mapillary Vistas class IDs (other -> 0)
    lut = np.array(KEEP_IDS + [0], dtype=np.int32)
    am = lut[local_argmax]
    if mode == 'v3_semantic':
        return decode_lane_segments(
            mask, lp, am, img,
            semantic_guard=True, max_side_edge_thr=0.15, min_mean_prob=0.65,
        )
    elif mode == 'v4_trim_c8_g16':
        return decode_lane_segments(
            mask, lp, am, img,
            semantic_guard=True, max_side_edge_thr=0.15, min_mean_prob=0.65,
            paint_trim_contrast=8.0, paint_trim_max_gap=16,
        )
    elif mode == 'v4_splitonly_c8_g16':
        segs = decode_lane_segments(
            mask, lp, am, img,
            semantic_guard=True, max_side_edge_thr=0.15, min_mean_prob=0.65,
        )
        lightness = cv2.cvtColor(img, cv2.COLOR_BGR2HLS)[:, :, 1].astype(np.float32)
        out = []
        for pts in segs:
            frags = supported_fragments({'points': pts}, lightness, 8, 16)
            if len(frags) >= 2:
                out.extend([f['points'] for f in frags])
            else:
                out.append(pts)
        return out
    raise ValueError(mode)


def avg_u8(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    return ((a.astype(np.uint16) + b.astype(np.uint16)) // 2).astype(np.uint8)


def draw_lines(img: np.ndarray, lines: list, color: tuple[int, int, int], title: str) -> np.ndarray:
    canvas = img.copy()
    for pts in lines:
        arr = np.rint(np.asarray(pts, dtype=np.float64)).astype(np.int32)
        if len(arr) >= 2:
            cv2.polylines(canvas, [arr], False, color, 2, cv2.LINE_AA)
    cv2.putText(canvas, f'{title} ({len(lines)})', (10, 26), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 0, 0), 4, cv2.LINE_AA)
    cv2.putText(canvas, f'{title} ({len(lines)})', (10, 26), cv2.FONT_HERSHEY_SIMPLEX, 0.7, color, 2, cv2.LINE_AA)
    return canvas


def main():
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
    blind_rows = [r for _, rows in sets for r in rows]
    _, neg_rows = load_blind_set(
        'lane_kitti_curb_negatives_train',
        ROOT / 'data/processed/lane_kitti_curb_negatives_train/manifest.json',
        ROOT / 'data/processed/lane_kitti_curb_negatives_train/annotations.json',
        KITTI_IMG,
    )
    codex_ann = json.loads((ROOT / 'outputs/road_training/lane_independent_kitti/annotations_codex.json').read_text(encoding='utf-8'))['frames']
    codex_refs = {
        fid: rasterize([ln['points'] if isinstance(ln, dict) else ln for ln in entry.get('lines', []) if (ln.get('points') if isinstance(ln, dict) else ln)])
        for fid, entry in codex_ann.items()
    }

    s_bo, s_bh, s_no, s_nh, s_ms = cache_model_compact(SEM_DIR, blind_rows, neg_rows, 'semantic')
    p_bo, p_bh, p_no, p_nh, p_ms = cache_model_compact(PAN_DIR, blind_rows, neg_rows, 'panoptic')

    ensembles = {
        'sem_ms': (s_bo, s_no),
        'sem_ms+hflip': (s_bh, s_nh),
        'pan_ms': (p_bo, p_no),
        'pan_ms+hflip': (p_bh, p_nh),
        'sem+pan': ({k: avg_u8(s_bo[k], p_bo[k]) for k in s_bo}, {k: avg_u8(s_no[k], p_no[k]) for k in s_no}),
        'sem+pan+hflip': ({k: avg_u8(s_bh[k], p_bh[k]) for k in s_bh}, {k: avg_u8(s_nh[k], p_nh[k]) for k in s_nh}),
    }

    results = {'semantic_ms_per_pass': round(s_ms, 1), 'panoptic_ms_per_pass': round(p_ms, 1), 'variants': {}}
    best_key, best_tag = (-1.0, -1.0, 0), None
    for ename, (bmap, nmap) in ensembles.items():
        for mode in ('v3_semantic', 'v4_trim_c8_g16', 'v4_splitonly_c8_g16'):
            tag = f'{ename}|{mode}'
            agg = Counter()
            codex_tot = Counter()
            for sname, rows in sets:
                for r in rows:
                    segs = unpack_and_decode(bmap[r['frame']], r['image'], mode)
                    agg.update(counts(rasterize(segs), r['ref']))
                    if sname == 'lane_independent_kitti_audit_v2' and r['frame'] in codex_refs:
                        codex_tot.update(counts(rasterize(segs), codex_refs[r['frame']]))
            neg_fp = sum(len(unpack_and_decode(nmap[r['frame']], r['image'], mode)) for r in neg_rows)
            am, cm = metrics(agg), metrics(codex_tot)
            results['variants'][tag] = {'AGG_22FR': am, 'ind12_codex': cm, 'curb21_FP': neg_fp}
            print(
                f"[{tag:35s}] AGG_22FR F1={am['f1']:.4f} (P={am['precision']:.4f} R={am['recall']:.4f} TP={am['tp']} FP={am['fp']} FN={am['fn']}) "
                f"| codex={cm['f1']:.4f} | curb21={neg_fp}",
                flush=True,
            )
            key = (am['f1'], cm['f1'], -neg_fp)
            if key > best_key:
                best_key = key
                best_tag = tag

    results['best_variant'] = best_tag
    out_json = OUT_DIR / 'ensemble_v5_eval.json'
    out_json.write_text(json.dumps(results, indent=2) + '\n', encoding='utf-8')
    print(f'BEST V5: {best_tag} (AGG={best_key[0]:.4f}, codex={best_key[1]:.4f}, curb21={-best_key[2]}) -> {out_json}', flush=True)

    best_e, best_m = best_tag.split('|')
    best_bmap = ensembles[best_e][0]
    vis_rows = []
    for r in blind_rows:
        if not r['gt']:
            continue
        s1 = unpack_and_decode(s_bo[r['frame']], r['image'], 'v4_trim_c8_g16')
        s2 = unpack_and_decode(best_bmap[r['frame']], r['image'], best_m)
        vis_rows.append(np.hstack([
            draw_lines(r['image'], r['gt'], (255, 0, 255), f"{r['frame']} GT"),
            draw_lines(r['image'], s1, (80, 225, 245), 'sem_ms v4'),
            draw_lines(r['image'], s2, (0, 255, 0), best_e),
        ]))
    vis_path = OUT_DIR / 'visual_compare_v5.jpg'
    cv2.imwrite(str(vis_path), np.vstack(vis_rows), [int(cv2.IMWRITE_JPEG_QUALITY), 85])
    print('Saved visual comparison:', vis_path, flush=True)


if __name__ == '__main__':
    main()
