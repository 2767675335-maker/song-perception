#!/usr/bin/env python3
"""Track 1 ablation: native-384 2-tile horizontal road zoom for Mask2Former Sem+Pan."""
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
import torch.nn.functional as F

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
if str(ROOT / 'tools') not in sys.path:
    sys.path.insert(0, str(ROOT / 'tools'))

from evaluate_lane_holdout import counts, metrics, rasterize
from src.models.lane_mapillary import (
    CLASS_LANE_GENERAL,
    CLASS_RAIL_TRACK,
    CROSSWALK_IDS,
    NON_ROAD_EDGE_IDS,
    ROAD_CONTEXT_IDS,
    MapillaryLaneDetector,
    decode_lane_segments,
)

SIZE = (960, 540)
KITTI_IMG = ROOT / 'data/processed/kitti_format/training/image_2'
OUT_DIR = ROOT / 'outputs/road_training/lane_mask2former_zero_shot'
SEM_DIR = Path('/mnt/c/Users/27676/AI/hf_cache/mask2former-swin-large-mapillary-vistas-semantic')
PAN_DIR = Path('/mnt/c/Users/27676/AI/hf_cache/mask2former-swin-large-mapillary-vistas-panoptic')

KEEP_IDS = sorted(set(ROAD_CONTEXT_IDS) | set(NON_ROAD_EDGE_IDS) | set(CROSSWALK_IDS) | {CLASS_RAIL_TRACK, CLASS_LANE_GENERAL})
KEEP_ID_MAP = {cid: idx for idx, cid in enumerate(KEEP_IDS)}
LANE_IDX = KEEP_ID_MAP[CLASS_LANE_GENERAL]
LUT = np.array(KEEP_IDS + [0], dtype=np.int32)
ROAD_CTX_SET = torch.tensor(list(ROAD_CONTEXT_IDS), dtype=torch.long)

VARIANT_NAMES = (
    'base_full_crop',
    'full_tiles2',
    'full_crop_tiles2_max',
    'full_crop_tiles2_avg',
    'base_plus_tiles2_roadguard',
)


def load_blind_set(name: str, manifest_path: Path, ann_path: Path, img_dir: Path):
    m = json.loads(manifest_path.read_text(encoding='utf-8'))
    a = json.loads(ann_path.read_text(encoding='utf-8'))
    af = a.get('frames', {})
    rows = []
    for entry in m['frames']:
        fid = entry['frame']
        if fid not in af:
            continue
        fname = entry.get('source_file') or f'{fid}.png'
        img = cv2.imread(str(img_dir / fname))
        if img is None:
            raise FileNotFoundError(img_dir / fname)
        if img.shape[1] != SIZE[0] or img.shape[0] != SIZE[1]:
            img = cv2.resize(img, SIZE, interpolation=cv2.INTER_AREA)
        gt = [
            ln['points'] if isinstance(ln, dict) else ln
            for ln in af[fid].get('lines', [])
            if (ln.get('points') if isinstance(ln, dict) else ln)
        ]
        rows.append({'frame': fid, 'image': img, 'gt': gt, 'ref': rasterize(gt)})
    return name, rows


def pack_sem(sem: torch.Tensor) -> np.ndarray:
    other_mask = torch.ones(sem.shape[0], dtype=torch.bool, device=sem.device)
    for cid in KEEP_IDS:
        other_mask[cid] = False
    other_max = sem[other_mask].max(dim=0, keepdim=True).values
    return torch.cat([sem[KEEP_IDS], other_max], dim=0).clamp(0.0, 1.0).mul(255.0).round().to(torch.uint8).cpu().numpy()


def single_pass(det: MapillaryLaneDetector, crop_bgr: np.ndarray) -> torch.Tensor:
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


def infer_variants(det: MapillaryLaneDetector, img: np.ndarray) -> dict[str, np.ndarray]:
    h, w = img.shape[:2]
    y0 = int(round(h * det.road_top_frac))  # 194 for 540h
    x_l_end = 540
    x_r_start = 420
    overlap = x_l_end - x_r_start  # 120

    full = single_pass(det, img)
    crop = single_pass(det, img[y0:, :, :])
    tile_l = single_pass(det, img[y0:, 0:x_l_end, :])
    tile_r = single_pass(det, img[y0:, x_r_start:w, :])

    tiles2 = torch.zeros_like(crop)
    tiles2[:, :, 0:x_r_start] = tile_l[:, :, 0:x_r_start]
    tiles2[:, :, x_l_end:w] = tile_r[:, :, overlap:]
    w_l = torch.linspace(1.0, 0.0, overlap, device=full.device, dtype=full.dtype).view(1, 1, overlap)
    tiles2[:, :, x_r_start:x_l_end] = w_l * tile_l[:, :, x_r_start:x_l_end] + (1.0 - w_l) * tile_r[:, :, 0:overlap]

    # 1. base_full_crop (exact current MapillaryLaneDetector.infer_sem_tensor:
    #    assign avg first, then max(avg, crop) — suppresses unconfirmed full-frame FPs!)
    v_base = full.clone()
    v_base[:, y0:, :] = 0.5 * (v_base[:, y0:, :] + crop)
    v_base[CLASS_LANE_GENERAL, y0:, :] = torch.maximum(
        v_base[CLASS_LANE_GENERAL, y0:, :], crop[CLASS_LANE_GENERAL]
    )

    # 2. full_tiles2 (same formula, replacing crop with stitched 2-tile zoom)
    v_t2 = full.clone()
    v_t2[:, y0:, :] = 0.5 * (v_t2[:, y0:, :] + tiles2)
    v_t2[CLASS_LANE_GENERAL, y0:, :] = torch.maximum(
        v_t2[CLASS_LANE_GENERAL, y0:, :], tiles2[CLASS_LANE_GENERAL]
    )

    # 3. full_crop_tiles2_max (3-way avg first, then max with crop and tiles2)
    v_3max = full.clone()
    v_3max[:, y0:, :] = (v_3max[:, y0:, :] + crop + tiles2) / 3.0
    v_3max[CLASS_LANE_GENERAL, y0:, :] = torch.maximum(
        torch.maximum(v_3max[CLASS_LANE_GENERAL, y0:, :], crop[CLASS_LANE_GENERAL]),
        tiles2[CLASS_LANE_GENERAL],
    )

    # 4. full_crop_tiles2_avg (3-way avg first, then max with crop and avg(crop, tiles2))
    v_3avg = full.clone()
    v_3avg[:, y0:, :] = (v_3avg[:, y0:, :] + crop + tiles2) / 3.0
    v_3avg[CLASS_LANE_GENERAL, y0:, :] = torch.maximum(
        torch.maximum(v_3avg[CLASS_LANE_GENERAL, y0:, :], crop[CLASS_LANE_GENERAL]),
        0.5 * (crop[CLASS_LANE_GENERAL] + tiles2[CLASS_LANE_GENERAL]),
    )

    # 5. base_plus_tiles2_roadguard
    v_rg = v_base.clone()
    base_am_crop = v_base[:, y0:, :].argmax(dim=0)
    road_mask = torch.isin(base_am_crop, ROAD_CTX_SET.to(full.device))
    base_lane_crop = v_base[CLASS_LANE_GENERAL, y0:, :]
    v_rg[CLASS_LANE_GENERAL, y0:, :] = torch.where(
        road_mask,
        torch.maximum(base_lane_crop, tiles2[CLASS_LANE_GENERAL]),
        base_lane_crop,
    )

    return {
        'base_full_crop': pack_sem(v_base),
        'full_tiles2': pack_sem(v_t2),
        'full_crop_tiles2_max': pack_sem(v_3max),
        'full_crop_tiles2_avg': pack_sem(v_3avg),
        'base_plus_tiles2_roadguard': pack_sem(v_rg),
    }


def avg_u8(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    return ((a.astype(np.uint16) + b.astype(np.uint16)) // 2).astype(np.uint8)


def decode_mode(packed: np.ndarray, img: np.ndarray, mode: str) -> list:
    lp = packed[LANE_IDX].astype(np.float32) / 255.0
    local_am = packed.argmax(axis=0)
    mask = local_am == LANE_IDX
    am = LUT[local_am]
    if mode == 'v3_semantic':
        return decode_lane_segments(mask, lp, am, img, semantic_guard=True, max_side_edge_thr=0.15, min_mean_prob=0.65)
    if mode == 'v4_trim_c8_g16':
        return decode_lane_segments(
            mask, lp, am, img, semantic_guard=True, max_side_edge_thr=0.15, min_mean_prob=0.65,
            paint_trim_contrast=8.0, paint_trim_max_gap=16,
        )
    if mode == 'v3_p060':
        return decode_lane_segments(mask, lp, am, img, semantic_guard=True, max_side_edge_thr=0.15, min_mean_prob=0.60)
    if mode == 'v3_p070':
        return decode_lane_segments(mask, lp, am, img, semantic_guard=True, max_side_edge_thr=0.15, min_mean_prob=0.70)
    raise ValueError(mode)


def draw_lines(img: np.ndarray, lines: list, color: tuple[int, int, int], title: str) -> np.ndarray:
    canvas = img.copy()
    for pts in lines:
        arr = np.rint(np.asarray(pts, dtype=np.float64)).astype(np.int32)
        if len(arr) >= 2:
            cv2.polylines(canvas, [arr], False, color, 2, cv2.LINE_AA)
    cv2.putText(canvas, f'{title} ({len(lines)})', (10, 26), cv2.FONT_HERSHEY_SIMPLEX, 0.65, (0, 0, 0), 4, cv2.LINE_AA)
    cv2.putText(canvas, f'{title} ({len(lines)})', (10, 26), cv2.FONT_HERSHEY_SIMPLEX, 0.65, color, 2, cv2.LINE_AA)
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

    # Pass 1: semantic model -> store compact 12-ch uint8 cache
    blind_cache = {v: {} for v in VARIANT_NAMES}
    neg_cache = {v: {} for v in VARIANT_NAMES}
    sem_det = MapillaryLaneDetector(model_dir=SEM_DIR, multiscale=True, road_top_frac=0.36)
    t0 = time.perf_counter()
    for r in blind_rows:
        out = infer_variants(sem_det, r['image'])
        for v in VARIANT_NAMES:
            blind_cache[v][r['frame']] = out[v]
    sem_ms = (time.perf_counter() - t0) * 1000.0 / max(1, len(blind_rows))
    for r in neg_rows:
        out = infer_variants(sem_det, r['image'])
        for v in VARIANT_NAMES:
            neg_cache[v][r['frame']] = out[v]
    print(f'[semantic] cached 22 blind + {len(neg_rows)} neg (4-pass {sem_ms:.1f} ms/fr)', flush=True)
    del sem_det
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()

    # Pass 2: panoptic model -> average into blind_cache/neg_cache in-place (keeps peak RAM ~1.3 GB)
    pan_det = MapillaryLaneDetector(model_dir=PAN_DIR, multiscale=True, road_top_frac=0.36)
    t1 = time.perf_counter()
    for r in blind_rows:
        out = infer_variants(pan_det, r['image'])
        for v in VARIANT_NAMES:
            blind_cache[v][r['frame']] = avg_u8(blind_cache[v][r['frame']], out[v])
    pan_ms = (time.perf_counter() - t1) * 1000.0 / max(1, len(blind_rows))
    for r in neg_rows:
        out = infer_variants(pan_det, r['image'])
        for v in VARIANT_NAMES:
            neg_cache[v][r['frame']] = avg_u8(neg_cache[v][r['frame']], out[v])
    print(f'[panoptic] averaged 22 blind + {len(neg_rows)} neg (4-pass {pan_ms:.1f} ms/fr)', flush=True)
    del pan_det
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()

    results = {
        'schema': 'song_mapillary_tiling_v7_eval',
        'semantic_4pass_ms_per_fr': round(sem_ms, 1),
        'panoptic_4pass_ms_per_fr': round(pan_ms, 1),
        'variants': {},
    }
    best_key, best_tag = (-1.0, -1.0, 0), None
    modes = ('v3_semantic', 'v4_trim_c8_g16', 'v3_p060', 'v3_p070')
    for v in VARIANT_NAMES:
        for mode in modes:
            tag = f'{v}|{mode}'
            agg = Counter()
            codex_tot = Counter()
            for sname, rows in sets:
                for r in rows:
                    segs = decode_mode(blind_cache[v][r['frame']], r['image'], mode)
                    agg.update(counts(rasterize(segs), r['ref']))
                    if sname == 'lane_independent_kitti_audit_v2' and r['frame'] in codex_refs:
                        codex_tot.update(counts(rasterize(segs), codex_refs[r['frame']]))
            neg_fp = sum(len(decode_mode(neg_cache[v][r['frame']], r['image'], mode)) for r in neg_rows)
            am, cm = metrics(agg), metrics(codex_tot)
            results['variants'][tag] = {'AGG_22FR': am, 'ind12_codex': cm, 'curb21_FP': neg_fp}
            print(
                f"[{tag:42s}] AGG={am['f1']:.4f} (P={am['precision']:.4f} R={am['recall']:.4f} TP={am['tp']} FP={am['fp']} FN={am['fn']}) "
                f"| codex={cm['f1']:.4f} | curb21={neg_fp}",
                flush=True,
            )
            key = (am['f1'], cm['f1'], -neg_fp)
            if key > best_key:
                best_key, best_tag = key, tag

    results['best_variant'] = best_tag
    base_res = results['variants']['base_full_crop|v3_semantic']
    results['baseline_repro_ok'] = (
        abs(base_res['AGG_22FR']['f1'] - 0.6493506493506493) < 1e-4
        and abs(base_res['ind12_codex']['f1'] - 0.6666666666666666) < 1e-4
        and base_res['curb21_FP'] == 19
    )
    out_json = OUT_DIR / 'tiling_v7_eval.json'
    out_json.write_text(json.dumps(results, indent=2) + '\n', encoding='utf-8')
    print(f"BEST V7: {best_tag} (AGG={best_key[0]:.4f}, codex={best_key[1]:.4f}, curb21={-best_key[2]}) | baseline_repro_ok={results['baseline_repro_ok']} -> {out_json}", flush=True)

    best_v, best_m = best_tag.split('|')
    vis_rows = []
    for r in blind_rows:
        if not r['gt']:
            continue
        b_lines = decode_mode(blind_cache['base_full_crop'][r['frame']], r['image'], 'v3_semantic')
        t_lines = decode_mode(blind_cache[best_v][r['frame']], r['image'], best_m)
        vis_rows.append(np.hstack([
            draw_lines(r['image'], r['gt'], (255, 0, 255), f"{r['frame']} GT"),
            draw_lines(r['image'], b_lines, (80, 225, 245), 'base_full_crop v3'),
            draw_lines(r['image'], t_lines, (0, 255, 0), best_tag),
        ]))
    vis_path = OUT_DIR / 'visual_compare_v7_tiles.jpg'
    cv2.imwrite(str(vis_path), np.vstack(vis_rows), [int(cv2.IMWRITE_JPEG_QUALITY), 85])
    print('Saved visual comparison:', vis_path, flush=True)


if __name__ == '__main__':
    main()
