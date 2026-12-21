#!/usr/bin/env python3
"""Stage 6: Bypass Mask2Former's silent 384x384 squash with native-aspect high-res inference."""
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
        if img.shape[1] != SIZE[0] or img.shape[0] != SIZE[1]:
            img = cv2.resize(img, SIZE, interpolation=cv2.INTER_AREA)
        gt = [
            ln['points'] if isinstance(ln, dict) else ln
            for ln in af[fid].get('lines', [])
            if (ln.get('points') if isinstance(ln, dict) else ln)
        ]
        rows.append({'frame': fid, 'image': img, 'gt': gt, 'ref': rasterize(gt)})
    return name, rows


def infer_compact_at_size(
    det: MapillaryLaneDetector,
    bgr_img: np.ndarray,
    hw: tuple[int, int],
    multiscale: bool = False,
    road_top_frac: float = 0.36,
) -> np.ndarray:
    """Run Mask2Former explicitly at (height, width) bypassing preprocessor 384x384 squash."""
    h_in, w_in = hw

    def _single(crop_bgr: np.ndarray) -> torch.Tensor:
        rgb = cv2.cvtColor(crop_bgr, cv2.COLOR_BGR2RGB)
        ch, cw = crop_bgr.shape[:2]
        inputs = det.processor(images=rgb, size={'height': h_in, 'width': w_in}, return_tensors='pt')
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
    if multiscale:
        h = bgr_img.shape[0]
        y0 = int(round(h * road_top_frac))
        crop_sem = _single(bgr_img[y0:, :, :])
        full_sem[:, y0:, :] = 0.5 * (full_sem[:, y0:, :] + crop_sem)
        full_sem[CLASS_LANE_GENERAL, y0:, :] = torch.maximum(
            full_sem[CLASS_LANE_GENERAL, y0:, :], crop_sem[CLASS_LANE_GENERAL]
        )

    c_total = full_sem.shape[0]
    other_mask = torch.ones(c_total, dtype=torch.bool, device=full_sem.device)
    for cid in KEEP_IDS:
        other_mask[cid] = False
    other_max = full_sem[other_mask].max(dim=0, keepdim=True).values
    packed = torch.cat([full_sem[KEEP_IDS], other_max], dim=0).clamp(0.0, 1.0).mul(255.0).round().to(torch.uint8).cpu().numpy()
    return packed


def decode_packed(packed: np.ndarray, img: np.ndarray, trim: bool) -> list:
    lp = packed[LANE_IDX].astype(np.float32) / 255.0
    local_am = packed.argmax(axis=0)
    mask = local_am == LANE_IDX
    am = LUT[local_am]
    return decode_lane_segments(
        mask, lp, am, img,
        semantic_guard=True, max_side_edge_thr=0.15, min_mean_prob=0.65,
        paint_trim_contrast=8.0 if trim else 0.0, paint_trim_max_gap=16,
    )


def eval_cache(sets, neg_rows, codex_refs, cache_b, cache_n, trim: bool):
    agg = Counter()
    codex_tot = Counter()
    for sname, rows in sets:
        for r in rows:
            segs = decode_packed(cache_b[r['frame']], r['image'], trim=trim)
            agg.update(counts(rasterize(segs), r['ref']))
            if sname == 'lane_independent_kitti_audit_v2' and r['frame'] in codex_refs:
                codex_tot.update(counts(rasterize(segs), codex_refs[r['frame']]))
    neg_fp = sum(len(decode_packed(cache_n[r['frame']], r['image'], trim=trim)) for r in neg_rows)
    return metrics(agg), metrics(codex_tot), neg_fp


def run_setting(model_dir: Path, blind_rows, neg_rows, hw, multiscale: bool, tag: str):
    det = MapillaryLaneDetector(model_dir=model_dir, multiscale=False)
    torch.cuda.reset_peak_memory_stats()
    try:
        t0 = time.perf_counter()
        cb = {r['frame']: infer_compact_at_size(det, r['image'], hw, multiscale=multiscale) for r in blind_rows}
        ms = (time.perf_counter() - t0) * 1000.0 / len(blind_rows)
        peak_mb = torch.cuda.max_memory_allocated() / 1e6
        cn = {r['frame']: infer_compact_at_size(det, r['image'], hw, multiscale=multiscale) for r in neg_rows}
    except RuntimeError as exc:
        print(f'[{tag}] SKIPPED (OOM / RuntimeError): {exc}', flush=True)
        del det
        gc.collect()
        torch.cuda.empty_cache()
        return None
    del det
    gc.collect()
    torch.cuda.empty_cache()
    return cb, cn, ms, peak_mb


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
    OUT_DIR.mkdir(parents=True, exist_ok=True)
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

    settings = [
        ('384x384_ms', (384, 384), True),
        ('544x960_full', (544, 960), False),
        ('544x960_ms', (544, 960), True),
        ('640x1152_full', (640, 1152), False),
        ('640x1152_ms', (640, 1152), True),
        ('736x1280_full', (736, 1280), False),
    ]

    report = {'settings': {}}
    best_key, best_tag, best_cache = (-1.0, -1.0, 0), None, None
    for sname, hw, ms_flag in settings:
        res_s = run_setting(SEM_DIR, blind_rows, neg_rows, hw, ms_flag, f'sem_{sname}')
        if res_s is None:
            continue
        s_cb, s_cn, s_ms, s_vram = res_s
        res_p = run_setting(PAN_DIR, blind_rows, neg_rows, hw, ms_flag, f'pan_{sname}')
        if res_p is None:
            continue
        p_cb, p_cn, p_ms, p_vram = res_p

        e_cb = {k: ((s_cb[k].astype(np.uint16) + p_cb[k].astype(np.uint16)) // 2).astype(np.uint8) for k in s_cb}
        e_cn = {k: ((s_cn[k].astype(np.uint16) + p_cn[k].astype(np.uint16)) // 2).astype(np.uint8) for k in s_cn}

        entry = {
            'hw': list(hw),
            'multiscale': ms_flag,
            'sem_ms': round(s_ms, 1),
            'pan_ms': round(p_ms, 1),
            'peak_vram_mb': round(max(s_vram, p_vram), 1),
            'variants': {},
        }
        print(f'\n=== {sname} (sem={s_ms:.0f}ms, pan={p_ms:.0f}ms, vram={max(s_vram, p_vram):.0f}MB) ===', flush=True)
        for mlabel, cb, cn in [('sem', s_cb, s_cn), ('pan', p_cb, p_cn), ('sem+pan', e_cb, e_cn)]:
            for trim_flag, tsuf in [(False, 'v3'), (True, 'v4_trim')]:
                am, cm, nfp = eval_cache(sets, neg_rows, codex_refs, cb, cn, trim_flag)
                tag = f'{sname}|{mlabel}|{tsuf}'
                entry['variants'][f'{mlabel}|{tsuf}'] = {'AGG_22FR': am, 'ind12_codex': cm, 'curb21_FP': nfp}
                print(
                    f"  [{tag:30s}] AGG={am['f1']:.4f} (P={am['precision']:.3f} R={am['recall']:.3f} TP={am['tp']} FP={am['fp']} FN={am['fn']}) "
                    f"| codex={cm['f1']:.4f} | curb21={nfp}",
                    flush=True,
                )
                key = (am['f1'], cm['f1'], -nfp)
                if key > best_key:
                    best_key = key
                    best_tag = tag
                    best_cache = (cb, trim_flag)
        report['settings'][sname] = entry

    report['best_tag'] = best_tag
    out_json = OUT_DIR / 'highres_v6_eval.json'
    out_json.write_text(json.dumps(report, indent=2) + '\n', encoding='utf-8')
    print(f'\nBEST V6: {best_tag} (AGG={best_key[0]:.4f}, codex={best_key[1]:.4f}, curb21={-best_key[2]}) -> {out_json}', flush=True)

    # Save visual comparison for positive frames
    if best_cache is not None:
        cb, tf = best_cache
        vis_rows = []
        for r in blind_rows:
            if not r['gt']:
                continue
            segs = decode_packed(cb[r['frame']], r['image'], trim=tf)
            vis_rows.append(np.hstack([
                draw_lines(r['image'], r['gt'], (255, 0, 255), f"{r['frame']} GT"),
                draw_lines(r['image'], segs, (0, 255, 0), best_tag),
            ]))
        vis_p = OUT_DIR / 'visual_compare_v6_highres.jpg'
        cv2.imwrite(str(vis_p), np.vstack(vis_rows), [int(cv2.IMWRITE_JPEG_QUALITY), 86])
        print('Saved visual:', vis_p, flush=True)


if __name__ == '__main__':
    main()
