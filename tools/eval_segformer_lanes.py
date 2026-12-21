#!/usr/bin/env python3
"""Evaluate SegFormer-B2 (512x960) standalone and fused with Mask2Former Sem+Pan."""
from __future__ import annotations

import argparse
from collections import Counter, defaultdict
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
from src.models.lane_segformer import SegFormerLaneDetector

SIZE = (960, 540)
KITTI_IMG = ROOT / 'data/processed/kitti_format/training/image_2'
CULANE_DIR = Path('/mnt/c/Users/27676/AI/datasets/culane_night_hard_160')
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


def read_culane_lines_scaled(path: Path, orig_w: int, orig_h: int) -> list[list[list[float]]]:
    if not path.is_file():
        return []
    sx, sy = SIZE[0] / float(orig_w), SIZE[1] / float(orig_h)
    lines = []
    for row in path.read_text(encoding='utf-8', errors='ignore').splitlines():
        vals = [float(v) for v in row.strip().split()]
        if len(vals) >= 4 and len(vals) % 2 == 0:
            pts = [
                [min(max(vals[i] * sx, 0.0), SIZE[0] - 1.0), min(max(vals[i + 1] * sy, 0.0), SIZE[1] - 1.0)]
                for i in range(0, len(vals), 2)
            ]
            if len(pts) >= 2:
                lines.append(pts)
    return lines


def load_culane_pack(data_dir: Path) -> list[dict]:
    manifest = json.loads((data_dir / 'manifest.json').read_text(encoding='utf-8'))
    rows = []
    for entry in manifest['frames']:
        img_orig = cv2.imread(str(data_dir / entry['image']))
        if img_orig is None:
            raise FileNotFoundError(data_dir / entry['image'])
        oh, ow = img_orig.shape[:2]
        img = cv2.resize(img_orig, SIZE, interpolation=cv2.INTER_AREA)
        gt = read_culane_lines_scaled(data_dir / entry['label'], ow, oh)
        rows.append({'frame': entry['frame'], 'split': entry['split'], 'image': img, 'gt': gt, 'ref': rasterize(gt)})
    return rows


def infer_compact_sem(det: MapillaryLaneDetector, bgr_img: np.ndarray) -> np.ndarray:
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
    y0 = int(round(bgr_img.shape[0] * det.road_top_frac))
    crop_sem = _single(bgr_img[y0:, :, :])
    full_sem[:, y0:, :] = 0.5 * (full_sem[:, y0:, :] + crop_sem)
    full_sem[CLASS_LANE_GENERAL, y0:, :] = torch.maximum(full_sem[CLASS_LANE_GENERAL, y0:, :], crop_sem[CLASS_LANE_GENERAL])

    other_mask = torch.ones(full_sem.shape[0], dtype=torch.bool, device=full_sem.device)
    for cid in KEEP_IDS:
        other_mask[cid] = False
    other_max = full_sem[other_mask].max(dim=0, keepdim=True).values
    packed = torch.cat([full_sem[KEEP_IDS], other_max], dim=0).clamp(0.0, 1.0).mul(255.0).round().to(torch.uint8).cpu().numpy()
    return packed


def avg_u8(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    return ((a.astype(np.uint16) + b.astype(np.uint16)) // 2).astype(np.uint8)


def cache_m2f_sem_pan(blind_rows: list[dict], neg_rows: list[dict]) -> tuple[dict, dict, float]:
    sem_det = MapillaryLaneDetector(model_dir=SEM_DIR, multiscale=True, road_top_frac=0.36)
    t0 = time.perf_counter()
    b_cache = {r['frame']: infer_compact_sem(sem_det, r['image']) for r in blind_rows}
    ms = (time.perf_counter() - t0) * 1000.0 / max(1, len(blind_rows))
    n_cache = {r['frame']: infer_compact_sem(sem_det, r['image']) for r in neg_rows}
    del sem_det
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()

    pan_det = MapillaryLaneDetector(model_dir=PAN_DIR, multiscale=True, road_top_frac=0.36)
    t1 = time.perf_counter()
    for r in blind_rows:
        fid = r['frame']
        b_cache[fid] = avg_u8(b_cache[fid], infer_compact_sem(pan_det, r['image']))
    ms += (time.perf_counter() - t1) * 1000.0 / max(1, len(blind_rows))
    for r in neg_rows:
        fid = r['frame']
        n_cache[fid] = avg_u8(n_cache[fid], infer_compact_sem(pan_det, r['image']))
    del pan_det
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    print(f'[m2f sem+pan] cached 22 blind + {len(neg_rows)} neg ({ms:.1f} ms/fr combined)', flush=True)
    return b_cache, n_cache, ms


def draw_lines(img: np.ndarray, lines: list, color: tuple[int, int, int], title: str) -> np.ndarray:
    canvas = img.copy()
    for pts in lines:
        arr = np.rint(np.asarray(pts, dtype=np.float64)).astype(np.int32)
        if len(arr) >= 2:
            cv2.polylines(canvas, [arr], False, color, 2, cv2.LINE_AA)
    cv2.putText(canvas, f'{title} ({len(lines)})', (10, 26), cv2.FONT_HERSHEY_SIMPLEX, 0.65, (0, 0, 0), 4, cv2.LINE_AA)
    cv2.putText(canvas, f'{title} ({len(lines)})', (10, 26), cv2.FONT_HERSHEY_SIMPLEX, 0.65, color, 2, cv2.LINE_AA)
    return canvas


def eval_kitti(sets, neg_rows, codex_refs, decode_fn):
    agg = Counter()
    codex_tot = Counter()
    for sname, rows in sets:
        for r in rows:
            segs = decode_fn(r['frame'], r['image'], False)
            agg.update(counts(rasterize(segs), r['ref']))
            if sname == 'lane_independent_kitti_audit_v2' and r['frame'] in codex_refs:
                codex_tot.update(counts(rasterize(segs), codex_refs[r['frame']]))
    neg_fp = sum(len(decode_fn(r['frame'], r['image'], True)) for r in neg_rows)
    return {'AGG_22FR': metrics(agg), 'ind12_codex': metrics(codex_tot), 'curb21_FP': neg_fp}


def unpack_m2f(packed: np.ndarray):
    lp = packed[LANE_IDX].astype(np.float32) / 255.0
    local_am = packed.argmax(axis=0)
    am = LUT[local_am]
    return lp, am


def print_kitti_row(tag: str, res: dict):
    am, cm = res['AGG_22FR'], res['ind12_codex']
    print(
        f"[{tag:38s}] AGG={am['f1']:.4f} (P={am['precision']:.4f} R={am['recall']:.4f} TP={am['tp']} FP={am['fp']} FN={am['fn']}) "
        f"| codex={cm['f1']:.4f} | curb21={res['curb21_FP']}",
        flush=True,
    )


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--weights', type=Path, default=ROOT / 'outputs/road_training/segformer_b2_lanes_v1/segformer_b2_lanes_best.pth')
    ap.add_argument('--config-dir', type=Path, default=None)
    ap.add_argument('--out-dir', type=Path, default=ROOT / 'outputs/road_training/segformer_b2_lanes_v1')
    ap.add_argument('--skip-culane', action='store_true')
    ap.add_argument('--skip-fusion', action='store_true')
    args = ap.parse_args()

    args.out_dir.mkdir(parents=True, exist_ok=True)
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

    seg_det = SegFormerLaneDetector(weights_path=args.weights, config_dir=args.config_dir)
    t0 = time.perf_counter()
    seg_blind = {r['frame']: seg_det.infer_prob(r['image'], out_size=SIZE) for r in blind_rows}
    seg_ms = (time.perf_counter() - t0) * 1000.0 / max(1, len(blind_rows))
    seg_neg = {r['frame']: seg_det.infer_prob(r['image'], out_size=SIZE) for r in neg_rows}
    print(f'[segformer] cached 22 blind + {len(neg_rows)} neg ({seg_ms:.1f} ms/fr)', flush=True)

    report = {
        'schema': 'song_segformer_b2_eval_v1',
        'weights': str(args.weights),
        'segformer_ms_per_fr': round(seg_ms, 1),
        'kitti_standalone': {},
        'culane_160fr': {},
        'kitti_fusion': {},
    }

    best_seg_key, best_seg_tag, best_seg_fn = (-1.0, -1.0, 0), None, None
    for thr in (0.35, 0.45, 0.50, 0.60, 0.70):
        for trim_name, trim_kw in (('raw', {}), ('trim_c8_g16', {'paint_trim_contrast': 8.0, 'paint_trim_max_gap': 16})):
            tag = f'seg_t{thr:.2f}|{trim_name}'

            def _fn(fid, img, is_neg, _thr=thr, _kw=trim_kw):
                p = seg_neg[fid] if is_neg else seg_blind[fid]
                return decode_lane_segments(p >= _thr, lane_prob=p, image_bgr=img, **_kw)

            res = eval_kitti(sets, neg_rows, codex_refs, _fn)
            report['kitti_standalone'][tag] = res
            print_kitti_row(tag, res)
            key = (res['AGG_22FR']['f1'], res['ind12_codex']['f1'], -res['curb21_FP'])
            if key > best_seg_key:
                best_seg_key, best_seg_tag, best_seg_fn = key, tag, _fn
    report['best_kitti_standalone'] = best_seg_tag

    if not args.skip_culane and CULANE_DIR.is_dir():
        c_rows = load_culane_pack(CULANE_DIR)
        t_c = time.perf_counter()
        c_probs = {r['frame']: seg_det.infer_prob(r['image'], out_size=SIZE) for r in c_rows}
        c_ms = (time.perf_counter() - t_c) * 1000.0 / max(1, len(c_rows))
        report['culane_ms_per_fr'] = round(c_ms, 1)
        print(f'[segformer culane] cached {len(c_rows)} frames ({c_ms:.1f} ms/fr)', flush=True)
        for thr in (0.35, 0.45, 0.50, 0.60):
            by_split = defaultdict(Counter)
            tot = Counter()
            noline_fp = 0
            for r in c_rows:
                p = c_probs[r['frame']]
                segs = decode_lane_segments(p >= thr, lane_prob=p, image_bgr=r['image'])
                if r['split'] == 'noline':
                    noline_fp += len(segs)
                c = counts(rasterize(segs), r['ref'])
                by_split[r['split']].update(c)
                tot.update(c)
            om = metrics(tot)
            sm = {k: metrics(v) for k, v in sorted(by_split.items())}
            tag = f'seg_t{thr:.2f}'
            report['culane_160fr'][tag] = {'overall': om, 'by_split': sm, 'noline_FP': noline_fp}
            print(
                f"[culane {tag:10s}] ALL={om['f1']:.4f} | night={sm['night']['f1']:.4f} "
                f"| hlight={sm['hlight']['f1']:.4f} | shadow={sm['shadow']['f1']:.4f} "
                f"| normal={sm['normal']['f1']:.4f} | noline_FP={noline_fp}",
                flush=True,
            )

    del seg_det
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()

    best_fus_tag, best_fus_fn, m2f_base_fn = None, None, None
    if not args.skip_fusion:
        m2f_b, m2f_n, m2f_ms = cache_m2f_sem_pan(blind_rows, neg_rows)
        report['m2f_ms_per_fr'] = round(m2f_ms, 1)

        def _make_m2f_fn(mode_kw: dict):
            def _fn(fid, img, is_neg):
                lp, am = unpack_m2f(m2f_n[fid] if is_neg else m2f_b[fid])
                return decode_lane_segments(am == CLASS_LANE_GENERAL, lp, am, img, **mode_kw)
            return _fn

        m2f_base_fn = _make_m2f_fn({'semantic_guard': True, 'max_side_edge_thr': 0.15, 'min_mean_prob': 0.65})
        res_base = eval_kitti(sets, neg_rows, codex_refs, m2f_base_fn)
        report['kitti_fusion']['m2f_baseline|v3_semantic'] = res_base
        print_kitti_row('m2f_baseline|v3_semantic', res_base)

        best_fus_key = (-1.0, -1.0, 0)

        def _register_fusion(tag: str, fn):
            nonlocal best_fus_key, best_fus_tag, best_fus_fn
            res = eval_kitti(sets, neg_rows, codex_refs, fn)
            report['kitti_fusion'][tag] = res
            print_kitti_row(tag, res)
            key = (res['AGG_22FR']['f1'], res['ind12_codex']['f1'], -res['curb21_FP'])
            if key > best_fus_key:
                best_fus_key, best_fus_tag, best_fus_fn = key, tag, fn

        # Fusion A: SegFormer mask guarded by Mask2Former semantic classes
        for thr in (0.45, 0.55, 0.65):
            def _fa(fid, img, is_neg, _thr=thr):
                _, am = unpack_m2f(m2f_n[fid] if is_neg else m2f_b[fid])
                sp = seg_neg[fid] if is_neg else seg_blind[fid]
                return decode_lane_segments(sp >= _thr, sp, am, img, semantic_guard=True, max_side_edge_thr=0.15)
            _register_fusion(f'fusionA_seg_guard|t{thr:.2f}', _fa)

        # Fusion B: Weighted probability blend w * M2F + (1 - w) * SegFormer on road context
        for w in (0.3, 0.5, 0.7):
            for thr in (0.50, 0.60):
                def _fb(fid, img, is_neg, _w=w, _thr=thr):
                    lp, am = unpack_m2f(m2f_n[fid] if is_neg else m2f_b[fid])
                    sp = seg_neg[fid] if is_neg else seg_blind[fid]
                    fused = _w * lp + (1.0 - _w) * sp
                    road_ctx = np.isin(am, ROAD_CONTEXT_IDS)
                    mask = (am == CLASS_LANE_GENERAL) | ((fused >= _thr) & road_ctx)
                    return decode_lane_segments(mask, fused, am, img, semantic_guard=True, max_side_edge_thr=0.15, min_mean_prob=0.55)
                _register_fusion(f'fusionB_blend|w{w:.1f}_t{thr:.2f}', _fb)

        # Fusion C: M2F lane mask boosted by high-confidence SegFormer on road context
        for sthr in (0.65, 0.75, 0.85):
            for trim_name, trim_kw in (('v3_semantic', {}), ('v4_trim_c8_g16', {'paint_trim_contrast': 8.0, 'paint_trim_max_gap': 16})):
                def _fc(fid, img, is_neg, _st=sthr, _kw=trim_kw):
                    lp, am = unpack_m2f(m2f_n[fid] if is_neg else m2f_b[fid])
                    sp = seg_neg[fid] if is_neg else seg_blind[fid]
                    road_ctx = np.isin(am, ROAD_CONTEXT_IDS)
                    mask = (am == CLASS_LANE_GENERAL) | ((sp >= _st) & road_ctx)
                    return decode_lane_segments(mask, np.maximum(lp, sp), am, img, semantic_guard=True, max_side_edge_thr=0.15, min_mean_prob=0.65, **_kw)
                _register_fusion(f'fusionC_boost|st{sthr:.2f}_{trim_name}', _fc)

        report['best_kitti_fusion'] = best_fus_tag

    out_json = args.out_dir / 'eval_report.json'
    out_json.write_text(json.dumps(report, indent=2) + '\n', encoding='utf-8')
    print(f'Saved report: {out_json}', flush=True)

    # Save 4-panel visual comparison on positive blind frames
    vis_rows = []
    for r in blind_rows:
        if not r['gt']:
            continue
        panels = [draw_lines(r['image'], r['gt'], (255, 0, 255), f"{r['frame']} GT")]
        m2f_lines = m2f_base_fn(r['frame'], r['image'], False) if m2f_base_fn else []
        panels.append(draw_lines(r['image'], m2f_lines, (80, 225, 245), 'M2F Sem+Pan'))
        seg_lines = best_seg_fn(r['frame'], r['image'], False) if best_seg_fn else []
        panels.append(draw_lines(r['image'], seg_lines, (255, 200, 0), best_seg_tag or 'SegFormer'))
        fus_lines = best_fus_fn(r['frame'], r['image'], False) if best_fus_fn else seg_lines
        panels.append(draw_lines(r['image'], fus_lines, (0, 255, 0), best_fus_tag or 'NoFusion'))
        vis_rows.append(np.hstack(panels))
    if vis_rows:
        vis_p = args.out_dir / 'visual_compare_segformer.jpg'
        cv2.imwrite(str(vis_p), np.vstack(vis_rows), [int(cv2.IMWRITE_JPEG_QUALITY), 85])
        print(f'Saved visual comparison: {vis_p}', flush=True)


if __name__ == '__main__':
    main()
