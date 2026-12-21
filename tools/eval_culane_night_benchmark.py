#!/usr/bin/env python3
"""Head-to-head benchmark on CULane Night & Hard-Scenario pack (960x540 Song metric)."""
from __future__ import annotations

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

from evaluate_clrernet_paint_trim import supported_fragments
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
from src.models.lane_yolopv2 import Yolopv2LaneDetector

SIZE = (960, 540)
DATA_DIR = Path('/mnt/c/Users/27676/AI/datasets/culane_night_hard_160')
OUT_DIR = ROOT / 'outputs/road_training/lane_culane_night_benchmark'
SEM_DIR = Path('/mnt/c/Users/27676/AI/hf_cache/mask2former-swin-large-mapillary-vistas-semantic')
PAN_DIR = Path('/mnt/c/Users/27676/AI/hf_cache/mask2former-swin-large-mapillary-vistas-panoptic')

KEEP_IDS = sorted(set(ROAD_CONTEXT_IDS) | set(NON_ROAD_EDGE_IDS) | set(CROSSWALK_IDS) | {CLASS_RAIL_TRACK, CLASS_LANE_GENERAL})
KEEP_ID_MAP = {cid: idx for idx, cid in enumerate(KEEP_IDS)}
LANE_IDX = KEEP_ID_MAP[CLASS_LANE_GENERAL]
LUT = np.array(KEEP_IDS + [0], dtype=np.int32)


def read_culane_lines_scaled(path: Path, orig_w: int, orig_h: int) -> list[list[list[float]]]:
    if not path.is_file():
        return []
    sx = SIZE[0] / float(orig_w)
    sy = SIZE[1] / float(orig_h)
    lines = []
    for row in path.read_text(encoding='utf-8', errors='ignore').splitlines():
        vals = [float(v) for v in row.strip().split()]
        if len(vals) >= 4 and len(vals) % 2 == 0:
            pts = [[vals[i] * sx, vals[i + 1] * sy] for i in range(0, len(vals), 2)]
            # Clip strictly inside 960x540 bounds as required by rasterize()
            pts = [[min(max(x, 0.0), SIZE[0] - 1.0), min(max(y, 0.0), SIZE[1] - 1.0)] for x, y in pts]
            if len(pts) >= 2:
                lines.append(pts)
    return lines


def load_pack(data_dir: Path) -> list[dict]:
    manifest = json.loads((data_dir / 'manifest.json').read_text(encoding='utf-8'))
    rows = []
    for entry in manifest['frames']:
        img_p = data_dir / entry['image']
        lbl_p = data_dir / entry['label']
        img_orig = cv2.imread(str(img_p))
        if img_orig is None:
            raise FileNotFoundError(img_p)
        oh, ow = img_orig.shape[:2]
        img = cv2.resize(img_orig, SIZE, interpolation=cv2.INTER_AREA)
        gt = read_culane_lines_scaled(lbl_p, ow, oh)
        rows.append({
            'frame': entry['frame'],
            'split': entry['split'],
            'image': img,
            'gt': gt,
            'ref': rasterize(gt),
        })
    return rows


def score_predictions(rows: list[dict], pred_map: dict[str, list]) -> dict:
    by_split = defaultdict(Counter)
    total = Counter()
    for r in rows:
        c = counts(rasterize(pred_map[r['frame']]), r['ref'])
        by_split[r['split']].update(c)
        total.update(c)
    return {
        'overall': metrics(total),
        'by_split': {k: metrics(v) for k, v in sorted(by_split.items())},
    }


def draw_lines(img: np.ndarray, lines: list, color: tuple[int, int, int], title: str) -> np.ndarray:
    canvas = img.copy()
    for pts in lines:
        arr = np.rint(np.asarray(pts, dtype=np.float64)).astype(np.int32)
        if len(arr) >= 2:
            cv2.polylines(canvas, [arr], False, color, 2, cv2.LINE_AA)
    cv2.putText(canvas, f'{title} ({len(lines)})', (10, 26), cv2.FONT_HERSHEY_SIMPLEX, 0.65, (0, 0, 0), 4, cv2.LINE_AA)
    cv2.putText(canvas, f'{title} ({len(lines)})', (10, 26), cv2.FONT_HERSHEY_SIMPLEX, 0.65, color, 2, cv2.LINE_AA)
    return canvas


def infer_compact(det: MapillaryLaneDetector, img: np.ndarray) -> np.ndarray:
    sem = det.infer_sem_tensor(img).float()
    c_total = sem.shape[0]
    other_mask = torch.ones(c_total, dtype=torch.bool)
    for cid in KEEP_IDS:
        other_mask[cid] = False
    other_max = sem[other_mask].max(dim=0, keepdim=True).values
    packed = torch.cat([sem[KEEP_IDS], other_max], dim=0).clamp(0.0, 1.0).mul(255.0).round().to(torch.uint8).numpy()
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


def main():
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    rows = load_pack(DATA_DIR)
    split_cnt = Counter(r['split'] for r in rows)
    print(f'Loaded {len(rows)} frames: {dict(sorted(split_cnt.items()))}', flush=True)

    results = {'counts': dict(sorted(split_cnt.items())), 'models': {}}
    saved_preds = {}

    # 1. Baseline CLRerNet (DLA-34, trained on CULane — home-field reference!)
    from run_clrernet_cpu import WEIGHTS as CLR_WEIGHTS, load_model as load_clr, predict as pred_clr
    torch.set_num_threads(4)
    cv2.setNumThreads(2)
    clr_model, _ = load_clr(CLR_WEIGHTS)
    clr_model.eval()
    t0 = time.perf_counter()
    clr_raw, clr_trim = {}, {}
    for r in rows:
        pts_list = pred_clr(clr_model, r['image'])
        clr_raw[r['frame']] = pts_list
        lightness = cv2.cvtColor(r['image'], cv2.COLOR_BGR2HLS)[:, :, 1].astype(np.float32)
        trimmed = [p['points'] for pts in pts_list for p in supported_fragments({'points': pts}, lightness, 8, 14)]
        clr_trim[r['frame']] = trimmed
    dt = (time.perf_counter() - t0) * 1000.0 / len(rows)
    results['models']['clrernet_raw'] = {'ms': round(dt, 1), **score_predictions(rows, clr_raw)}
    results['models']['clrernet_trim8_14'] = {'ms': round(dt, 1), **score_predictions(rows, clr_trim)}
    saved_preds['clrernet_raw'] = clr_raw
    del clr_model
    gc.collect()
    print('Done CLRerNet', flush=True)

    # 2. YOLOPv2 (BDD100K day/night/rain)
    yp = Yolopv2LaneDetector()
    t0 = time.perf_counter()
    yp_preds = {}
    for r in rows:
        prob = yp.infer_lane_prob(r['image'])
        yp_preds[r['frame']] = decode_lane_segments(prob >= 0.50, prob, image_bgr=r['image'])
    dt = (time.perf_counter() - t0) * 1000.0 / len(rows)
    results['models']['yolopv2_th0.50'] = {'ms': round(dt, 1), **score_predictions(rows, yp_preds)}
    del yp
    gc.collect()
    torch.cuda.empty_cache()
    print('Done YOLOPv2', flush=True)

    # 3. Mask2Former-Semantic (zero-shot)
    det_s = MapillaryLaneDetector(model_dir=SEM_DIR, multiscale=True, road_top_frac=0.36)
    t0 = time.perf_counter()
    sem_cache = {r['frame']: infer_compact(det_s, r['image']) for r in rows}
    s_ms = (time.perf_counter() - t0) * 1000.0 / len(rows)
    del det_s
    gc.collect()
    torch.cuda.empty_cache()
    print(f'Done Mask2Former-Semantic ({s_ms:.1f} ms/fr)', flush=True)

    # 4. Mask2Former-Panoptic (zero-shot)
    det_p = MapillaryLaneDetector(model_dir=PAN_DIR, multiscale=True, road_top_frac=0.36)
    t0 = time.perf_counter()
    pan_cache = {r['frame']: infer_compact(det_p, r['image']) for r in rows}
    p_ms = (time.perf_counter() - t0) * 1000.0 / len(rows)
    del det_p
    gc.collect()
    torch.cuda.empty_cache()
    print(f'Done Mask2Former-Panoptic ({p_ms:.1f} ms/fr)', flush=True)

    ens_cache = {
        k: ((sem_cache[k].astype(np.uint16) + pan_cache[k].astype(np.uint16)) // 2).astype(np.uint8)
        for k in sem_cache
    }
    for name, cache, ms in [
        ('m2f_semantic', sem_cache, s_ms),
        ('m2f_panoptic', pan_cache, p_ms),
        ('m2f_sem_pan', ens_cache, s_ms + p_ms),
    ]:
        for trim_flag, suffix in [(False, 'v3_sem'), (True, 'v4_trim')]:
            preds = {r['frame']: decode_packed(cache[r['frame']], r['image'], trim=trim_flag) for r in rows}
            key = f'{name}_{suffix}'
            results['models'][key] = {'ms': round(ms, 1), **score_predictions(rows, preds)}
            if key in ('m2f_sem_pan_v3_sem', 'm2f_sem_pan_v4_trim'):
                saved_preds[key] = preds

    # Print clean summary table
    print('\n=== CULANE NIGHT & HARD BENCHMARK (960x540 Song visible-segment F1) ===')
    hdr = f"{'Model':24s} | {'ALL':7s} | {'night':7s} | {'hlight':7s} | {'shadow':7s} | {'noline_FP':9s} | {'normal':7s}"
    print(hdr)
    print('-' * len(hdr))
    for mname, mdata in results['models'].items():
        bs = mdata['by_split']
        nl_fp = bs.get('noline', {}).get('fp', 0)
        print(
            f"{mname:24s} | {mdata['overall']['f1']:.4f}  | "
            f"{bs.get('night', {}).get('f1', 0):.4f}  | "
            f"{bs.get('hlight', {}).get('f1', 0):.4f}  | "
            f"{bs.get('shadow', {}).get('f1', 0):.4f}  | "
            f"{nl_fp:9d} | "
            f"{bs.get('normal', {}).get('f1', 0):.4f}"
        )

    out_json = OUT_DIR / 'report.json'
    out_json.write_text(json.dumps(results, indent=2) + '\n', encoding='utf-8')
    print('Saved:', out_json)

    # Save visual night comparison grid (first 6 night + 2 hlight frames)
    sample_rows = [r for r in rows if r['split'] == 'night'][:6] + [r for r in rows if r['split'] == 'hlight'][:2]
    vis_rows = []
    for r in sample_rows:
        fid = r['frame']
        vis_rows.append(np.hstack([
            draw_lines(r['image'], r['gt'], (255, 0, 255), f'{fid} GT'),
            draw_lines(r['image'], saved_preds['clrernet_raw'][fid], (80, 225, 245), 'CLRerNet'),
            draw_lines(r['image'], saved_preds['m2f_sem_pan_v3_sem'][fid], (0, 255, 0), 'M2F S+P v3'),
        ]))
    vis_path = OUT_DIR / 'visual_night_compare.jpg'
    cv2.imwrite(str(vis_path), np.vstack(vis_rows), [int(cv2.IMWRITE_JPEG_QUALITY), 86])
    print('Saved visual grid:', vis_path)


if __name__ == '__main__':
    main()
