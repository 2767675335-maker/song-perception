#!/usr/bin/env python3
"""Evaluate Mapillary Mask2Former lane detector on company Linux blind sets (exact Song metric)."""
from __future__ import annotations

import argparse
from collections import Counter, defaultdict
import hashlib
import json
import sys
import time
from pathlib import Path

import cv2

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
if str(ROOT / 'tools') not in sys.path:
    sys.path.insert(0, str(ROOT / 'tools'))

from evaluate_lane_holdout import counts, metrics, rasterize
from src.models.lane_mapillary import CLASS_LANE_GENERAL, MapillaryLaneDetector, decode_lane_segments

SIZE = (960, 540)
DEFAULT_COMPANY_SETS = (
    'data/processed/lane_night_queue_1211',
    'data/processed/lane_crosscamera_blind_1210',
    'data/processed/lane_mcap_day_reserve_1210',
)


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open('rb') as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b''):
            h.update(chunk)
    return h.hexdigest()


def resolve_image_path(dataset_dir: Path, entry: dict, fallback_img_dir: Path | None) -> Path:
    candidates = []
    if entry.get('image'):
        p = Path(entry['image'])
        candidates.append(p if p.is_absolute() else dataset_dir / p)
    if entry.get('source_file'):
        candidates.append(dataset_dir / entry['source_file'])
        candidates.append(dataset_dir / 'images' / entry['source_file'])
        if fallback_img_dir is not None:
            candidates.append(fallback_img_dir / entry['source_file'])
    if entry.get('source_path'):
        candidates.append(Path(entry['source_path']))
    fid = entry.get('frame', '')
    for ext in ('.png', '.jpg', '.jpeg'):
        candidates.append(dataset_dir / 'images' / f'{fid}{ext}')
        if fallback_img_dir is not None:
            candidates.append(fallback_img_dir / f'{fid}{ext}')
    for c in candidates:
        if c.is_file():
            return c
    raise FileNotFoundError(f'Image not found for frame {fid} in {dataset_dir}; tried {[str(c) for c in candidates[:5]]}')


def eval_dataset(detector: MapillaryLaneDetector, dataset_dir: Path, fallback_img_dir: Path | None, skip_sha: bool = False) -> dict:
    manifest_path = dataset_dir / 'manifest.json'
    ann_path = dataset_dir / 'annotations.json'
    manifest = json.loads(manifest_path.read_text(encoding='utf-8'))
    ann = json.loads(ann_path.read_text(encoding='utf-8'))
    ann_frames = ann.get('frames', {})

    variants = {
        'm2f_v3_semantic': {**detector.DEFAULT_DECODE_KWARGS, 'paint_trim_contrast': 0.0},
        'm2f_v4_paint_trim_c8_g16': dict(detector.DEFAULT_DECODE_KWARGS),
    }
    totals = {v: Counter() for v in variants}
    by_group: dict[str, dict[str, Counter]] = {v: defaultdict(Counter) for v in variants}
    per_frame = {}
    latencies_ms = []

    for entry in manifest['frames']:
        fid = entry['frame']
        if fid not in ann_frames:
            continue
        img_path = resolve_image_path(dataset_dir, entry, fallback_img_dir)
        is_fallback = fallback_img_dir is not None and img_path.parent.resolve() == fallback_img_dir.resolve()
        expected_sha = entry.get('source_sha256') if is_fallback else (entry.get('image_sha256') or entry.get('source_sha256'))
        if expected_sha and not skip_sha:
            actual_sha = sha256_file(img_path)
            if actual_sha != expected_sha:
                raise ValueError(f'SHA-256 mismatch for {img_path}: expected {expected_sha}, got {actual_sha}')
        img = cv2.imread(str(img_path))
        if img is None:
            raise OSError(f'Failed to decode {img_path}')
        if img.shape[1] != SIZE[0] or img.shape[0] != SIZE[1]:
            img = cv2.resize(img, SIZE, interpolation=cv2.INTER_AREA)

        gt_lines = [
            ln['points'] if isinstance(ln, dict) else ln
            for ln in ann_frames[fid].get('lines', [])
            if (ln.get('points') if isinstance(ln, dict) else ln)
        ]
        ref = rasterize(gt_lines)

        t0 = time.perf_counter()
        lane_prob, argmax_map = detector.infer_maps(img)
        dt = (time.perf_counter() - t0) * 1000.0
        latencies_ms.append(dt)

        group = str(entry.get('lighting') or entry.get('group') or entry.get('category') or 'all')
        frame_res = {'group': group, 'gt': len(gt_lines), 'ms': round(dt, 1)}
        for vname, kw in variants.items():
            pred_lines = decode_lane_segments(
                argmax_map == CLASS_LANE_GENERAL, lane_prob, argmax_map, img, **kw
            )
            c = counts(rasterize(pred_lines), ref)
            totals[vname].update(c)
            by_group[vname][group].update(c)
            frame_res[vname] = {'pred': len(pred_lines), **c}
        per_frame[fid] = frame_res

    summary = {
        'dataset': str(dataset_dir),
        'frames': len(per_frame),
        'avg_ms': round(sum(latencies_ms) / max(1, len(latencies_ms)), 1),
        'variants': {
            vname: {
                'overall': metrics(totals[vname]),
                'by_group': {g: metrics(cnt) for g, cnt in sorted(by_group[vname].items())},
            }
            for vname in variants
        },
        'per_frame': per_frame,
    }
    return summary


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--model-dir', type=Path, required=True, help='Local directory of mask2former-swin-large-mapillary-vistas-semantic')
    ap.add_argument('--device', choices=('cuda', 'cpu'), default=None)
    ap.add_argument('--dataset', type=Path, action='append', default=[], help='Override dataset dir(s) to evaluate')
    ap.add_argument('--fallback-img-dir', type=Path, default=None, help='Optional fallback image dir (e.g., KITTI image_2)')
    ap.add_argument('--skip-sha', action='store_true')
    ap.add_argument('--output', type=Path, default=ROOT / 'outputs/road_training/lane_mapillary_company_blind/report.json')
    args = ap.parse_args()

    detector = MapillaryLaneDetector(model_dir=args.model_dir, device=args.device)
    targets = args.dataset if args.dataset else [ROOT / p for p in DEFAULT_COMPANY_SETS]

    report = {
        'schema': 'song_mapillary_company_blind_v1',
        'metric': '960x540 visible painted segment F1 (len>=16px, bidir>=50%, tol=8px)',
        'model_dir': str(args.model_dir),
        'decode_kwargs': detector.DEFAULT_DECODE_KWARGS,
        'datasets': {},
    }

    for ds in targets:
        if not ds.is_dir():
            print(f'[SKIP] Missing dataset dir: {ds}', flush=True)
            continue
        res = eval_dataset(detector, ds, args.fallback_img_dir, skip_sha=args.skip_sha)
        report['datasets'][ds.name] = res
        for vname, vdata in res['variants'].items():
            ov = vdata['overall']
            print(
                f"[{ds.name} | {vname}] ({res['frames']}fr, {res['avg_ms']}ms/fr) "
                f"F1={ov['f1']:.4f} (P={ov['precision']:.4f} R={ov['recall']:.4f} TP={ov['tp']} FP={ov['fp']} FN={ov['fn']})",
                flush=True,
            )
            for g, gm in vdata['by_group'].items():
                if len(vdata['by_group']) > 1:
                    print(
                        f"    - {g:16s}: F1={gm['f1']:.4f} (P={gm['precision']:.4f} R={gm['recall']:.4f} TP={gm['tp']} FP={gm['fp']} FN={gm['fn']})",
                        flush=True,
                    )

    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, ensure_ascii=False, indent=2) + '\n', encoding='utf-8')
    print(f'Saved report: {args.output}', flush=True)


if __name__ == '__main__':
    main()
