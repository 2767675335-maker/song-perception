#!/usr/bin/env python3
"""Merge multiple 2D camera prediction JSON caches via per-class Weighted Boxes Fusion."""
import argparse
import hashlib
import json
from pathlib import Path
from typing import Iterable

import numpy as np

CATEGORIES = (0, 1, 2)


def box_iou_2d(box: np.ndarray, boxes: np.ndarray) -> np.ndarray:
    """Compute 2D IoU between one [x1, y1, x2, y2] box and an (N, 4) array."""
    if len(boxes) == 0:
        return np.zeros((0,), dtype=np.float64)
    x1 = np.maximum(box[0], boxes[:, 0])
    y1 = np.maximum(box[1], boxes[:, 1])
    x2 = np.minimum(box[2], boxes[:, 2])
    y2 = np.minimum(box[3], boxes[:, 3])
    inter = np.maximum(0.0, x2 - x1) * np.maximum(0.0, y2 - y1)
    area_a = max(0.0, float(box[2] - box[0])) * max(0.0, float(box[3] - box[1]))
    area_b = np.maximum(0.0, boxes[:, 2] - boxes[:, 0]) * np.maximum(0.0, boxes[:, 3] - boxes[:, 1])
    union = area_a + area_b - inter
    return np.where(union > 0.0, inter / union, 0.0)


def wbf_2d_class(
    model_boxes: list[np.ndarray],
    model_scores: list[np.ndarray],
    weights: Iterable[float],
    iou_thr: float = 0.55,
    skip_box_thr: float = 0.10,
) -> tuple[np.ndarray, np.ndarray]:
    """Fuse 2D boxes of a single category across N models via Weighted Boxes Fusion."""
    w_arr = np.asarray(list(weights), dtype=np.float64)
    num_models = len(model_boxes)
    if len(model_scores) != num_models or len(w_arr) != num_models:
        raise ValueError('model_boxes, model_scores, and weights must have identical length')
    if num_models == 0:
        return np.zeros((0, 4), dtype=np.float64), np.zeros((0,), dtype=np.float64)
    if np.any(w_arr < 0):
        raise ValueError('Model weights must be non-negative')
    w_sum = float(w_arr.sum())
    if w_sum <= 0.0:
        raise ValueError(f'Sum of model weights must be positive, got {w_sum}')

    candidates = []
    for m_idx, (boxes, scores) in enumerate(zip(model_boxes, model_scores)):
        w_m = float(w_arr[m_idx])
        if len(boxes) == 0 or w_m <= 0.0:
            continue
        for box, sc in zip(boxes, scores):
            sc_f = float(sc)
            if sc_f < skip_box_thr:
                continue
            candidates.append((w_m * sc_f, sc_f, m_idx, np.asarray(box, dtype=np.float64)))

    if not candidates:
        return np.zeros((0, 4), dtype=np.float64), np.zeros((0,), dtype=np.float64)

    candidates.sort(key=lambda item: (item[0], item[1], -item[2]), reverse=True)

    cluster_boxes: list[np.ndarray] = []
    cluster_w_sums: list[float] = []
    cluster_model_best: list[np.ndarray] = []

    for ws, sc_f, m_idx, box in candidates:
        if not cluster_boxes:
            cluster_boxes.append(box.copy())
            cluster_w_sums.append(ws)
            mb = np.full((num_models,), -1.0, dtype=np.float64)
            mb[m_idx] = sc_f
            cluster_model_best.append(mb)
            continue

        ious = box_iou_2d(box, np.asarray(cluster_boxes, dtype=np.float64))
        best_c = int(np.argmax(ious))
        if ious[best_c] >= iou_thr:
            old_w = cluster_w_sums[best_c]
            new_w = old_w + ws
            cluster_boxes[best_c] = (cluster_boxes[best_c] * old_w + box * ws) / new_w
            cluster_w_sums[best_c] = new_w
            if sc_f > cluster_model_best[best_c][m_idx]:
                cluster_model_best[best_c][m_idx] = sc_f
        else:
            cluster_boxes.append(box.copy())
            cluster_w_sums.append(ws)
            mb = np.full((num_models,), -1.0, dtype=np.float64)
            mb[m_idx] = sc_f
            cluster_model_best.append(mb)

    out_boxes = np.asarray(cluster_boxes, dtype=np.float64)
    mb_mat = np.asarray(cluster_model_best, dtype=np.float64)
    out_scores = (np.where(mb_mat >= 0.0, mb_mat, 0.0) @ w_arr) / w_sum
    order = np.argsort(-out_scores, kind='mergesort')
    return out_boxes[order], out_scores[order]


def merge_camera_packets(
    packets: list[dict],
    weights: list[float],
    iou_thr: float = 0.55,
    skip_box_thr: float = 0.10,
    source_paths: list[str] | None = None,
    class_weights: dict[int, list[float]] | None = None,
) -> dict:
    """Merge multiple loaded camera prediction JSON dicts into one ensemble packet."""
    if not packets:
        raise ValueError('At least one camera packet is required')
    if len(weights) != len(packets):
        raise ValueError('weights length must match inputs length')
    per_class_w = {
        cat: (list(class_weights[cat]) if class_weights and cat in class_weights else list(weights))
        for cat in CATEGORIES
    }
    for cat, cw in per_class_w.items():
        if len(cw) != len(packets):
            raise ValueError(f'class_weights[{cat}] length must match inputs length')

    split = packets[0]['split']
    frame_keys = list(packets[0]['frames'].keys())
    for idx, pkt in enumerate(packets[1:], 1):
        if pkt['split'] != split:
            raise ValueError(f"Split mismatch at input {idx}: expected {split}, got {pkt['split']}")
        if list(pkt['frames'].keys()) != frame_keys:
            raise ValueError(f'Frame-key order mismatch at input {idx}')

    merged_frames: dict[str, list[dict]] = {}
    for fid in frame_keys:
        per_model_dets = [pkt['frames'][fid] for pkt in packets]
        frame_out = []
        for cat in CATEGORIES:
            m_boxes = []
            m_scores = []
            for dets in per_model_dets:
                cat_dets = [d for d in dets if int(d['category']) == cat]
                if cat_dets:
                    m_boxes.append(np.asarray([d['bbox'] for d in cat_dets], dtype=np.float64))
                    m_scores.append(np.asarray([d['score'] for d in cat_dets], dtype=np.float64))
                else:
                    m_boxes.append(np.zeros((0, 4), dtype=np.float64))
                    m_scores.append(np.zeros((0,), dtype=np.float64))
            fb, fs = wbf_2d_class(m_boxes, m_scores, per_class_w[cat], iou_thr=iou_thr, skip_box_thr=skip_box_thr)
            for box, sc in zip(fb.tolist(), fs.tolist()):
                frame_out.append({'category': cat, 'score': float(sc), 'bbox': box})
        frame_out.sort(key=lambda d: d['score'], reverse=True)
        merged_frames[fid] = frame_out

    sources = [
        {
            'path': source_paths[i] if source_paths else f'input_{i}',
            'weights_sha256': pkt.get('weights_sha256', ''),
            'imgsz': pkt.get('imgsz', None),
            'weight': float(weights[i]),
        }
        for i, pkt in enumerate(packets)
    ]
    provenance = json.dumps(
        {'sources': sources, 'class_weights': per_class_w, 'iou_thr': iou_thr, 'skip_box_thr': skip_box_thr},
        sort_keys=True,
    )
    return {
        'split': split,
        'weights_sha256': hashlib.sha256(provenance.encode('utf-8')).hexdigest(),
        'imgsz': 'ensemble',
        'confidence_floor': float(skip_box_thr),
        'nms_iou': float(iou_thr),
        'sources': sources,
        'class_weights': {str(k): v for k, v in per_class_w.items()},
        'frames': merged_frames,
    }


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--inputs', nargs='+', type=Path, required=True)
    ap.add_argument('--weights', nargs='+', type=float, required=True)
    ap.add_argument('--class-weights-json', type=str, default=None)
    ap.add_argument('--iou-thr', type=float, default=0.55)
    ap.add_argument('--skip-box-thr', type=float, default=0.10)
    ap.add_argument('--output', type=Path, required=True)
    return ap.parse_args(argv)


def main(argv: list[str] | None = None):
    args = parse_args(argv)
    if len(args.inputs) != len(args.weights):
        raise ValueError('--inputs and --weights must have the same length')
    cw = None
    if args.class_weights_json:
        raw = json.loads(args.class_weights_json)
        cw = {int(k): [float(x) for x in v] for k, v in raw.items()}
    packets = [json.loads(p.read_text(encoding='utf-8')) for p in args.inputs]
    merged = merge_camera_packets(
        packets,
        args.weights,
        iou_thr=args.iou_thr,
        skip_box_thr=args.skip_box_thr,
        source_paths=[str(p) for p in args.inputs],
        class_weights=cw,
    )
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open('w', encoding='utf-8') as out:
        json.dump(merged, out, allow_nan=False, separators=(',', ':'))
        out.write('\n')
    print(f'[2D WBF] {merged["split"]} frames={len(merged["frames"])} -> {args.output}', flush=True)


if __name__ == '__main__':
    main()
