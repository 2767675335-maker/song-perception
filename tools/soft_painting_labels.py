#!/usr/bin/env python3
"""Packed class+confidence labels for the soft-painting ablation of U1.

The U1 cache stores one uint8 per laser point: 0 = background, 1 = Car,
2 = Pedestrian, 3 = Cyclist. The soft variant keeps the same file format and
the same size by packing a 6-bit quantised confidence above the 2-bit class:

    value = class | (round(confidence * 63) << 2)

so ``class = value & 3`` and ``confidence = (value >> 2) / 63``. Class 0 points
carry zero confidence and expand to ``is_bg = 1`` exactly as before; painted
points carry ``is_class = confidence`` and ``is_bg = 1 - confidence``.

Holding the format fixed is what makes the ablation single-variable: the cache
filename, the length assertion in the dataset, the GT-database sampler and the
whole training loop are unchanged, and only the one-hot expansion differs.
"""
from __future__ import annotations

import numpy as np

from prepare_pointpainting_labels import (
    BIKE_COCO, PED_COCO, U1_CAR_COCO, dilate_mask_3x3, is_paired_rider,
)

LEVELS = 63.0


def build_packed_maps(
    height: int,
    width: int,
    cls_ids: np.ndarray,
    confs: np.ndarray,
    xyxy: np.ndarray,
    masks: np.ndarray | None = None,
) -> np.ndarray:
    """Class map with per-pixel confidence packed into the high six bits.

    Mirrors ``build_uint8_label_map`` exactly: same class mapping (Car = COCO
    car only, paired rider -> Cyclist), same 3x3 dilation of pedestrian and
    cyclist masks, same ascending-label paint order so 3 > 2 > 1 wins.
    """
    label = np.zeros((height, width), dtype=np.uint8)
    if len(cls_ids) == 0:
        return label
    bike_boxes = [xyxy[i] for i, c in enumerate(cls_ids) if int(c) in BIKE_COCO]
    items = []
    for i, (c, box) in enumerate(zip(cls_ids, xyxy, strict=True)):
        ci = int(c)
        lbl = 0
        if ci in U1_CAR_COCO:
            lbl = 1
        elif ci in BIKE_COCO:
            lbl = 3
        elif ci in PED_COCO:
            lbl = 3 if is_paired_rider(box, bike_boxes, require_below_mid=True) else 2
        if lbl > 0:
            items.append((lbl, i, box))
    items.sort(key=lambda t: t[0])

    packed = np.zeros((height, width), dtype=np.uint8)
    for lbl, i, box in items:
        conf = np.uint8(np.clip(np.rint(float(confs[i]) * LEVELS), 1, int(LEVELS)))
        if masks is not None:
            m = masks[i]
            if m.shape != (height, width):
                import cv2
                m = cv2.resize(m, (width, height), interpolation=cv2.INTER_NEAREST)
            m_u8 = (m > 0.5).astype(np.uint8)
            if lbl in (2, 3):
                m_u8 = dilate_mask_3x3(m_u8)
            region = m_u8 > 0
        else:
            x1, y1 = max(0, int(np.floor(box[0]))), max(0, int(np.floor(box[1])))
            x2, y2 = min(width, int(np.ceil(box[2]))), min(height, int(np.ceil(box[3])))
            if x2 <= x1 or y2 <= y1:
                continue
            region = (slice(y1, y2), slice(x1, x2))
        label[region] = lbl
        packed[region] = np.uint8(lbl) | np.uint8(int(conf) << 2)
    return packed


def attach_soft_from_u8(pts_4ch: np.ndarray, packed: np.ndarray) -> np.ndarray:
    """Expand (N, 4) points and packed labels into (N, 8) with continuous painting.

    Channel order matches the one-hot version: x, y, z, intensity, is_car,
    is_ped, is_cyc, is_bg.
    """
    if len(pts_4ch) == 0:
        return np.zeros((0, 8), dtype=np.float32)
    packed = packed.astype(np.uint8, copy=False)
    cls = (packed & 3).astype(np.int64)
    conf = (packed >> 2).astype(np.float32) / LEVELS
    foreground = np.zeros((len(packed), 3), dtype=np.float32)
    for channel in range(3):
        foreground[:, channel] = np.where(cls == channel + 1, conf, 0.0)
    background = np.where(cls > 0, np.clip(1.0 - conf, 0.0, 1.0), 1.0).astype(np.float32)
    return np.concatenate([pts_4ch.astype(np.float32), foreground, background[:, None]], axis=1)


def check_roundtrip() -> None:
    """Class must survive packing and the confidence must stay within one step.

    Painted points are clipped to a confidence of at least one level, matching
    ``build_packed_maps``; a painted point quantised to zero would be read back
    as background. The real cache cannot hit that case because YOLO predictions
    enter it at conf >= 0.15, i.e. level 9 or above.
    """
    rng = np.random.default_rng(0)
    classes = rng.integers(0, 4, size=4096)
    confs = 0.15 + 0.85 * rng.random(4096)
    packed = (classes.astype(np.uint8)
              | (np.clip(np.rint(confs * LEVELS), 1, int(LEVELS)).astype(np.uint8) << 2))
    point_cloud = np.zeros((4096, 4), dtype=np.float32)
    expanded = attach_soft_from_u8(point_cloud, packed)
    painted = classes > 0
    assert np.all(expanded[~painted, 4:7] == 0.0), 'unpainted points must carry no class evidence'
    assert np.array_equal(expanded[painted, 4:7].argmax(axis=1) + 1, classes[painted]), 'class lost'
    got = expanded[painted, 4:7].max(axis=1)
    assert np.all(np.abs(got - confs[painted]) <= 0.5 / LEVELS + 1e-6), 'confidence off by more than one step'
    assert np.all(expanded[~painted, 7] == 1.0), 'background channel must be 1 on unpainted points'
    assert np.allclose(expanded[painted, 4:8].sum(axis=1), 1.0, atol=1e-5), 'channels must sum to 1'


if __name__ == '__main__':
    check_roundtrip()
    print('soft painting label packing: OK')
