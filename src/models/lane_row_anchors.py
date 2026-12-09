"""Trace visible lane paint from a segmentation probability map."""
from dataclasses import dataclass

import cv2
import numpy as np


@dataclass(frozen=True)
class RowAnchorConfig:
    probability: float = .55
    paint_contrast: float = 9.
    minimum_rows: int = 6
    maximum_gap: int = 4
    minimum_ridge_fraction: float = 0.
    vanishing_tolerance: float = 0.


def _peaks(probability, contrast, threshold, paint_contrast):
    width = len(probability)
    maxima = cv2.dilate(probability[None, :], np.ones((1, 15), np.uint8))[0]
    xs = np.flatnonzero((probability >= threshold) & (probability == maxima)
                        & (contrast >= paint_contrast))
    xs = xs[(xs > 5) & (xs < width - 6)]
    return [int(cluster[len(cluster) // 2])
            for cluster in np.split(xs, np.flatnonzero(np.diff(xs) > 1) + 1) if len(cluster)]


def _link_rows(probabilities, contrast, top, bottom, step, config):
    active, finished = [], []
    for y in range(bottom, top - 1, -step):
        recent = [track for track in active if track[-1][1] - y <= config.maximum_gap * step]
        finished.extend(track for track in active if track[-1][1] - y > config.maximum_gap * step)
        peaks = _peaks(probabilities[y], contrast[y], config.probability, config.paint_contrast)
        matches = []
        for index, track in enumerate(recent):
            last_x, last_y = track[-1]
            dy = last_y - y
            slope = 0.
            if len(track) > 1:
                old_x, old_y = track[max(0, len(track) - 4)]
                slope = (last_x - old_x) / (old_y - last_y)
            predicted_x = last_x + slope * dy
            radius = 5. + (1.25 if len(track) > 1 else 3.) * dy
            matches.extend((abs(x - predicted_x) / radius, index, x) for x in peaks
                           if abs(x - predicted_x) <= radius and abs(x - last_x) <= 5 * dy)
        used_tracks, used_peaks = set(), set()
        for _, index, x in sorted(matches):
            if index in used_tracks or x in used_peaks:
                continue
            recent[index].append((x, y))
            used_tracks.add(index)
            used_peaks.add(x)
        active = recent + [[(x, y)] for x in peaks if x not in used_peaks]
    return finished + active


def row_anchor_candidates(image, probabilities, roi, config=RowAnchorConfig()):
    """Return polylines supported by segmentation peaks and local paint."""
    height, width = image.shape[:2]
    if probabilities.shape != (height, width) or not np.isfinite(probabilities).all():
        raise ValueError('Expected finite lane probabilities in native image coordinates')
    step = max(2, round(height / 108))
    lightness = cv2.cvtColor(image, cv2.COLOR_BGR2HLS)[:, :, 1].astype(np.float32)
    contrast = cv2.morphologyEx(lightness, cv2.MORPH_TOPHAT, np.ones((1, max(9, width // 40 | 1)), np.uint8))
    contrast = cv2.dilate(contrast, np.ones((3, 7), np.uint8))
    roi_mask = np.zeros((height, width), np.uint8)
    polygon = np.asarray(roi, np.int32)
    cv2.fillPoly(roi_mask, [polygon], 1)
    rows = polygon[:, 1].clip(0, height - 1)
    top, bottom = rows.min(), rows.max()
    perspective_row = top - .04 * height
    tracks = _link_rows(np.where(roi_mask, probabilities, -1.), contrast,
                        int(top), int(bottom), step, config)
    lines = []
    for track in tracks:
        if len(track) < config.minimum_rows:
            continue
        points = np.asarray(track[::-1], dtype=np.int32)
        span = int(points[-1, 1] - points[0, 1])
        if len(points) * step < .55 * (span + step):
            continue
        xs, ys = points.T
        if config.vanishing_tolerance:
            slope, intercept = np.polyfit(ys, xs, 1)
            if abs(slope * perspective_row + intercept - width / 2) > config.vanishing_tolerance * width:
                continue
        if config.minimum_ridge_fraction:
            distance = np.maximum(4, np.rint((ys - perspective_row) * .13)).astype(int)
            centre = np.stack([lightness[ys, (xs + offset).clip(0, width - 1)]
                               for offset in (-2, 0, 2)]).max(axis=0)
            left = lightness[ys, (xs - distance).clip(0, width - 1)]
            right = lightness[ys, (xs + distance).clip(0, width - 1)]
            if np.mean(centre - np.maximum(left, right) >= 8.) < config.minimum_ridge_fraction:
                continue
        simplified = cv2.approxPolyDP(points, max(1., width / 480), False).reshape(-1, 2)
        score = float(probabilities[ys, xs].mean())
        lines.append({'points': simplified.tolist(), 'anchor_count': len(points),
                      'semantic_confidence': score, 'evidence_origin': 'segmentation_row_anchors'})
    return sorted(lines, key=lambda line: (line['anchor_count'], line['semantic_confidence']), reverse=True)


def add_novel_lanes(baseline, candidates, shape, tolerance=8):
    """Keep the baseline and append candidates with meaningful uncovered extent."""
    merged = list(baseline)
    for line in candidates:
        candidate = np.zeros(shape, np.uint8)
        cv2.polylines(candidate, [np.asarray(line['points'], np.int32)], False, 1, 1)
        existing = np.ones(shape, np.uint8)
        for previous in merged:
            cv2.polylines(existing, [np.rint(previous['points']).astype(np.int32)], False, 0, 1)
        pixels = candidate.astype(bool)
        novel = cv2.distanceTransform(existing, cv2.DIST_L2, 5)[pixels] > tolerance
        if novel.sum() >= max(20, .25 * len(novel)):
            merged.append(line)
    return merged
