"""Unit tests for Mapillary Mask2Former visible lane segment decoder."""
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.models.lane_mapillary import (
    CLASS_CURB,
    CLASS_LANE_GENERAL,
    CLASS_RAIL_TRACK,
    CLASS_ROAD,
    CLASS_SIDEWALK,
    CLASS_TERRAIN,
    decode_lane_segments,
)


def _draw_thick_line(mask, argmax, p0, p1, value=1, cls=CLASS_LANE_GENERAL, thickness=5):
    import cv2

    cv2.line(mask, p0, p1, value, thickness)
    if argmax is not None:
        cv2.line(argmax, p0, p1, cls, thickness)


def test_keeps_road_dashed_lanes_and_drops_short_speck():
    h, w = 540, 960
    mask = np.zeros((h, w), dtype=np.uint8)
    argmax = np.full((h, w), CLASS_ROAD, dtype=np.int32)
    prob = np.zeros((h, w), dtype=np.float32)

    _draw_thick_line(mask, argmax, (420, 500), (460, 380))
    _draw_thick_line(mask, argmax, (475, 340), (490, 290))
    # Tiny speck (< 16 px)
    mask[300:306, 200:205] = 1
    prob[mask > 0] = 0.85

    segs = decode_lane_segments(mask, prob, argmax, semantic_guard=True, min_mean_prob=0.55)
    assert len(segs) == 2, f'Expected 2 dashed segments, got {len(segs)}'


def test_rejects_curb_edge_and_rail_track_false_positives():
    h, w = 540, 960
    mask = np.zeros((h, w), dtype=np.uint8)
    argmax = np.full((h, w), CLASS_ROAD, dtype=np.int32)
    prob = np.zeros((h, w), dtype=np.float32)

    # Real lane line surrounded by road on both sides
    _draw_thick_line(mask, argmax, (400, 520), (440, 360))
    # Fake curb edge: sidewalk/curb to its right
    argmax[:, 620:] = CLASS_SIDEWALK
    argmax[:, 610:622] = CLASS_CURB
    _draw_thick_line(mask, argmax, (606, 520), (606, 360))
    # Fake rail track line
    argmax[350:520, 200:260] = CLASS_RAIL_TRACK
    _draw_thick_line(mask, argmax, (230, 520), (230, 360))
    prob[mask > 0] = 0.85

    segs = decode_lane_segments(mask, prob, argmax, semantic_guard=True, max_side_edge_thr=0.35, max_rail_near_thr=0.12)
    assert len(segs) == 1, f'Expected only the real road lane (1), got {len(segs)}'
    xs = [p[0] for p in segs[0]]
    assert 390 <= np.mean(xs) <= 450, f'Wrong surviving segment: x_mean={np.mean(xs)}'


def test_rejects_horizontal_stop_bar_and_low_prob_halo():
    h, w = 540, 960
    mask = np.zeros((h, w), dtype=np.uint8)
    argmax = np.full((h, w), CLASS_ROAD, dtype=np.int32)
    prob = np.zeros((h, w), dtype=np.float32)

    # Horizontal stop bar
    _draw_thick_line(mask, argmax, (300, 420), (600, 420))
    prob[415:426, 295:605] = 0.90
    # Low-prob halo (separated from horizontal stop bar)
    _draw_thick_line(mask, argmax, (700, 520), (720, 360))
    prob[355:525, 695:725] = 0.30

    segs = decode_lane_segments(mask, prob, argmax, min_mean_prob=0.55)
    assert len(segs) == 0, f'Expected 0 surviving segments, got {len(segs)}'


def test_keeps_highway_shoulder_line_bordering_terrain():
    h, w = 540, 960
    mask = np.zeros((h, w), dtype=np.uint8)
    argmax = np.full((h, w), CLASS_ROAD, dtype=np.int32)
    prob = np.zeros((h, w), dtype=np.float32)

    argmax[:, 660:] = CLASS_TERRAIN
    _draw_thick_line(mask, argmax, (640, 520), (600, 320))
    prob[mask > 0] = 0.80

    segs = decode_lane_segments(mask, prob, argmax, semantic_guard=True, max_side_edge_thr=0.15)
    assert len(segs) == 1, f'Expected highway shoulder line bordering grass to be kept, got {len(segs)}'


def test_splits_merged_dashed_line_at_prob_valley():
    h, w = 540, 960
    mask = np.zeros((h, w), dtype=np.uint8)
    argmax = np.full((h, w), CLASS_ROAD, dtype=np.int32)
    prob = np.zeros((h, w), dtype=np.float32)

    _draw_thick_line(mask, argmax, (460, 500), (460, 300), thickness=5)
    prob[mask > 0] = 0.90
    # Faint asphalt gap between two dashes
    prob[390:415, :] = 0.35

    segs = decode_lane_segments(mask, prob, argmax, valley_split_prob=0.60)
    assert len(segs) == 2, f'Expected 2 split dashed segments across probability valley, got {len(segs)}'


if __name__ == '__main__':
    test_keeps_road_dashed_lanes_and_drops_short_speck()
    test_rejects_curb_edge_and_rail_track_false_positives()
    test_rejects_horizontal_stop_bar_and_low_prob_halo()
    test_keeps_highway_shoulder_line_bordering_terrain()
    test_splits_merged_dashed_line_at_prob_valley()
    print('ALL 5 test_lane_mapillary tests PASSED')
