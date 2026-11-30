"""Regressions for image-only geometry and transverse road-marking rejection."""
from pathlib import Path
import sys
import unittest
from dataclasses import replace

import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.models.lane_geometry import (LaneGeometryConfig, detect_lane_geometry, segment_geometry,
                                      elongated_markings, marking_width_evidence, merge_duplicate_lines,
                                      short_fragment_has_paint, suppress_non_lane_geometry, white_dash_tracks)


class LaneGeometryTests(unittest.TestCase):
    def test_horizontal_markings_and_inconsistent_perspective_are_rejected(self):
        config = LaneGeometryConfig()
        self.assertIsNone(segment_geometry([200, 400, 700, 402], 960, 540, config))
        self.assertIsNone(segment_geometry([50, 310, 50, 460], 960, 540, config))
        self.assertIsNotNone(segment_geometry([445, 320, 330, 460], 960, 540, config))

    def test_synthetic_two_lane_scene_retains_left_and_right_geometry(self):
        image = np.full((540, 960, 3), 60, dtype=np.uint8)
        cv2.line(image, (445, 310), (280, 460), (230, 230, 230), 7)
        cv2.line(image, (515, 310), (680, 460), (230, 230, 230), 7)
        before = image.copy()
        result = detect_lane_geometry(image)
        self.assertTrue(np.array_equal(image, before))
        self.assertTrue(any(line['points'][-1][0] < 400 for line in result['lines']))
        self.assertTrue(any(line['points'][-1][0] > 560 for line in result['lines']))

    def test_empty_image_returns_empty_result(self):
        result = detect_lane_geometry(np.zeros((540, 960, 3), dtype=np.uint8))
        self.assertEqual(result['lines'], [])

    def test_short_fragment_requires_finite_width_and_contrast_on_both_sides(self):
        lightness = np.full((540, 960), 70, dtype=np.uint8)
        points = [[480, 385], [480, 415]]
        lightness[:, 477:484] = 180
        self.assertTrue(short_fragment_has_paint(points, {'median_width_per_depth': .06}, lightness, 280))
        self.assertFalse(short_fragment_has_paint(points, {'median_width_per_depth': .01}, lightness, 280))
        lightness[:, :477] = 180
        self.assertFalse(short_fragment_has_paint(points, {'median_width_per_depth': .06}, lightness, 280))

    def test_broad_painted_component_is_rejected_but_long_stripe_survives(self):
        mask = np.zeros((100, 100), dtype=np.uint8)
        mask[5:25, 5:25] = 255
        mask[40:90, 50:55] = 255
        result = elongated_markings(mask, 3.)
        self.assertFalse(result[5:25, 5:25].any())
        self.assertTrue((result[40:90, 50:55] == 255).all())

    def test_complete_paint_width_detects_broad_shaft_despite_thin_edge_candidates(self):
        thin = np.zeros((540, 960), dtype=np.uint8)
        broad = thin.copy()
        points = [[445, 310], [280, 460]]
        cv2.line(thin, (445, 310), (280, 460), 255, 6)
        cv2.line(broad, (445, 310), (280, 460), 255, 20)
        thin_result = marking_width_evidence(thin, points, 540*.52)
        broad_result = marking_width_evidence(broad, points, 540*.52)
        threshold = LaneGeometryConfig().maximum_paint_width_per_depth
        self.assertLess(thin_result['median_width_per_depth'], threshold)
        self.assertGreater(broad_result['median_width_per_depth'], threshold)

    def test_duplicate_edges_merge_and_separate_boundary_survives(self):
        first = {'points': [[550, 330], [750, 460]], 'supported_rows': 120, 'vertical_span_pixels': 130}
        duplicate = {'points': [[641, 398], [751, 460]], 'supported_rows': 60, 'vertical_span_pixels': 62}
        left = {'points': [[420, 330], [300, 460]], 'supported_rows': 125, 'vertical_span_pixels': 130}
        merged = merge_duplicate_lines([first, duplicate, left], 960)
        self.assertEqual(len(merged), 2)
        self.assertIn(first, merged)
        self.assertIn(left, merged)

    def test_short_separated_dashes_can_form_one_supported_trajectory(self):
        image = np.full((540, 960, 3), 60, dtype=np.uint8)
        # Each individual dash has less vertical extent than a long-line fit.
        cv2.line(image, (427, 325), (420, 334), (230, 230, 230), 2)
        cv2.line(image, (404, 353), (389, 372), (230, 230, 230), 3)
        enabled = detect_lane_geometry(image)
        disabled = detect_lane_geometry(image, replace(LaneGeometryConfig(), recover_dashed_fragments=False))
        self.assertTrue(any(line.get('evidence_origin') == 'separated_paint_fragments' for line in enabled['lines']))
        self.assertEqual(disabled['lines'], [])

    def test_recovered_duplicate_cannot_replace_the_existing_supported_fit(self):
        original = {'points': [[550, 330], [750, 460]], 'supported_rows': 90,
                    'vertical_span_pixels': 130, 'evidence_origin': 'hough_segments'}
        recovered = {'points': [[551, 330], [751, 460]], 'supported_rows': 120,
                     'vertical_span_pixels': 130, 'evidence_origin': 'separated_paint_fragments'}
        self.assertEqual(merge_duplicate_lines([recovered, original], 960), [original])

    def test_greenish_roadside_edges_do_not_count_as_yellow_paint(self):
        image = np.full((540, 960, 3), 60, dtype=np.uint8)
        roadside_color = cv2.cvtColor(np.uint8([[[37, 125, 174]]]), cv2.COLOR_HSV2BGR)[0, 0].tolist()
        cv2.line(image, (515, 310), (680, 460), roadside_color, 6)
        previous = replace(LaneGeometryConfig(), check_marking_color=False)
        self.assertEqual(len(detect_lane_geometry(image, previous)['lines']), 1)
        self.assertEqual(detect_lane_geometry(image)['lines'], [])

    def test_steep_white_stripe_and_continuous_wider_yellow_stripe_are_recovered(self):
        previous = replace(LaneGeometryConfig(), refine_lane_candidates=False)
        cases = [
            ((389, 306), (100, 423), (195, 195, 195), 5, 'steep_white_segments'),
            ((443, 319), (416, 450), (70, 176, 185), 12, 'hough_segments'),
        ]
        for start, end, color, thickness, origin in cases:
            with self.subTest(origin=origin):
                image = np.full((540, 960, 3), 75, dtype=np.uint8)
                cv2.line(image, start, end, color, thickness)
                self.assertEqual(detect_lane_geometry(image, previous)['lines'], [])
                lines = detect_lane_geometry(image)['lines']
                self.assertEqual(len(lines), 1)
                self.assertEqual(lines[0]['evidence_origin'], origin)
                np.testing.assert_allclose(lines[0]['points'][-1], end, atol=6)

    def test_short_outer_dashes_follow_the_same_angle_and_stay_in_view(self):
        mask = np.zeros((540, 960), dtype=np.uint8)
        cv2.line(mask, (736, 337), (780, 347), 1, 2)
        cv2.line(mask, (912, 378), (959, 389), 1, 2)
        config = LaneGeometryConfig()
        self.assertEqual(white_dash_tracks(mask, replace(config, refine_outer_lane_geometry=False)), [])
        tracks = white_dash_tracks(mask, config)
        self.assertEqual(len(tracks), 1)
        self.assertEqual(tracks[0]['evidence_origin'], 'outer_white_dashes')
        self.assertLessEqual(tracks[0]['points'][-1][0], 959)

    def test_short_painted_boundary_rejects_a_close_outer_dash_candidate(self):
        lightness = np.full((540, 960), 80, dtype=np.uint8)
        boundary = [(600, 370), (708, 418)]
        curb = [(609, 343), (786, 425)]
        yellow = np.zeros_like(lightness)
        cv2.line(yellow, *boundary, 1, 6)
        for points in (boundary, curb):
            cv2.line(lightness, *points, 180, 6)
        lines = [{'points': boundary, 'evidence_origin': 'hough_segments'},
                 {'points': curb, 'evidence_origin': 'white_dash_centres'}]
        config = LaneGeometryConfig()
        saturation = np.zeros_like(lightness)
        before, _ = suppress_non_lane_geometry(lines, lightness, saturation, yellow,
                                                replace(config, refine_outer_lane_geometry=False))
        after, rejected = suppress_non_lane_geometry(lines, lightness, saturation, yellow, config)
        self.assertEqual(before, lines)
        self.assertEqual(after, lines[:1])
        self.assertEqual(rejected[0]['reason'], 'outside_painted_road_boundary')

    def test_wide_perspective_dashes_can_form_a_single_lane_marking(self):
        image = np.full((540, 960, 3), 60, dtype=np.uint8)
        for top, bottom, top_width, bottom_width in [(303, 310, 6, 8), (326, 342, 12, 17), (376, 423, 26, 38)]:
            top_x, bottom_x = 462-.12*(top-300), 462-.12*(bottom-300)
            polygon = [[top_x-top_width/2, top], [top_x+top_width/2, top],
                       [bottom_x+bottom_width/2, bottom], [bottom_x-bottom_width/2, bottom]]
            cv2.fillConvexPoly(image, np.rint(polygon).astype(np.int32), (197, 197, 197))
        lines = detect_lane_geometry(image)['lines']
        self.assertEqual(len(lines), 1)
        self.assertEqual(lines[0]['evidence_origin'], 'wide_white_dash_chain')
        self.assertAlmostEqual(lines[0]['points'][-1][0], 447, delta=4)

    def test_arrow_and_curb_edges_are_rejected_while_adjacent_stripes_remain(self):
        lightness = np.full((540, 960), 88, dtype=np.uint8)
        arrow = np.array([(480, 366), (503, 392), (487, 392), (487, 445),
                          (473, 445), (473, 392), (457, 392)])
        cv2.fillPoly(lightness, [arrow], 180)
        boundary = [(510, 312), (741, 461)]
        curb = [(527, 311), (784, 442)]
        stripe = [(440, 330), (363, 461)]
        for points in (boundary, curb, stripe):
            cv2.line(lightness, *points, 180, 6)
        yellow = np.zeros_like(lightness)
        cv2.line(yellow, *boundary, 1, 6)
        lines = [{'points': points, 'evidence_origin': 'hough_segments'}
                 for points in ([(478, 378), (478, 445)], boundary, curb, stripe)]
        kept, rejected = suppress_non_lane_geometry(lines, lightness, np.zeros_like(lightness),
                                                    yellow, LaneGeometryConfig())
        self.assertEqual([line['points'] for line in kept], [boundary, stripe])
        self.assertEqual([line['reason'] for line in rejected],
                         ['connected_paint_with_widened_shape', 'outside_painted_road_boundary'])


if __name__ == '__main__':
    unittest.main()
