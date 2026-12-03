import importlib.util
from pathlib import Path
import unittest

import numpy as np

ROOT = Path(__file__).resolve().parents[1]


def load(name, file):
    spec = importlib.util.spec_from_file_location(name, ROOT / file)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


tracker_module = load('song_tracker', 'src/tracking/tracker.py')


def box(x, y, yaw=0.0, length=4.0, width=1.8, height=1.5, z=1.5):
    return np.array([x, y, z, length, width, height, yaw], dtype=float)


class BevIouTests(unittest.TestCase):
    def test_identical_boxes_score_one(self):
        a = box(5, 3, yaw=.3)
        self.assertAlmostEqual(tracker_module.bev_iou(a, a.copy()), 1.0, places=6)

    def test_disjoint_boxes_score_zero(self):
        self.assertAlmostEqual(tracker_module.bev_iou(box(0, 0), box(40, 0)), 0.0)

    def test_half_overlap_along_length_is_one_third(self):
        # 4x1.8 shifted 2.0 m along x: intersection 2x1.8, union 3*4*1.8-2*1.8
        iou = tracker_module.bev_iou(box(0, 0), box(2, 0))
        self.assertAlmostEqual(iou, 3.6 / 10.8, places=6)

    def test_rotation_by_ninety_degrees_on_square_is_one(self):
        a = box(0, 0, yaw=0.0, length=2.0, width=2.0)
        b = box(0, 0, yaw=np.pi / 2, length=2.0, width=2.0)
        self.assertAlmostEqual(tracker_module.bev_iou(a, b), 1.0, places=6)

    def test_iou_matrix_shape_and_symmetry(self):
        left = np.stack([box(0, 0), box(10, 0), box(20, 0)])
        right = np.stack([box(0.5, 0), box(30, 0)])
        matrix = tracker_module.iou_matrix(left, right)
        self.assertEqual(matrix.shape, (3, 2))
        self.assertAlmostEqual(matrix[0, 0], tracker_module.bev_iou(left[0], right[0]))
        self.assertEqual(matrix[2, 1], 0.0)

    def test_empty_inputs_produce_empty_matrix(self):
        self.assertEqual(tracker_module.iou_matrix(np.zeros((0, 7)), np.stack([box(0, 0)])).shape, (0, 1))
        self.assertEqual(tracker_module.iou_matrix(np.stack([box(0, 0)]), np.zeros((0, 7))).shape, (1, 0))


class TrackerTests(unittest.TestCase):
    def setUp(self):
        self.tracker = tracker_module.Tracker(scan_period=.1, min_iou=.1, max_age=2, min_hits=1)

    def run_steps(self, positions, frame_ids, cls='Car'):
        outputs = []
        for (x, y), fid in zip(positions, frame_ids):
            tracks = self.tracker.step(np.stack([box(x, y)]), [cls], frame_id=fid)
            outputs.append([t.id for t in tracks])
        return outputs

    def test_identity_is_stable_across_regular_motion(self):
        ids = self.run_steps([(0, 0), (1, 0), (2, 0), (3, 0)], [0, 1, 2, 3])
        self.assertEqual({i for step in ids for i in step}, {ids[0][0]})

    def test_velocity_uses_true_frame_gap(self):
        # 1 m per raw frame at 10 Hz -> 10 m/s, samples every third frame
        self.run_steps([(0, 0), (3, 0), (6, 0), (9, 0), (12, 0)], [0, 3, 6, 9, 12])
        velocity = self.tracker.tracks[0].velocity
        self.assertAlmostEqual(velocity[0], 10.0, delta=1.5)
        self.assertAlmostEqual(velocity[1], 0.0, delta=.5)

    def test_different_class_never_reuses_identity(self):
        first = self.tracker.step(np.stack([box(0, 0)]), ['Car'], frame_id=0)
        second = self.tracker.step(np.stack([box(0, 0)]), ['Pedestrian'], frame_id=1)
        self.assertNotEqual(first[0].id, second[0].id)
        self.assertEqual(second[0].cls, 'Pedestrian')

    def test_short_occlusion_keeps_identity(self):
        self.tracker.step(np.stack([box(0, 0)]), ['Car'], frame_id=0)
        self.tracker.step(np.stack([box(1, 0)]), ['Car'], frame_id=1)
        self.tracker.step(np.zeros((0, 7)), [], frame_id=2)
        tracks = self.tracker.step(np.stack([box(3, 0)]), ['Car'], frame_id=3)
        self.assertEqual(tracks[0].id, 1)
        self.assertEqual(len(self.tracker.tracks), 1)

    def test_long_occlusion_retires_track_and_starts_new_identity(self):
        first = self.tracker.step(np.stack([box(0, 0)]), ['Car'], frame_id=0)
        for fid in (1, 2, 3, 4):
            self.tracker.step(np.zeros((0, 7)), [], frame_id=fid)
        again = self.tracker.step(np.stack([box(0, 0)]), ['Car'], frame_id=5)
        self.assertNotEqual(first[0].id, again[0].id)

    def test_duplicate_detections_get_separate_identities(self):
        tracks = self.tracker.step(np.stack([box(0, 0), box(0.05, 0)]), ['Car', 'Car'], frame_id=0)
        self.assertEqual(len({t.id for t in tracks}), 2)

    def test_two_objects_of_same_class_keep_separate_identities(self):
        ids = []
        for fid, dx in enumerate((0, 1, 2, 3, 4)):
            tracks = self.tracker.step(np.stack([box(dx, 0), box(dx, 10)]), ['Car', 'Car'], frame_id=fid)
            ids.append(sorted(t.id for t in tracks))
        self.assertEqual(len({tuple(i) for i in ids}), 1)

    def test_empty_frame_does_not_create_tracks(self):
        tracks = self.tracker.step(np.zeros((0, 7)), [], frame_id=0)
        self.assertEqual(tracks, [])

    def test_min_hits_suppresses_unconfirmed_tracks(self):
        conservative = tracker_module.Tracker(scan_period=.1, min_iou=.1, max_age=2, min_hits=2)
        first = conservative.step(np.stack([box(0, 0)]), ['Car'], frame_id=0)
        second = conservative.step(np.stack([box(1, 0)]), ['Car'], frame_id=1)
        self.assertEqual(first, [])
        self.assertEqual(len(second), 1)

    def test_irregular_frame_gaps_keep_identity(self):
        ids = self.run_steps([(0, 0), (2, 0), (5, 0), (7, 0), (12, 0)], [0, 2, 5, 7, 12])
        self.assertEqual(len({i for step in ids for i in step}), 1)

    def test_bev_iou_gate_rejects_far_jump(self):
        self.tracker.step(np.stack([box(0, 0)]), ['Car'], frame_id=0)
        tracks = self.tracker.step(np.stack([box(60, 0)]), ['Car'], frame_id=1)
        self.assertNotEqual(tracks[0].id, 1)


if __name__ == '__main__':
    unittest.main()
