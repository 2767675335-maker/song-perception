"""Equivalence tests for Step 2 pedestrian CPU refinement optimizations."""
import sys
import unittest
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
TOOLS = ROOT / 'tools'
for p in (str(ROOT), str(TOOLS)):
    if p not in sys.path:
        sys.path.insert(0, p)

import evaluate_pedestrian_refinement as ref_mod  # noqa: E402
from analyze_vehicle_results import load_calibration, resolve_kitti_training_file  # noqa: E402


def _reference_point_features(points, boxes, scores):
    from scipy.spatial import cKDTree

    spatial = cKDTree(points[:, :3])
    radii = np.clip(np.linalg.norm(boxes[:, 3:6] / 2, axis=1) + 0.95, 1.7, 2.9)
    crops = spatial.query_ball_point(boxes[:, :3], radii)
    rows = []
    for ids, box, score in zip(crops, boxes, scores, strict=True):
        local = (points[ids, :3] - box[:3]) @ ref_mod.coordinate_system(box)
        intensity = points[ids, 3]
        limits = np.maximum(box[3:6] / 2 + 0.38, [0.64, 0.64, 1.1])
        nearby = (abs(local) <= limits).all(axis=1)
        grid = np.stack([
            np.histogram2d(
                local[nearby, axis], local[nearby, 2], bins=(8, 8),
                range=((-limits[axis], limits[axis]), (-limits[2], limits[2])),
            )[0].ravel()
            for axis in (0, 1)
        ])
        samples = []
        for selected in (nearby, (abs(local) <= box[3:6] / 2 + 0.09).all(axis=1)):
            data = local[selected]
            quantiles = np.quantile(data, [0.05, 0.20, 0.5, 0.80, 0.95], axis=0).ravel() if len(data) else np.zeros(15)
            reflectance = intensity[selected].mean() if len(data) else 0.0
            samples.extend([np.log1p(len(data)), reflectance, *quantiles])
        rows.append(np.r_[
            np.log1p(grid.ravel()), samples, np.log(box[3:6] / ref_mod.SIZE_BIAS),
            np.linalg.norm(box[:2]) / 40, np.arctan2(box[1], box[0]),
            np.cos(box[6]), np.sin(box[6]), score,
        ])
    return np.asarray(rows, dtype=np.float32)


class TestPedestrianRefinementEquivalence(unittest.TestCase):
    def test_point_features_matches_kdtree_reference(self):
        pts_path = resolve_kitti_training_file(ref_mod.DATA, 'velodyne', '000003.bin')
        points = np.fromfile(pts_path, dtype=np.float32).reshape(-1, 4)
        boxes = np.array([
            [12.5, -1.5, -0.7, 0.85, 0.62, 1.72, 0.35],
            [24.0, 3.2, -0.5, 0.78, 0.58, 1.68, -1.10],
            [80.0, 10.0, 0.0, 0.80, 0.60, 1.70, 0.0],  # empty crop edge case
        ], dtype=np.float32)
        scores = np.array([0.85, 0.42, 0.15], dtype=np.float32)

        ref = _reference_point_features(points, boxes, scores)
        got = ref_mod.point_features(points, boxes, scores)
        self.assertEqual(got.shape, (3, ref_mod.POINT_FEATURE_COUNT))
        self.assertTrue(np.allclose(got, ref, atol=1e-5))

    def test_point_features_empty_boxes(self):
        points = np.zeros((10, 4), dtype=np.float32)
        got = ref_mod.point_features(points, np.zeros((0, 7), dtype=np.float32), np.zeros((0,), dtype=np.float32))
        self.assertEqual(got.shape, (0, ref_mod.POINT_FEATURE_COUNT))

    def test_surface_boxes_empty_indices(self):
        calib = load_calibration('000003', ref_mod.DATA)
        row = {'boxes_lidar': np.zeros((0, 7), dtype=np.float32), 'location': np.zeros((0, 3), dtype=np.float64)}
        got = ref_mod.surface_boxes(row, np.zeros((0,), dtype=np.int64), np.zeros((0, 4)), calib, np.zeros((0, 4), dtype=np.float32), (1.0, 0.18, 1.0))
        self.assertEqual(got.shape, (0, 7))


if __name__ == '__main__':
    unittest.main()
