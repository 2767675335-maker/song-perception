"""Equivalence tests for Step 1 eval-val optimizations (Numba overlaps and calibration cache)."""
import sys
import unittest
from pathlib import Path

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
TOOLS = ROOT / 'tools'
for p in (str(ROOT), str(TOOLS)):
    if p not in sys.path:
        sys.path.insert(0, p)

import analyze_vehicle_results as avr  # noqa: E402
import visualize_predictions as vis  # noqa: E402


def _reference_overlaps_cv2(dt, gt, metric=2):
    result = np.zeros((len(dt['name']), len(gt['name'])))

    def polygon(b):
        h, w, l, x, y, z, ry = b
        if min(h, w, l) <= 0:
            return None
        return vis.corners({'h': h, 'w': w, 'l': l, 'center': np.array([x, y, z]), 'ry': ry})[:4][:, [0, 2]].astype(np.float32)

    gs = [polygon(b) for b in gt['boxes']]
    for i, d in enumerate(dt['boxes']):
        dp = polygon(d)
        if dp is None:
            continue
        for j, g in enumerate(gt['boxes']):
            if gs[j] is None:
                continue
            if np.any(dp.max(0) < gs[j].min(0)) or np.any(gs[j].max(0) < dp.min(0)):
                continue
            area, _ = cv2.intersectConvexConvex(dp, gs[j])
            intersection = max(0.0, float(area))
            if metric == 2:
                height = max(0.0, min(d[4], g[4]) - max(d[4] - d[0], g[4] - g[0]))
                intersection *= height
                union = np.prod(d[:3]) + np.prod(g[:3]) - intersection
            else:
                union = d[1] * d[2] + g[1] * g[2] - intersection
            result[i, j] = intersection / union if union > 0 else 0.0
    return result


class TestEvalValEquivalence(unittest.TestCase):
    def test_overlaps_3d_and_bev_match_cv2_reference(self):
        rng = np.random.default_rng(666)
        dt_boxes = np.array([
            [1.70, 0.65, 0.85, 1.2, 1.65, 12.4, 0.35],
            [1.55, 1.60, 3.90, -4.0, 1.70, 20.0, -1.10],
            [0.0, 0.50, 0.50, 0.0, 1.0, 10.0, 0.0],
            [1.65, 0.60, 0.75, 1.35, 1.60, 12.5, 0.42],
        ], dtype=np.float64)
        gt_boxes = np.array([
            [1.72, 0.62, 0.80, 1.25, 1.66, 12.45, 0.30],
            [1.50, 1.65, 4.00, -3.9, 1.72, 20.1, -1.05],
            [1.80, 0.70, 0.90, 50.0, 1.60, 50.0, rng.uniform(-np.pi, np.pi)],
        ], dtype=np.float64)
        dt = {'name': np.array(['Pedestrian', 'Car', 'Pedestrian', 'Pedestrian']), 'boxes': dt_boxes}
        gt = {'name': np.array(['Pedestrian', 'Car', 'Pedestrian']), 'boxes': gt_boxes}

        for metric in (1, 2):
            ref = _reference_overlaps_cv2(dt, gt, metric=metric)
            got = avr.overlaps(dt, gt, metric=metric)
            self.assertEqual(got.shape, ref.shape)
            self.assertLess(np.max(np.abs(got - ref)), 1e-4)

    def test_overlaps_empty_inputs(self):
        empty = {'name': np.array([]), 'boxes': np.zeros((0, 7), dtype=np.float64)}
        non_empty = {'name': np.array(['Pedestrian']), 'boxes': np.array([[1.7, 0.6, 0.8, 1.0, 1.6, 10.0, 0.0]])}
        self.assertEqual(avr.overlaps(empty, non_empty, 2).shape, (0, 1))
        self.assertEqual(avr.overlaps(non_empty, empty, 2).shape, (1, 0))

    def test_calibration_cache_and_projection_shapes(self):
        calib1 = avr.load_calibration('000003', ROOT / 'data/processed/kitti_three_class_seed666')
        calib2 = avr.load_calibration('000003', ROOT / 'data/processed/kitti_three_class_seed666')
        self.assertIs(calib1, calib2)
        lidar_boxes = np.array([[12.0, -1.2, -0.8, 0.8, 0.6, 1.7, 0.2]], dtype=np.float32)
        cam = avr.boxes3d_lidar_to_kitti_camera(lidar_boxes, calib1)
        self.assertEqual(cam.shape, (1, 7))
        img_boxes = avr.boxes3d_kitti_camera_to_imageboxes(cam, calib1, (375, 1242))
        self.assertEqual(img_boxes.shape, (1, 4))
        self.assertTrue(np.all(np.isfinite(img_boxes)))


if __name__ == '__main__':
    unittest.main()
