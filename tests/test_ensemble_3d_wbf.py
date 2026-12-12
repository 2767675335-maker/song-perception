import math
import sys
import unittest
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
TOOLS_DIR = ROOT / 'tools'
if str(TOOLS_DIR) not in sys.path:
    sys.path.insert(0, str(TOOLS_DIR))

from ensemble_3d_wbf import (
    align_and_average_yaw,
    parse_args,
    rotated_bev_iou_lidar,
    wbf_class_boxes,
)


class Ensemble3DWbfTests(unittest.TestCase):
    def test_yaw_pi_hemisphere_alignment_avoids_90deg_cancel(self):
        yaws = np.array([0.05, math.pi - 0.05], dtype=np.float64)
        weights = np.array([0.6, 0.4], dtype=np.float64)
        mean_yaw = align_and_average_yaw(yaws, weights, ref_yaw=0.05)
        self.assertLess(abs(mean_yaw), 0.15)

    def test_rotated_bev_iou_axis_aligned_exact(self):
        a = np.array([[10.0, 2.0, 0.0, 4.0, 2.0, 1.5, 0.0]], dtype=np.float32)
        b = np.array([[11.0, 2.0, 0.0, 4.0, 2.0, 1.5, 0.0]], dtype=np.float32)
        iou = float(rotated_bev_iou_lidar(a, b)[0, 0])
        self.assertAlmostEqual(iou, 3.0 / 5.0, places=5)

    def test_wbf_class_boxes_consensus_and_per_model_cap(self):
        # Model 0 has 1 strong box + duplicate weaker overlapping box; Model 1 agrees closely.
        b0 = np.array([
            [10.0, 0.0, 0.0, 0.8, 0.6, 1.7, 0.1],
            [10.05, 0.02, 0.0, 0.8, 0.6, 1.7, 0.1],
        ], dtype=np.float32)
        s0 = np.array([0.80, 0.40], dtype=np.float32)
        b1 = np.array([
            [10.04, 0.04, 0.0, 0.8, 0.6, 1.7, 0.14],
            [25.0, -4.0, 0.0, 0.8, 0.6, 1.7, 0.0],  # single-model box from model 1
        ], dtype=np.float32)
        s1 = np.array([0.70, 0.60], dtype=np.float32)
        fused_b, fused_s = wbf_class_boxes([b0, b1], [s0, s1], [0.6, 0.4], iou_thresh=0.30)
        self.assertEqual(len(fused_b), 2)
        # Cluster 0 takes max score per model: (0.6*0.80 + 0.4*0.70)/1.0 = 0.76
        self.assertAlmostEqual(float(fused_s[0]), 0.76, places=5)
        # Single-model cluster 1: (0.4*0.60)/1.0 = 0.24
        self.assertAlmostEqual(float(fused_s[1]), 0.24, places=5)

    def test_wbf_skips_zero_weight_model(self):
        b0 = np.array([[10.0, 0.0, 0.0, 4.0, 1.8, 1.5, 0.0]], dtype=np.float32)
        s0 = np.array([0.90], dtype=np.float32)
        b1 = np.array([[25.0, -4.0, 0.0, 4.0, 1.8, 1.5, 0.0]], dtype=np.float32)
        s1 = np.array([0.85], dtype=np.float32)
        fused_b, fused_s = wbf_class_boxes([b0, b1], [s0, s1], [1.0, 0.0], iou_thresh=0.55)
        self.assertEqual(len(fused_b), 1)
        self.assertAlmostEqual(float(fused_s[0]), 0.90, places=5)
        self.assertAlmostEqual(float(fused_b[0, 0]), 10.0, places=5)

    def test_cli_defaults_val_only_no_holdout(self):
        args = parse_args([])
        self.assertNotIn('holdout', str(args.val_cam).lower())
        self.assertNotIn('holdout', str(args.train_cam).lower())
        self.assertNotIn('holdout', str(args.out_dir).lower())


if __name__ == '__main__':
    unittest.main()
