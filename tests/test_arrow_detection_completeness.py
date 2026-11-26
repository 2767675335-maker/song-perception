"""Ensure reviewed target surroundings can supervise coarse YOLO detections."""
from pathlib import Path
import sys
import unittest

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]/'tools'))
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from prepare_arrow_detection_completeness import complete_detection_regions
from src.models.sparse_arrow_yolo import KnownBackgroundBCE, background_anchors


class DetectionCompletenessTests(unittest.TestCase):
    def test_reviewed_coarse_cell_is_supervised_while_uncertain_road_stays_ignored(self):
        mask = complete_detection_regions([[415, 250, 520, 302]])
        eligible = background_anchors(torch.from_numpy(mask == 0)[None], [(20, 20)])[0].reshape(20, 20)
        # This coarse region was hidden by the previous wide uncertainty box.
        self.assertTrue(bool(eligible[10, 7]))
        self.assertFalse(bool(eligible[10, 9]))
        self.assertTrue((mask[:140] == 255).all())
        self.assertTrue((mask[500:] == 255).all())

    def test_reviewed_arrow_region_preserves_positive_and_penalizes_unassigned_duplicate(self):
        criterion = KnownBackgroundBCE()
        criterion.known_background = torch.tensor([[True, True, False]])
        logits = torch.zeros((1, 3, 1), requires_grad=True)
        targets = torch.tensor([[[.8], [0.], [0.]]])
        criterion(logits, targets).sum().backward()
        self.assertLess(float(logits.grad[0, 0, 0]), 0)
        self.assertGreater(float(logits.grad[0, 1, 0]), 0)
        self.assertEqual(float(logits.grad[0, 2, 0]), 0)

    def test_uncertain_pixel_footprint_does_not_become_a_negative_cell(self):
        encoded = complete_detection_regions([[100, 300, 101, 301]])
        self.assertTrue(np.isin(encoded, [0, 255]).all())
        # A single uncertain native pixel protects its entire model footprint.
        self.assertTrue((encoded[340:342, 66:68] == 255).all())


if __name__ == '__main__':
    unittest.main()
