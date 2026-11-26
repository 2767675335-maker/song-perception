"""Detection completeness must not erase foreground or supervise unknown pixels."""
import sys
import unittest
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT/'tools'))
sys.path.insert(0, str(ROOT))
from prepare_arrow_detection_review import reviewed_detection_mask
from src.models.sparse_arrow_yolo import KnownBackgroundBCE, background_anchors


class DetectionReviewTests(unittest.TestCase):
    def test_unassigned_duplicate_is_penalized_assigned_target_kept_unknown_ignored(self):
        # A 16x16 known target covers two 8x8 cells on each side. One
        # gets assigned; the others must not remain unconstrained duplicates.
        background = np.full((32, 32), 255, np.uint8)
        before = background.copy()
        reviewed = reviewed_detection_mask(background, [[.5, .5, .5, .5]], (0, 32))
        np.testing.assert_array_equal(background, before)
        expected = np.full((32, 32), 255, np.uint8)
        expected[8:24, 8:24] = 0
        np.testing.assert_array_equal(reviewed, expected)
        criterion = KnownBackgroundBCE()
        criterion.known_background = background_anchors(torch.from_numpy(reviewed == 0)[None], [(4, 4)])
        logits = torch.zeros((1, 16, 1), requires_grad=True)
        targets = torch.zeros_like(logits)
        targets[0, 5, 0] = .8
        criterion(logits, targets).sum().backward()
        self.assertLess(float(logits.grad[0, 5, 0]), 0)  # assigned foreground
        self.assertGreater(float(logits.grad[0, 6, 0]), 0)  # unassigned within known box
        self.assertEqual(float(logits.grad[0, 0, 0]), 0)  # unknown outside box

    def test_review_is_conservative_and_retains_existing_background(self):
        background = np.full((32, 32), 255, np.uint8)
        background[4:8, :8] = 0
        result = reviewed_detection_mask(background, [[.5, .5, .45, .45]], (4, 28))
        self.assertTrue((result[:4] == 255).all())
        self.assertTrue((result[28:] == 255).all())
        self.assertTrue((result[background == 0] == 0).all())
        self.assertEqual(result[8, 16], 255)  # outside fractional box
        self.assertEqual(result[9, 16], 0)  # full footprint inside box

    def test_padding_nonfinite_and_invalid_boxes_rejected(self):
        background = np.full((32, 32), 255, np.uint8)
        for box in [[.5, .1, .5, .3], [.5, .5, float('nan'), .2], [.5, .5, -1, .2]]:
            with self.assertRaises(ValueError):
                reviewed_detection_mask(background, [box], (4, 28))


if __name__ == '__main__':
    unittest.main()
