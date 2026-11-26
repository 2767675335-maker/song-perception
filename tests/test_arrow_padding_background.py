"""Catch unsupervised detections originating in synthetic letterbox padding."""
from pathlib import Path
import sys
import unittest

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.models.sparse_arrow_yolo import KnownBackgroundBCE, background_anchors, padding_background


class PaddingBackgroundTests(unittest.TestCase):
    def test_padding_gets_negative_gradient_while_unknown_content_stays_ignored(self):
        known = padding_background(640, [0, 140, 640, 500])
        eligible = background_anchors(known[None], [(80, 80), (40, 40), (20, 20)])
        criterion = KnownBackgroundBCE()
        criterion.known_background = eligible
        logits = torch.zeros((1, 8400, 1), requires_grad=True)
        targets = torch.zeros_like(logits)
        # This stride-32 anchor at (144, 48) produced a large false box.
        padding_index = 8000 + 1*20 + 4
        unknown_content_index = 8000 + 10*20 + 10
        positive_index = unknown_content_index + 1
        targets[0, positive_index, 0] = .8
        criterion(logits, targets).sum().backward()
        self.assertGreater(float(logits.grad[0, padding_index, 0]), 0)
        self.assertEqual(float(logits.grad[0, unknown_content_index, 0]), 0)
        self.assertLess(float(logits.grad[0, positive_index, 0]), 0)

    def test_grid_crossing_unknown_content_is_ignored(self):
        known = padding_background(640, [0, 140, 640, 500])
        eligible = background_anchors(known[None], [(20, 20)])[0].reshape(20, 20)
        self.assertTrue(eligible[:4].all())
        self.assertFalse(eligible[4:16].any())
        self.assertTrue(eligible[16:].all())

    def test_invalid_bounds_are_rejected(self):
        for bounds in [[0, -1, 640, 500], [0, 500, 640, 140], [0, 140, 641, 500], [0, 140.0, 640, 500]]:
            with self.assertRaises(ValueError):
                padding_background(640, bounds)


if __name__ == '__main__':
    unittest.main()
