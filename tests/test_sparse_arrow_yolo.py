import sys
import unittest
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.models.sparse_arrow_yolo import KnownBackgroundBCE, background_anchors


class SparseYoloLossTests(unittest.TestCase):
    def test_unknown_anchor_has_zero_gradient_but_assigned_positive_is_kept(self):
        criterion = KnownBackgroundBCE()
        criterion.known_background = torch.tensor([[True, False, False]])
        logits = torch.zeros((1, 3, 1), requires_grad=True)
        targets = torch.tensor([[[0.0], [0.0], [.6]]])
        criterion(logits, targets).sum().backward()
        self.assertGreater(float(logits.grad[0, 0, 0]), 0)
        self.assertEqual(float(logits.grad[0, 1, 0]), 0)
        self.assertLess(float(logits.grad[0, 2, 0]), 0)

    def test_whole_grid_footprint_must_be_known_background(self):
        mask = torch.ones((1, 16, 16), dtype=torch.bool)
        mask[0, 0, 0] = False
        result = background_anchors(mask, [(2, 2), (1, 1)])
        self.assertEqual(result.tolist(), [[False, True, True, True, False]])

    def test_misaligned_grid_or_mask_rejected(self):
        with self.assertRaises(ValueError):
            background_anchors(torch.ones(1, 15, 16, dtype=torch.bool), [(2, 2)])
        loss = KnownBackgroundBCE()
        with self.assertRaises(ValueError):
            loss(torch.zeros(1, 10, 1), torch.zeros(1, 10, 1))


if __name__ == '__main__':
    unittest.main()
