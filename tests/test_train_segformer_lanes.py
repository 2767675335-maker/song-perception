"""Unit tests for SegFormer-B2 visible-lane trainer."""
import sys
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from tools.train_segformer_lanes import build_three_state_mask, masked_bce_dice_loss


def test_three_state_mask_separates_visible_and_gap_on_culane_day():
    img = np.full((540, 960, 3), 80, dtype=np.uint8)
    # Paint bright white dash on top half only (y=300..360), leave gap on bottom half (y=400..480)
    img[300:360, 476:484, :] = 220
    poly = [[480.0, 300.0], [480.0, 480.0]]
    mask = build_three_state_mask(img, [poly], is_culane=True, thickness=5, paint_contrast_thr=6.0)
    assert (mask[310:350, 480] == 1.0).all(), 'Visible painted dash must be labeled 1'
    assert (mask[420:460, 480] == -1.0).all(), 'Unpainted asphalt gap must be labeled -1 (ignore)'
    assert mask[420, 200] == 0.0, 'Background must be 0'


def test_masked_bce_dice_loss_ignores_minus_one():
    logits = torch.tensor([[[[5.0, -5.0, 100.0]]]], requires_grad=True)
    target = torch.tensor([[[[1.0, 0.0, -1.0]]]])
    loss = masked_bce_dice_loss(logits, target)
    assert torch.isfinite(loss), f'Loss must be finite, got {loss}'
    loss.backward()
    assert logits.grad[0, 0, 0, 2].item() == 0.0, 'Ignore pixel gradient must be exactly 0'


def test_kitti_pseudo_mask_binary_no_ignore():
    img = np.full((540, 960, 3), 80, dtype=np.uint8)
    poly = [[400.0, 500.0], [450.0, 350.0]]
    mask = build_three_state_mask(img, [poly], is_culane=False, thickness=5)
    assert set(np.unique(mask).tolist()) == {0.0, 1.0}


if __name__ == '__main__':
    test_three_state_mask_separates_visible_and_gap_on_culane_day()
    test_masked_bce_dice_loss_ignores_minus_one()
    test_kitti_pseudo_mask_binary_no_ignore()
    print('ALL 3 test_train_segformer_lanes tests PASSED')
