"""Unit tests for SegFormer-B2 visible-lane trainer."""
import sys
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from tools.train_segformer_lanes import (
    VisibleLaneSegDataset,
    build_three_state_mask,
    load_tusimple_dataset,
    masked_bce_dice_loss,
)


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


def test_load_tusimple_dataset_and_three_state_mask(tmp_path: Path):
    import cv2
    import json

    img_dir = tmp_path / 'clips' / '0313'
    img_dir.mkdir(parents=True)
    img_p = img_dir / '20.jpg'
    img = np.full((720, 1280, 3), 90, dtype=np.uint8)
    img[400:500, 634:646, :] = 230
    cv2.imwrite(str(img_p), img)

    lbl_p = tmp_path / 'label_data_0313.json'
    row = {
        'raw_file': 'clips/0313/20.jpg',
        'h_samples': [400, 440, 480, 520, 560, 600],
        'lanes': [[640, 640, 640, 640, 640, 640], [-2, -2, -2, 200, 190, 180]],
    }
    lbl_p.write_text(json.dumps(row) + '\n', encoding='utf-8')

    items = load_tusimple_dataset(tmp_path, max_samples=10, seed=666)
    assert len(items) == 1
    assert len(items[0]['polylines']) == 2
    assert len(items[0]['polylines'][1]) == 3

    ds = VisibleLaneSegDataset(items, train=False, thickness=3)
    x, y = ds[0]
    assert tuple(x.shape) == (3, 512, 960)
    assert tuple(y.shape) == (1, 512, 960)
    vals = set(torch.unique(y).tolist())
    assert vals.issubset({-1.0, 0.0, 1.0}) and 1.0 in vals and 0.0 in vals


def test_upernet_convnext_train_step_and_eval_inference():
    import torch.nn.functional as F
    from transformers import ConvNextConfig, UperNetConfig, UperNetForSemanticSegmentation

    cfg = UperNetConfig(
        backbone_config=ConvNextConfig(
            depths=[1, 1, 1, 1],
            hidden_sizes=[16, 32, 64, 128],
            out_features=['stage1', 'stage2', 'stage3', 'stage4'],
        ),
        hidden_size=32,
        num_labels=1,
        use_auxiliary_head=False,
    )
    model = UperNetForSemanticSegmentation(cfg)
    model.train()
    x = torch.randn(2, 3, 512, 960)
    y = torch.zeros(2, 1, 512, 960)
    y[:, :, 300:340, 470:490] = 1.0
    logits = model(pixel_values=x).logits
    logits = F.interpolate(logits, size=(512, 960), mode='bilinear', align_corners=False)
    loss = masked_bce_dice_loss(logits, y)
    assert torch.isfinite(loss), f'Non-finite loss: {loss}'
    loss.backward()
    assert any(p.grad is not None and p.grad.abs().sum().item() > 0 for p in model.backbone.parameters())

    model.eval()
    with torch.no_grad():
        eval_logits = model(pixel_values=torch.zeros(1, 3, 512, 960)).logits
    assert tuple(eval_logits.shape) == (1, 1, 512, 960)


if __name__ == '__main__':
    import tempfile

    test_three_state_mask_separates_visible_and_gap_on_culane_day()
    test_masked_bce_dice_loss_ignores_minus_one()
    test_kitti_pseudo_mask_binary_no_ignore()
    with tempfile.TemporaryDirectory() as td:
        test_load_tusimple_dataset_and_three_state_mask(Path(td))
    test_upernet_convnext_train_step_and_eval_inference()
    print('ALL 5 test_train_segformer_lanes tests PASSED')
