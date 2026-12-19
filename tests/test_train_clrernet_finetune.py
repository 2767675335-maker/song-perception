"""Unit tests for pure-PyTorch CLRerNet end-to-end fine-tuning pipeline."""
from pathlib import Path
from types import SimpleNamespace
import sys

import torch

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT / 'tools') not in sys.path:
    sys.path.insert(0, str(ROOT / 'tools'))

from run_clrernet_cpu import load_model
from train_clrernet_finetune import (
    encode_lanes_to_target,
    load_trainable_model,
    save_checkpoint,
)


def test_encode_empty_negative_target():
    target = encode_lanes_to_target([])
    assert target.shape == (4, 78)
    assert torch.all(target[:, 0] == 1.0)
    assert torch.all(target[:, 1] == 0.0)


def test_encode_positive_polyline_and_flip():
    poly = [[120.0, 315.0], [210.0, 220.0], [300.0, 120.0], [350.0, 60.0]]
    flipped = [[799.0 - x, y] for x, y in poly]

    t1 = encode_lanes_to_target([poly])
    t2 = encode_lanes_to_target([flipped])

    assert t1[0, 0] == 0.0 and t1[0, 1] == 1.0
    assert t2[0, 0] == 0.0 and t2[0, 1] == 1.0
    assert t1[0, 5] == t2[0, 5]  # same lane length
    assert abs(float(t1[0, 3] + t2[0, 3]) - 799.0) < 2.0  # flipped start_x


def test_trainable_forward_backward_and_reload(tmp_path: Path):
    model = load_trainable_model(device='cpu')
    model.train()
    imgs = torch.rand(2, 3, 320, 800)
    pos_target = encode_lanes_to_target([[[150.0, 318.0], [260.0, 200.0], [360.0, 80.0]]])
    neg_target = encode_lanes_to_target([])
    metas = [
        SimpleNamespace(lanes=pos_target, img_shape=(320, 800, 3)),
        SimpleNamespace(lanes=neg_target, img_shape=(320, 800, 3)),
    ]

    feats = model.neck(model.backbone(imgs))
    loss_dict = model.bbox_head.loss(feats, metas)
    assert set(('loss_cls', 'loss_reg_xytl', 'loss_iou')).issubset(loss_dict.keys())
    total_loss = sum(loss_dict.values())
    assert torch.isfinite(total_loss)
    total_loss.backward()

    bb_grad = sum(p.grad.abs().sum().item() for p in model.backbone.parameters() if p.grad is not None)
    nk_grad = sum(p.grad.abs().sum().item() for p in model.neck.parameters() if p.grad is not None)
    hd_grad = sum(p.grad.abs().sum().item() for p in model.bbox_head.parameters() if p.grad is not None)
    assert bb_grad > 0.0, 'Backbone must receive gradients (unfrozen)'
    assert nk_grad > 0.0, 'Neck must receive gradients'
    assert hd_grad > 0.0, 'Head must receive gradients'

    ckpt = tmp_path / 'clrernet_test.pth'
    save_checkpoint(model, ckpt, epoch=1, metrics={'loss_total': float(total_loss.item())})
    reloaded, n_keys = load_model(weights=ckpt)
    assert n_keys > 100
    assert not reloaded.training
