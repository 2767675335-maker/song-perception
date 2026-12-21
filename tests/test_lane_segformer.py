"""Offline unit tests for SegFormerLaneDetector."""
from __future__ import annotations

import os
import sys
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.models.lane_segformer import (
    IMG_H,
    IMG_W,
    SegFormerLaneDetector,
    resolve_default_config_dir,
)


def _build_tiny_segformer_ckpt(path: Path, config_dir: Path) -> None:
    from transformers import SegformerConfig, SegformerForSemanticSegmentation

    cfg = SegformerConfig.from_pretrained(str(config_dir), local_files_only=True)
    cfg.num_labels = 1
    cfg.id2label = {0: 'lane'}
    cfg.label2id = {'lane': 0}
    model = SegformerForSemanticSegmentation(cfg)
    torch.save({'state_dict': model.state_dict(), 'epoch': 1}, path)


def test_offline_config_and_shape(monkeypatch):
    monkeypatch.setenv('HF_HUB_OFFLINE', '1')
    from transformers import SegformerConfig, SegformerForSemanticSegmentation

    cfg_dir = resolve_default_config_dir()
    assert (cfg_dir / 'config.json').is_file(), f'Missing offline config in {cfg_dir}'
    cfg = SegformerConfig.from_pretrained(str(cfg_dir), local_files_only=True)
    cfg.num_labels = 1
    model = SegformerForSemanticSegmentation(cfg)
    model.eval()
    with torch.no_grad():
        logits = model(pixel_values=torch.zeros((1, 3, IMG_H, IMG_W), dtype=torch.float32)).logits
    assert tuple(logits.shape) == (1, 1, IMG_H // 4, IMG_W // 4)


def test_detector_save_load_and_detect_schema(tmp_path: Path, monkeypatch):
    monkeypatch.setenv('HF_HUB_OFFLINE', '1')
    cfg_dir = resolve_default_config_dir()
    ckpt = tmp_path / 'segformer_synth.pth'
    _build_tiny_segformer_ckpt(ckpt, cfg_dir)

    det = SegFormerLaneDetector(weights_path=ckpt, config_dir=cfg_dir, device='cpu', use_fp16=False)
    img = np.zeros((375, 1242, 3), dtype=np.uint8)
    prob = det.infer_prob(img)
    assert prob.shape == (540, 960)
    assert prob.dtype == np.float32
    assert float(prob.min()) >= 0.0 and float(prob.max()) <= 1.0

    out = det.detect(img, prob_thr=0.50)
    assert out['backend'] == 'segformer_b2_lanes'
    assert out['working_size'] == [960, 540]
    assert isinstance(out['lines'], list)


def test_decode_integration_with_synthetic_prob(tmp_path: Path, monkeypatch):
    import cv2

    monkeypatch.setenv('HF_HUB_OFFLINE', '1')
    cfg_dir = resolve_default_config_dir()
    ckpt = tmp_path / 'segformer_synth.pth'
    _build_tiny_segformer_ckpt(ckpt, cfg_dir)

    det = SegFormerLaneDetector(weights_path=ckpt, config_dir=cfg_dir, device='cpu', use_fp16=False)
    prob = np.zeros((540, 960), dtype=np.float32)
    cv2.line(prob, (260, 520), (420, 260), 0.92, thickness=6)
    cv2.line(prob, (700, 520), (540, 260), 0.92, thickness=6)
    monkeypatch.setattr(det, 'infer_prob', lambda bgr_img, out_size=(960, 540): prob)

    kitti_img = np.zeros((375, 1242, 3), dtype=np.uint8)
    out = det.detect(kitti_img, prob_thr=0.50)
    assert len(out['lines']) == 2
    for ln in out['lines']:
        assert ln['source'] == 'segformer_b2_512x960'
        xs = [p[0] for p in ln['points']]
        ys = [p[1] for p in ln['points']]
        assert max(xs) <= 1242.0 and min(xs) >= 0.0
        assert max(ys) <= 375.0 and min(ys) >= 0.0


if __name__ == '__main__':
    import tempfile

    class _EnvPatch:
        def __init__(self):
            self._env = []
            self._attrs = []

        def setenv(self, k, v):
            self._env.append((k, os.environ.get(k)))
            os.environ[k] = v

        def setattr(self, obj, name, val):
            self._attrs.append((obj, name, getattr(obj, name)))
            setattr(obj, name, val)

        def undo(self):
            for obj, name, val in reversed(self._attrs):
                setattr(obj, name, val)
            for k, old in reversed(self._env):
                if old is None:
                    os.environ.pop(k, None)
                else:
                    os.environ[k] = old

    with tempfile.TemporaryDirectory() as td:
        mp = _EnvPatch()
        try:
            test_offline_config_and_shape(mp)
            test_detector_save_load_and_detect_schema(Path(td), mp)
            test_decode_integration_with_synthetic_prob(Path(td), mp)
        finally:
            mp.undo()
    print('ALL 3 test_lane_segformer tests PASSED')

