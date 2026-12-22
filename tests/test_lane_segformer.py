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
    resolve_default_b4_config_dir,
    resolve_default_b5_config_dir,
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


def test_veto_lines_with_prob_map_filters_and_scales():
    import cv2
    from src.models.lane_segformer import veto_lines_with_prob_map

    prob = np.zeros((540, 960), dtype=np.float32)
    cv2.line(prob, (300, 520), (420, 300), 0.85, thickness=4)
    # Two lines expressed in KITTI 1242x375 coordinates: one aligned, one far off
    sx, sy = 1242.0 / 960.0, 375.0 / 540.0
    lines = [
        {'points': [[300.0 * sx, 520.0 * sy], [420.0 * sx, 300.0 * sy]], 'score': 0.8, 'source': 'm2f'},
        {'points': [[800.0 * sx, 520.0 * sy], [820.0 * sx, 300.0 * sy]], 'score': 0.8, 'source': 'm2f'},
    ]
    kept = veto_lines_with_prob_map(lines, prob, veto_thr=0.20, ksize=7, img_size=(1242, 375))
    assert len(kept) == 1
    assert kept[0]['seg_support'] >= 0.20
    assert kept[0]['points'][0][0] < 500.0


def test_split_and_veto_lines_with_prob_map_splits_valley_and_vetoes():
    import cv2
    from src.models.lane_segformer import split_and_veto_lines_with_prob_map

    prob = np.zeros((540, 960), dtype=np.float32)
    # Two dashes separated by a wide valley (> 16 samples * 2px = 32px)
    cv2.line(prob, (300, 520), (300, 440), 0.90, thickness=4)
    cv2.line(prob, (300, 360), (300, 280), 0.90, thickness=4)
    lines = [
        {'points': [[300.0, 520.0], [300.0, 280.0]], 'score': 0.85, 'source': 'm2f'},
        {'points': [[750.0, 520.0], [750.0, 280.0]], 'score': 0.80, 'source': 'm2f'},
    ]
    kept = split_and_veto_lines_with_prob_map(lines, prob, split_thr=0.25, max_gap=16, veto_thr=0.20, ksize=7, img_size=(960, 540))
    assert len(kept) == 2, f'Expected 2 split dashes and 0 FP line, got {len(kept)}'
    assert all(k['seg_support'] >= 0.20 for k in kept)


def test_merge_non_overlapping_rescue_lines():
    from src.models.lane_segformer import merge_non_overlapping_rescue_lines

    base = [{'points': [[200.0, 500.0], [220.0, 350.0]], 'score': 0.85, 'source': 'm2f'}]
    rescue = [
        # Overlaps base -> skip
        {'points': [[204.0, 500.0], [224.0, 350.0]], 'score': 0.95, 'source': 'b4'},
        # Non-overlapping, high score -> keep
        {'points': [[680.0, 500.0], [640.0, 350.0]], 'score': 0.90, 'source': 'b4'},
        # Non-overlapping, below threshold -> skip
        {'points': [[820.0, 500.0], [800.0, 350.0]], 'score': 0.70, 'source': 'b4'},
    ]
    merged = merge_non_overlapping_rescue_lines(base, rescue, min_score=0.85, max_overlap=0.30, tol_px=10.0)
    assert len(merged) == 2
    assert merged[1]['source'] == 'segformer_b4_rescue'
    assert merged[1]['points'][0][0] == 680.0


def test_b4_b5_offline_configs_resolve(monkeypatch):
    monkeypatch.setenv('HF_HUB_OFFLINE', '1')
    from transformers import SegformerConfig

    b4_dir = resolve_default_b4_config_dir()
    b5_dir = resolve_default_b5_config_dir()
    assert (b4_dir / 'config.json').is_file(), f'Missing offline B4 config in {b4_dir}'
    assert (b5_dir / 'config.json').is_file(), f'Missing offline B5 config in {b5_dir}'

    b4_cfg = SegformerConfig.from_pretrained(str(b4_dir), local_files_only=True)
    b5_cfg = SegformerConfig.from_pretrained(str(b5_dir), local_files_only=True)
    assert list(b4_cfg.hidden_sizes) == [64, 128, 320, 512]
    assert list(b5_cfg.hidden_sizes) == [64, 128, 320, 512]
    assert list(b4_cfg.depths) == [3, 8, 27, 3]
    assert list(b5_cfg.depths) == [3, 6, 40, 3]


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
            test_veto_lines_with_prob_map_filters_and_scales()
            test_split_and_veto_lines_with_prob_map_splits_valley_and_vetoes()
            test_merge_non_overlapping_rescue_lines()
            test_b4_b5_offline_configs_resolve(mp)
        finally:
            mp.undo()
    print('ALL 7 test_lane_segformer tests PASSED')

