"""Offline SegFormer-B2 (512x960) visible lane-marking detector for Song."""
from __future__ import annotations

import os
from pathlib import Path

import cv2
import numpy as np

from src.models.lane_mapillary import decode_lane_segments

IMG_H, IMG_W = 512, 960
WORKING_SIZE = (960, 540)
IMAGENET_MEAN = np.array([0.485, 0.456, 0.406], dtype=np.float32)
IMAGENET_STD = np.array([0.229, 0.224, 0.225], dtype=np.float32)

_REPO_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_CONFIG_CANDIDATES = (
    Path('/mnt/c/Users/27676/AI/hf_cache/segformer-b2-config'),
    Path(r'C:\Users\27676\AI\hf_cache\segformer-b2-config'),
)
DEFAULT_WEIGHTS_CANDIDATES = (
    _REPO_ROOT / 'outputs/road_training/segformer_b2_lanes_v1/segformer_b2_lanes_best.pth',
    _REPO_ROOT / 'outputs/road_training/segformer_b2_lanes_v1/best.pth',
)


def resolve_default_config_dir(config_dir: str | Path | None = None) -> Path:
    if config_dir is not None:
        return Path(config_dir)
    env = os.environ.get('SEGFORMER_LANE_CONFIG_DIR')
    if env:
        return Path(env)
    for cand in DEFAULT_CONFIG_CANDIDATES:
        if (cand / 'config.json').is_file():
            return cand
    return DEFAULT_CONFIG_CANDIDATES[0]


def resolve_default_weights_path(weights_path: str | Path | None = None) -> Path:
    if weights_path is not None:
        return Path(weights_path)
    env = os.environ.get('SEGFORMER_LANE_WEIGHTS')
    if env:
        return Path(env)
    for cand in DEFAULT_WEIGHTS_CANDIDATES:
        if cand.is_file():
            return cand
    return DEFAULT_WEIGHTS_CANDIDATES[0]


class SegFormerLaneDetector:
    """Offline SegFormer-B2 binary lane segmentation detector trained at native 512x960."""

    WORKING_SIZE = WORKING_SIZE

    def __init__(
        self,
        weights_path: str | Path | None = None,
        config_dir: str | Path | None = None,
        device: str | None = None,
        use_fp16: bool = True,
    ):
        import torch
        from transformers import SegformerConfig, SegformerForSemanticSegmentation

        self.config_dir = resolve_default_config_dir(config_dir)
        self.weights_path = resolve_default_weights_path(weights_path)
        if not (self.config_dir / 'config.json').is_file():
            raise FileNotFoundError(f'Missing offline SegFormer config.json in {self.config_dir}')
        if not self.weights_path.is_file():
            raise FileNotFoundError(f'Missing SegFormer weights file: {self.weights_path}')

        if device is None:
            device = 'cuda' if torch.cuda.is_available() else 'cpu'
        self.device = torch.device(device)
        self.use_fp16 = bool(use_fp16)

        cfg = SegformerConfig.from_pretrained(str(self.config_dir), local_files_only=True)
        cfg.num_labels = 1
        cfg.id2label = {0: 'lane'}
        cfg.label2id = {'lane': 0}

        self.model = SegformerForSemanticSegmentation(cfg)
        ckpt = torch.load(str(self.weights_path), map_location='cpu', weights_only=False)
        state_dict = ckpt['state_dict'] if isinstance(ckpt, dict) and 'state_dict' in ckpt else ckpt
        self.model.load_state_dict(state_dict, strict=True)
        self.model.to(self.device)
        self.model.eval()

    def preprocess(self, bgr_img: np.ndarray):
        """Match tools/train_segformer_lanes.py preprocessing pixel-for-pixel."""
        import torch

        resized = cv2.resize(bgr_img, (IMG_W, IMG_H), interpolation=cv2.INTER_LINEAR)
        rgb = cv2.cvtColor(resized, cv2.COLOR_BGR2RGB).astype(np.float32) / 255.0
        rgb = (rgb - IMAGENET_MEAN) / IMAGENET_STD
        return torch.from_numpy(rgb).permute(2, 0, 1).unsqueeze(0).contiguous()

    def infer_prob(self, bgr_img: np.ndarray, out_size: tuple[int, int] = WORKING_SIZE) -> np.ndarray:
        """Return lane probability map [out_h, out_w] float32 in [0, 1]."""
        import torch
        import torch.nn.functional as F

        out_w, out_h = int(out_size[0]), int(out_size[1])
        x = self.preprocess(bgr_img).to(device=self.device, non_blocking=False)
        amp_enabled = self.use_fp16 and self.device.type == 'cuda'
        with torch.no_grad():
            with torch.amp.autocast('cuda', enabled=amp_enabled):
                logits = self.model(pixel_values=x).logits
            logits = F.interpolate(logits.float(), size=(out_h, out_w), mode='bilinear', align_corners=False)
            prob = torch.sigmoid(logits)[0, 0].cpu().numpy().astype(np.float32)
        return prob

    def detect(self, bgr_img: np.ndarray, prob_thr: float = 0.50, **decode_kwargs) -> dict:
        orig_h, orig_w = bgr_img.shape[:2]
        if (orig_w, orig_h) != self.WORKING_SIZE:
            work_img = cv2.resize(bgr_img, self.WORKING_SIZE, interpolation=cv2.INTER_AREA)
            sx = orig_w / float(self.WORKING_SIZE[0])
            sy = orig_h / float(self.WORKING_SIZE[1])
        else:
            work_img = bgr_img
            sx, sy = 1.0, 1.0

        prob = self.infer_prob(work_img, out_size=self.WORKING_SIZE)
        lines = decode_lane_segments(
            prob >= float(prob_thr),
            lane_prob=prob,
            image_bgr=work_img,
            return_meta=True,
            **decode_kwargs,
        )
        for item in lines:
            item['source'] = 'segformer_b2_512x960'
            if sx != 1.0 or sy != 1.0:
                item['points'] = [[round(x * sx, 2), round(y * sy, 2)] for x, y in item['points']]

        return {
            'lines': lines,
            'backend': 'segformer_b2_lanes',
            'method': 'SegFormer-B2 (512x960 visible lane markings)',
            'working_size': list(self.WORKING_SIZE),
            'weights_path': str(self.weights_path),
        }
