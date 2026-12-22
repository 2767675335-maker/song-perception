"""Offline monocular metric depth estimator (Depth Anything V2 Metric Outdoor Small)."""
from __future__ import annotations

import os
from pathlib import Path

import cv2
import numpy as np

DEFAULT_DEPTH_CANDIDATES = (
    Path('/mnt/c/Users/27676/AI/hf_cache/depth-anything-v2-metric-outdoor-small-hf'),
    Path(r'C:\Users\27676\AI\hf_cache\depth-anything-v2-metric-outdoor-small-hf'),
)


def resolve_default_depth_dir(model_dir: str | Path | None = None) -> Path:
    if model_dir is not None:
        return Path(model_dir)
    env = os.environ.get('SONG_METRIC_DEPTH_DIR')
    if env:
        return Path(env)
    for cand in DEFAULT_DEPTH_CANDIDATES:
        if (cand / 'config.json').is_file():
            return cand
    return DEFAULT_DEPTH_CANDIDATES[0]


def sample_box_depth(
    depth_map: np.ndarray,
    bbox_xyxy,
    *,
    min_m: float = 2.0,
    max_m: float = 75.0,
) -> float | None:
    """Return robust median metric depth (meters) from the central patch of a 2D bbox."""
    h, w = depth_map.shape[:2]
    x1, y1, x2, y2 = (float(v) for v in bbox_xyxy)
    bw, bh = max(1.0, x2 - x1), max(1.0, y2 - y1)
    ix1 = max(0, min(w - 1, int(round(x1 + 0.30 * bw))))
    ix2 = max(ix1 + 1, min(w, int(round(x1 + 0.70 * bw))))
    iy1 = max(0, min(h - 1, int(round(y1 + 0.35 * bh))))
    iy2 = max(iy1 + 1, min(h, int(round(y1 + 0.80 * bh))))
    patch = depth_map[iy1:iy2, ix1:ix2]
    if patch.size == 0:
        return None
    valid = patch[np.isfinite(patch) & (patch > 0.2)]
    if valid.size == 0:
        return None
    return float(max(min_m, min(max_m, float(np.median(valid)))))


def sample_point_depth(
    depth_map: np.ndarray,
    u: float,
    v: float,
    *,
    radius: int = 2,
    min_m: float = 2.0,
    max_m: float = 70.0,
) -> float | None:
    """Return local median metric depth (meters) around image pixel (u, v)."""
    h, w = depth_map.shape[:2]
    cx, cy = int(round(u)), int(round(v))
    if not (0 <= cx < w and 0 <= cy < h):
        return None
    patch = depth_map[max(0, cy - radius): min(h, cy + radius + 1), max(0, cx - radius): min(w, cx + radius + 1)]
    valid = patch[np.isfinite(patch) & (patch > 0.2)]
    if valid.size == 0:
        return None
    return float(max(min_m, min(max_m, float(np.median(valid)))))


class MetricDepthEstimator:
    """Lightweight FP16-capable metric depth estimator (~300 MB VRAM on CUDA)."""

    def __init__(self, model_dir: str | Path | None = None, device: str | None = None, use_fp16: bool = True):
        import torch
        from transformers import AutoImageProcessor, AutoModelForDepthEstimation

        self.model_dir = resolve_default_depth_dir(model_dir)
        if not (self.model_dir / 'config.json').is_file():
            raise FileNotFoundError(f'Missing offline metric depth model in {self.model_dir}')
        if device is None or device == 'auto':
            self.device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
        else:
            self.device = torch.device(device)
        self.use_fp16 = bool(use_fp16 and self.device.type == 'cuda')
        self.processor = AutoImageProcessor.from_pretrained(str(self.model_dir), local_files_only=True)
        self.model = AutoModelForDepthEstimation.from_pretrained(str(self.model_dir), local_files_only=True)
        self.model.to(self.device)
        if self.use_fp16:
            self.model.half()
        self.model.eval()

    def to_cpu_fallback(self) -> None:
        import torch

        self.device = torch.device('cpu')
        self.use_fp16 = False
        self.model.float().to(self.device)
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

    def infer_depth_meters(self, frame_bgr: np.ndarray) -> np.ndarray:
        import torch
        import torch.nn.functional as F

        h, w = frame_bgr.shape[:2]
        rgb = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB)
        inputs = self.processor(images=rgb, return_tensors='pt')
        pv = inputs['pixel_values'].to(self.device)
        if self.use_fp16:
            pv = pv.half()
        with torch.no_grad():
            pred = self.model(pixel_values=pv).predicted_depth
        pred_up = F.interpolate(pred.unsqueeze(1).float(), size=(h, w), mode='bicubic', align_corners=False)
        depth = pred_up.squeeze(0).squeeze(0).cpu().numpy().astype(np.float32)
        return np.clip(depth, 0.1, 120.0)
