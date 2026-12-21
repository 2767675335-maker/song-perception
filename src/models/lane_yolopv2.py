"""YOLOPv2 (BDD100K) TorchScript lane-line detector wrapper for Song."""
from __future__ import annotations

import os
from pathlib import Path

import cv2
import numpy as np

from src.models.lane_mapillary import decode_lane_segments

DEFAULT_WEIGHT_CANDIDATES = (
    Path('/mnt/c/Users/27676/AI/external/yolopv2/yolopv2.pt'),
    Path(r'C:\Users\27676\AI\external\yolopv2\yolopv2.pt'),
)


def resolve_default_yolopv2_weights(weights: str | Path | None = None) -> Path:
    if weights is not None:
        return Path(weights)
    env = os.environ.get('YOLOPV2_WEIGHTS')
    if env:
        return Path(env)
    for cand in DEFAULT_WEIGHT_CANDIDATES:
        if cand.is_file():
            return cand
    return DEFAULT_WEIGHT_CANDIDATES[0]


def _letterbox(img: np.ndarray, new_shape=(384, 640), stride=32):
    """Resize and pad image while keeping aspect ratio; returns (padded, ratio, (dw, dh))."""
    h, w = img.shape[:2]
    r = min(new_shape[0] / h, new_shape[1] / w)
    new_unpad = (int(round(w * r)), int(round(h * r)))
    dw, dh = new_shape[1] - new_unpad[0], new_shape[0] - new_unpad[1]
    dw /= 2.0
    dh /= 2.0
    if (w, h) != new_unpad:
        img = cv2.resize(img, new_unpad, interpolation=cv2.INTER_LINEAR)
    top, bottom = int(round(dh - 0.1)), int(round(dh + 0.1))
    left, right = int(round(dw - 0.1)), int(round(dw + 0.1))
    padded = cv2.copyMakeBorder(img, top, bottom, left, right, cv2.BORDER_CONSTANT, value=(114, 114, 114))
    return padded, r, (left, top, right, bottom)


class Yolopv2LaneDetector:
    """Offline YOLOPv2 TorchScript lane detector trained on BDD100K (day/night/rain)."""

    def __init__(self, weights: str | Path | None = None, device: str | None = None, img_size=(384, 640)):
        import torch

        self.weights = resolve_default_yolopv2_weights(weights)
        if device is None:
            device = 'cuda' if torch.cuda.is_available() else 'cpu'
        self.device = torch.device(device)
        self.img_size = tuple(img_size)
        self.use_half = self.device.type == 'cuda'
        self.model = torch.jit.load(str(self.weights), map_location=self.device)
        self.model.eval()
        if self.use_half:
            self.model.half()

    def infer_lane_prob(self, bgr_img: np.ndarray) -> np.ndarray:
        """Return lane-line probability map float32 [H, W] in [0, 1] at native bgr_img size."""
        import torch
        import torch.nn.functional as F

        h, w = bgr_img.shape[:2]
        padded, _, (left, top, right, bottom) = _letterbox(bgr_img, new_shape=self.img_size)
        rgb = padded[:, :, ::-1].copy()
        tensor = torch.from_numpy(rgb).permute(2, 0, 1).unsqueeze(0).to(self.device)
        tensor = tensor.half() if self.use_half else tensor.float()
        tensor /= 255.0

        with torch.no_grad():
            _, _, ll = self.model(tensor)
            # Some YOLOPv2 exports output logits, others probabilities; check range safely
            ll_f = ll.float()
            if ll_f.shape[1] == 2:
                prob = torch.softmax(ll_f, dim=1)[:, 1:2]
            else:
                prob = torch.sigmoid(ll_f) if (ll_f.min() < -1e-3 or ll_f.max() > 1.0 + 1e-3) else ll_f
            ph, pw = padded.shape[:2]
            y1, y2 = top, ph - bottom if bottom > 0 else ph
            x1, x2 = left, pw - right if right > 0 else pw
            cropped = prob[:, :, y1:y2, x1:x2]
            resized = F.interpolate(cropped, size=(h, w), mode='bilinear', align_corners=False)[0, 0]
            return resized.clamp(0.0, 1.0).cpu().numpy()

    def detect(self, bgr_img: np.ndarray, threshold: float = 0.50, **decode_kwargs) -> dict:
        prob = self.infer_lane_prob(bgr_img)
        lines = decode_lane_segments(
            prob >= threshold,
            lane_prob=prob,
            image_bgr=bgr_img,
            return_meta=True,
            **decode_kwargs,
        )
        return {
            'lines': lines,
            'backend': 'yolopv2_bdd100k',
            'method': f'YOLOPv2 BDD100K (th={threshold})',
            'weights': str(self.weights),
        }
