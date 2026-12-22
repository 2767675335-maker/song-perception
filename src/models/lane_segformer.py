"""Offline SegFormer-B2 (512x960) visible lane-marking detector for Song."""
from __future__ import annotations

import os
import re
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
DEFAULT_B4_CONFIG_CANDIDATES = (
    Path('/mnt/c/Users/27676/AI/hf_cache/segformer-b4-config'),
    Path(r'C:\Users\27676\AI\hf_cache\segformer-b4-config'),
)
DEFAULT_B4_WEIGHTS_CANDIDATES = (
    _REPO_ROOT / 'outputs/road_training/segformer_b4_lanes_v1/segformer_b4_lanes_best.pth',
    _REPO_ROOT / 'outputs/road_training/segformer_b4_lanes_v1/best.pth',
)
DEFAULT_B5_CONFIG_CANDIDATES = (
    Path('/mnt/c/Users/27676/AI/hf_cache/segformer-b5-config'),
    Path(r'C:\Users\27676\AI\hf_cache\segformer-b5-config'),
)
DEFAULT_B5_WEIGHTS_CANDIDATES = (
    _REPO_ROOT / 'outputs/road_training/segformer_b5_lanes_v1/segformer_b5_lanes_best.pth',
    _REPO_ROOT / 'outputs/road_training/segformer_b5_lanes_v1/best.pth',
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


def resolve_default_b4_config_dir(config_dir: str | Path | None = None) -> Path:
    if config_dir is not None:
        return Path(config_dir)
    env = os.environ.get('SEGFORMER_B4_CONFIG_DIR')
    if env:
        return Path(env)
    for cand in DEFAULT_B4_CONFIG_CANDIDATES:
        if (cand / 'config.json').is_file():
            return cand
    return DEFAULT_B4_CONFIG_CANDIDATES[0]


def resolve_default_b4_weights_path(weights_path: str | Path | None = None) -> Path:
    if weights_path is not None:
        return Path(weights_path)
    env = os.environ.get('SEGFORMER_B4_WEIGHTS')
    if env:
        return Path(env)
    for cand in DEFAULT_B4_WEIGHTS_CANDIDATES:
        if cand.is_file():
            return cand
    return DEFAULT_B4_WEIGHTS_CANDIDATES[0]


def resolve_default_b5_config_dir(config_dir: str | Path | None = None) -> Path:
    if config_dir is not None:
        return Path(config_dir)
    env = os.environ.get('SEGFORMER_B5_CONFIG_DIR')
    if env:
        return Path(env)
    for cand in DEFAULT_B5_CONFIG_CANDIDATES:
        if (cand / 'config.json').is_file():
            return cand
    return DEFAULT_B5_CONFIG_CANDIDATES[0]


def resolve_default_b5_weights_path(weights_path: str | Path | None = None) -> Path:
    if weights_path is not None:
        return Path(weights_path)
    env = os.environ.get('SEGFORMER_B5_WEIGHTS')
    if env:
        return Path(env)
    for cand in DEFAULT_B5_WEIGHTS_CANDIDATES:
        if cand.is_file():
            return cand
    return DEFAULT_B5_WEIGHTS_CANDIDATES[0]


def _remap_segformer_v5_to_v4(state_dict: dict) -> dict:
    """Remap transformers 5.x SegFormer keys to transformers 4.46.x keys."""
    if not any(k.startswith('segformer.stages.') for k in state_dict):
        return state_dict
    replacements = (
        ('layernorm_before.', 'layer_norm_1.'),
        ('layernorm_after.', 'layer_norm_2.'),
        ('attention.q_proj.', 'attention.self.query.'),
        ('attention.k_proj.', 'attention.self.key.'),
        ('attention.v_proj.', 'attention.self.value.'),
        ('attention.o_proj.', 'attention.output.dense.'),
        ('attention.sequence_reduction.sequence_reduction.', 'attention.self.sr.'),
        ('attention.sequence_reduction.layer_norm.', 'attention.self.layer_norm.'),
        ('mlp.fc1.', 'mlp.dense1.'),
        ('mlp.fc2.', 'mlp.dense2.'),
    )
    out = {}
    for k, v in state_dict.items():
        m = re.match(r'^segformer\.stages\.(\d+)\.patch_embeddings\.(.+)$', k)
        if m:
            out[f'segformer.encoder.patch_embeddings.{m.group(1)}.{m.group(2)}'] = v
            continue
        m = re.match(r'^segformer\.stages\.(\d+)\.layer_norm\.(.+)$', k)
        if m:
            out[f'segformer.encoder.layer_norm.{m.group(1)}.{m.group(2)}'] = v
            continue
        m = re.match(r'^segformer\.stages\.(\d+)\.blocks\.(\d+)\.(.+)$', k)
        if m:
            rest = m.group(3)
            for old, new in replacements:
                if rest.startswith(old):
                    rest = new + rest[len(old):]
                    break
            out[f'segformer.encoder.block.{m.group(1)}.{m.group(2)}.{rest}'] = v
            continue
        m = re.match(r'^decode_head\.linear_projections\.(\d+)\.(.+)$', k)
        if m:
            out[f'decode_head.linear_c.{m.group(1)}.{m.group(2)}'] = v
            continue
        out[k] = v
    return out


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
        state_dict = _remap_segformer_v5_to_v4(state_dict)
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


def _resample_polyline(pts: list[list[float]] | np.ndarray, step: float = 2.0) -> np.ndarray:
    arr = np.asarray(pts, dtype=np.float64)
    if len(arr) < 2:
        return arr
    dists = np.r_[0.0, np.linalg.norm(np.diff(arr, axis=0), axis=1).cumsum()]
    if dists[-1] < step:
        return arr
    offs = np.arange(0.0, dists[-1] + 0.01, step)
    return np.column_stack([np.interp(offs, dists, arr[:, 0]), np.interp(offs, dists, arr[:, 1])])


def veto_lines_with_prob_map(
    lines: list[dict],
    seg_prob: np.ndarray,
    *,
    veto_thr: float = 0.20,
    ksize: int = 7,
    img_size: tuple[int, int] | None = None,
) -> list[dict]:
    """Filter candidate lane polylines using dilated SegFormer-B2 probability support."""
    if not lines:
        return []
    prob_h, prob_w = seg_prob.shape[:2]
    kernel = np.ones((int(ksize), int(ksize)), np.uint8)
    dilated = cv2.dilate(seg_prob.astype(np.float32), kernel)
    sx, sy = 1.0, 1.0
    if img_size is not None:
        img_w, img_h = float(img_size[0]), float(img_size[1])
        if img_w > 0 and img_h > 0:
            sx = prob_w / img_w
            sy = prob_h / img_h

    kept = []
    for item in lines:
        pts = item['points'] if isinstance(item, dict) else item
        arr = _resample_polyline(pts, step=2.0)
        if len(arr) == 0:
            continue
        xs = np.clip(np.rint(arr[:, 0] * sx).astype(np.int32), 0, prob_w - 1)
        ys = np.clip(np.rint(arr[:, 1] * sy).astype(np.int32), 0, prob_h - 1)
        support = float(dilated[ys, xs].mean())
        if support >= float(veto_thr):
            if isinstance(item, dict):
                out_item = dict(item)
                out_item['seg_support'] = round(support, 4)
                kept.append(out_item)
            else:
                kept.append(item)
    return kept


def split_and_veto_lines_with_prob_map(
    lines: list[dict],
    seg_prob: np.ndarray,
    *,
    split_thr: float = 0.25,
    max_gap: int = 16,
    veto_thr: float = 0.20,
    min_length: float = 16.0,
    ksize: int = 7,
    img_size: tuple[int, int] | None = None,
) -> list[dict]:
    """Split candidate polylines at SegFormer-B2 probability valleys and veto unsupported segments."""
    if not lines:
        return []
    prob_h, prob_w = seg_prob.shape[:2]
    kernel = np.ones((int(ksize), int(ksize)), np.uint8)
    dilated = cv2.dilate(seg_prob.astype(np.float32), kernel)
    sx, sy = 1.0, 1.0
    if img_size is not None:
        img_w, img_h = float(img_size[0]), float(img_size[1])
        if img_w > 0 and img_h > 0:
            sx = prob_w / img_w
            sy = prob_h / img_h

    kept = []
    for item in lines:
        pts_raw = item['points'] if isinstance(item, dict) else item
        arr_in = np.asarray(pts_raw, dtype=np.float64)
        if len(arr_in) < 2:
            continue
        pts_p = np.column_stack([arr_in[:, 0] * sx, arr_in[:, 1] * sy])
        points = _resample_polyline(pts_p, step=2.0)
        if len(points) < 2:
            continue
        total_len = float(np.linalg.norm(np.diff(points, axis=0), axis=1).sum())
        if total_len < float(min_length):
            continue

        px = np.clip(np.rint(points[:, 0]).astype(np.int32), 0, prob_w - 1)
        py = np.clip(np.rint(points[:, 1]).astype(np.int32), 0, prob_h - 1)
        vals = dilated[py, px]
        hits = np.flatnonzero(vals >= float(split_thr))
        if len(hits) == 0:
            continue
        runs = np.split(hits, np.flatnonzero(np.diff(hits) > int(max_gap)) + 1)
        for run in runs:
            if len(run) < 5 or (run[-1] - run[0]) < 8:
                continue
            seg_pts = points[run[0]:run[-1] + 1]
            seg_len = float(np.linalg.norm(np.diff(seg_pts, axis=0), axis=1).sum())
            if seg_len < float(min_length):
                continue
            support = float(vals[run[0]:run[-1] + 1].mean())
            if support < float(veto_thr):
                continue
            out_pts = [[round(float(x / sx), 2), round(float(y / sy), 2)] for x, y in seg_pts]
            if isinstance(item, dict):
                out_item = dict(item)
                out_item['points'] = out_pts
                out_item['seg_support'] = round(support, 4)
                kept.append(out_item)
            else:
                kept.append(out_pts)
    return kept


def merge_non_overlapping_rescue_lines(
    base_lines: list[dict],
    rescue_lines: list[dict],
    *,
    min_score: float = 0.85,
    max_overlap: float = 0.30,
    tol_px: float = 10.0,
    img_size: tuple[int, int] = WORKING_SIZE,
) -> list[dict]:
    """Append high-confidence rescue lines that do not overlap existing base lines."""
    if not rescue_lines:
        return list(base_lines)
    w, h = int(img_size[0]), int(img_size[1])
    ov_mask = np.zeros((h, w), dtype=np.uint8)
    thickness = max(1, int(round(2.0 * float(tol_px) + 1.0)))
    for item in base_lines:
        pts = item['points'] if isinstance(item, dict) else item
        arr = np.rint(np.asarray(pts, dtype=np.float64)).astype(np.int32)
        if len(arr) >= 2:
            cv2.polylines(ov_mask, [arr], False, 1, thickness)

    merged = list(base_lines)
    for item in rescue_lines:
        score = float(item.get('score', 0.0)) if isinstance(item, dict) else 1.0
        if score < float(min_score):
            continue
        pts = item['points'] if isinstance(item, dict) else item
        arr = _resample_polyline(pts, step=2.0)
        if len(arr) == 0:
            continue
        xs = np.clip(np.rint(arr[:, 0]).astype(np.int32), 0, w - 1)
        ys = np.clip(np.rint(arr[:, 1]).astype(np.int32), 0, h - 1)
        if float(ov_mask[ys, xs].mean()) < float(max_overlap):
            if isinstance(item, dict):
                out_item = dict(item)
                out_item['source'] = 'segformer_b4_rescue'
                merged.append(out_item)
            else:
                merged.append(item)
    return merged
