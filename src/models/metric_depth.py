"""Offline monocular & streaming metric depth estimators with pluggable backends."""
from __future__ import annotations

import importlib.util
import os
from pathlib import Path
import sys

import cv2
import numpy as np

SUPPORTED_DEPTH_BACKENDS = ('da2_metric_small', 'mvda_small', 'da3_small', 'da3_metric_large')

DEFAULT_DEPTH_CANDIDATES = (
    Path('/mnt/c/Users/27676/AI/hf_cache/depth-anything-v2-metric-outdoor-small-hf'),
    Path(r'C:\Users\27676\AI\hf_cache\depth-anything-v2-metric-outdoor-small-hf'),
)
DEFAULT_MVDA_ROOT_CANDIDATES = (
    Path('/mnt/c/Users/27676/AI/external/video_depth_anything/Video-Depth-Anything-main'),
    Path(r'C:\Users\27676\AI\external\video_depth_anything\Video-Depth-Anything-main'),
)
DEFAULT_MVDA_WEIGHTS_CANDIDATES = (
    Path('/mnt/c/Users/27676/AI/external/video_depth_anything/metric_video_depth_anything_vits.pth'),
    Path(r'C:\Users\27676\AI\external\video_depth_anything\metric_video_depth_anything_vits.pth'),
)
DEFAULT_DA3_SMALL_CANDIDATES = (
    Path('/mnt/c/Users/27676/AI/hf_cache/da3-small'),
    Path(r'C:\Users\27676\AI\hf_cache\da3-small'),
)
DEFAULT_DA3_METRIC_CANDIDATES = (
    Path('/mnt/c/Users/27676/AI/hf_cache/da3metric-large'),
    Path(r'C:\Users\27676\AI\hf_cache\da3metric-large'),
)


def _first_existing(candidates: tuple[Path, ...], marker: str | None = None) -> Path:
    for cand in candidates:
        target = (cand / marker) if marker else cand
        if target.exists():
            return cand
    return candidates[0]


def resolve_default_depth_dir(model_dir: str | Path | None = None) -> Path:
    if model_dir is not None:
        return Path(model_dir)
    env = os.environ.get('SONG_METRIC_DEPTH_DIR')
    if env:
        return Path(env)
    return _first_existing(DEFAULT_DEPTH_CANDIDATES, marker='config.json')


def resolve_mvda_paths(
    repo_dir: str | Path | None = None,
    weights_path: str | Path | None = None,
) -> tuple[Path, Path]:
    r_env = os.environ.get('SONG_MVDA_REPO_DIR')
    w_env = os.environ.get('SONG_MVDA_WEIGHTS')
    r_path = Path(repo_dir) if repo_dir else (Path(r_env) if r_env else _first_existing(DEFAULT_MVDA_ROOT_CANDIDATES, 'video_depth_anything/video_depth_stream.py'))
    w_path = Path(weights_path) if weights_path else (Path(w_env) if w_env else _first_existing(DEFAULT_MVDA_WEIGHTS_CANDIDATES))
    return r_path, w_path


def depth_backend_availability() -> dict[str, dict]:
    """Report local offline readiness and missing dependencies for each depth backend."""
    da2_dir = resolve_default_depth_dir()
    mvda_repo, mvda_w = resolve_mvda_paths()
    da3_s = _first_existing(DEFAULT_DA3_SMALL_CANDIDATES, marker='config.json')
    da3_m = _first_existing(DEFAULT_DA3_METRIC_CANDIDATES, marker='config.json')

    has_einops = importlib.util.find_spec('einops') is not None
    has_easydict = importlib.util.find_spec('easydict') is not None
    has_da3_pkg = importlib.util.find_spec('depth_anything_3') is not None

    mvda_missing = []
    if not (mvda_repo / 'video_depth_anything/video_depth_stream.py').is_file():
        mvda_missing.append(f'repo:{mvda_repo}')
    if not mvda_w.is_file():
        mvda_missing.append(f'weights:{mvda_w}')
    if not has_einops:
        mvda_missing.append('python:einops')
    if not has_easydict:
        mvda_missing.append('python:easydict')

    da3_s_missing = []
    if not has_da3_pkg:
        da3_s_missing.append('python:depth_anything_3')
    if not (da3_s / 'config.json').is_file():
        da3_s_missing.append(f'weights:{da3_s}')

    da3_m_missing = []
    if not has_da3_pkg:
        da3_m_missing.append('python:depth_anything_3')
    if not (da3_m / 'config.json').is_file():
        da3_m_missing.append(f'weights:{da3_m}')

    return {
        'da2_metric_small': {
            'available': (da2_dir / 'config.json').is_file(),
            'metric': True,
            'temporal': False,
            'missing': [] if (da2_dir / 'config.json').is_file() else [f'weights:{da2_dir}'],
            'note': 'Default stable outdoor metric depth (Depth-Anything-V2-Metric-Outdoor-Small)',
        },
        'mvda_small': {
            'available': len(mvda_missing) == 0,
            'metric': True,
            'temporal': True,
            'missing': mvda_missing,
            'note': 'Streaming Metric-Video-Depth-Anything-Small (28.4M, VKITTI+IRS, ~116 MB)',
        },
        'da3_small': {
            'available': len(da3_s_missing) == 0,
            'metric': False,
            'temporal': False,
            'missing': da3_s_missing,
            'note': 'Relative depth + pose only (34.3M); requires depth_anything_3 package',
        },
        'da3_metric_large': {
            'available': len(da3_m_missing) == 0,
            'metric': True,
            'temporal': False,
            'missing': da3_m_missing,
            'note': 'Metric ViT-L (334M, ~1.34 GB FP32); tight on 4 GB VRAM alongside YOLO26+SegFormer',
        },
    }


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

    backend_name = 'da2_metric_small'
    is_temporal = False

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

    def reset_state(self) -> None:
        return None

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


class VideoDepthAnythingMetricEstimator:
    """Streaming temporal metric depth adapter for Metric-Video-Depth-Anything-Small (28.4M)."""

    backend_name = 'mvda_small'
    is_temporal = True

    def __init__(
        self,
        repo_dir: str | Path | None = None,
        weights_path: str | Path | None = None,
        device: str | None = None,
        use_fp16: bool = True,
        input_size: int = 518,
    ):
        import torch

        self.repo_dir, self.weights_path = resolve_mvda_paths(repo_dir, weights_path)
        if not (self.repo_dir / 'video_depth_anything/video_depth_stream.py').is_file():
            raise FileNotFoundError(f'Missing Video-Depth-Anything repo at {self.repo_dir}')
        if not self.weights_path.is_file():
            raise FileNotFoundError(f'Missing MVDA-Small weights at {self.weights_path}')
        if importlib.util.find_spec('einops') is None:
            raise ImportError('Missing required package `einops` for Metric-Video-Depth-Anything-Small')

        repo_str = str(self.repo_dir)
        if repo_str not in sys.path:
            sys.path.insert(0, repo_str)
        from video_depth_anything.video_depth_stream import VideoDepthAnything

        if device is None or device == 'auto':
            self.device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
        else:
            self.device = torch.device(device)
        self.use_fp16 = bool(use_fp16 and self.device.type == 'cuda')
        self.input_size = int(input_size)
        self.model = VideoDepthAnything(
            encoder='vits',
            features=64,
            out_channels=[48, 96, 192, 384],
        )
        state = torch.load(str(self.weights_path), map_location='cpu')
        self.model.load_state_dict(state, strict=True)
        self.model.to(self.device).eval()

    def reset_state(self) -> None:
        self.model.transform = None
        self.model.frame_id_list = []
        self.model.frame_cache_list = []
        self.model.id = -1

    def to_cpu_fallback(self) -> None:
        import torch

        self.reset_state()
        self.device = torch.device('cpu')
        self.use_fp16 = False
        self.model.float().to(self.device)
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

    def infer_depth_meters(self, frame_bgr: np.ndarray) -> np.ndarray:
        rgb = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB)
        if self.model.transform is not None:
            fh, fw = rgb.shape[:2]
            if fh != self.model.frame_height or fw != self.model.frame_width:
                self.reset_state()
        depth = self.model.infer_video_depth_one(
            rgb,
            input_size=self.input_size,
            device=self.device.type,
            fp32=(not self.use_fp16),
        )
        depth_arr = np.asarray(depth, dtype=np.float32)
        return np.clip(depth_arr, 0.1, 120.0)


def create_depth_estimator(
    backend: str = 'da2_metric_small',
    *,
    model_dir: str | Path | None = None,
    device: str | None = None,
    use_fp16: bool = True,
    input_size: int = 518,
    allow_fallback: bool = False,
) -> tuple[object, str, str | None]:
    """Instantiate a metric depth backend; optionally fall back to da2_metric_small on missing deps."""
    if backend not in SUPPORTED_DEPTH_BACKENDS:
        raise ValueError(f'Unsupported depth backend: {backend} (expected one of {SUPPORTED_DEPTH_BACKENDS})')

    def _build(name: str):
        if name == 'da2_metric_small':
            return MetricDepthEstimator(model_dir=model_dir, device=device, use_fp16=use_fp16)
        if name == 'mvda_small':
            return VideoDepthAnythingMetricEstimator(device=device, use_fp16=use_fp16, input_size=input_size)
        avail = depth_backend_availability()[name]
        raise ImportError(
            f"Depth backend '{name}' is not locally available "
            f"(missing: {', '.join(avail['missing'])}; note: {avail['note']})"
        )

    try:
        est = _build(backend)
        return est, backend, None
    except (ImportError, FileNotFoundError, RuntimeError) as exc:
        if not allow_fallback or backend == 'da2_metric_small':
            raise
        reason = f'{backend} unavailable ({type(exc).__name__}: {exc}); fell back to da2_metric_small'
        est = _build('da2_metric_small')
        return est, 'da2_metric_small', reason
