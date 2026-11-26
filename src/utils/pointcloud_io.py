"""Validate KITTI-style LiDAR inputs without importing CUDA dependencies."""
from pathlib import Path
import numpy as np


def collect_inputs(path):
    path = Path(path).resolve()
    if not path.exists():
        raise FileNotFoundError(path)
    files = sorted(p for p in path.iterdir() if p.is_file() and p.suffix in {'.bin', '.npy'}) if path.is_dir() else [path]
    if not files:
        raise ValueError('目录内没有 .bin / .npy 点云')
    if any(p.suffix not in {'.bin', '.npy'} for p in files):
        raise ValueError('仅支持 .bin / .npy 点云')
    if len({p.stem for p in files}) != len(files):
        raise ValueError('文件名主体重复，会造成输出冲突')
    return files


def load_points(path):
    path = Path(path)
    if path.suffix == '.bin':
        if path.stat().st_size % 16:
            raise ValueError(f'{path}: bin 必须为 float32 的 N×4 数据')
        points = np.fromfile(path, dtype='<f4').reshape(-1, 4)
    elif path.suffix == '.npy':
        points = np.load(path, allow_pickle=False)
    else:
        raise ValueError(f'不支持的格式: {path}')
    if points.ndim != 2 or points.shape[1] != 4 or len(points) == 0:
        raise ValueError(f'{path}: 要求非空 N×4 数组 [x,y,z,intensity]')
    if points.dtype.kind != 'f' or not np.isfinite(points).all():
        raise ValueError(f'{path}: 要求有限浮点数，不能包含 NaN/Inf')
    return points.astype(np.float32, copy=False)
