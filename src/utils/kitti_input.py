"""Camera FOV preprocessing using the vendored KITTI calibration implementation."""
import importlib.util
from pathlib import Path
import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[2]


def calibration(path):
    spec = importlib.util.spec_from_file_location('song_kitti_calibration', ROOT / 'external/OpenPCDet/pcdet/utils/calibration_kitti.py')
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module.Calibration(path if isinstance(path, dict) else str(path))


def crop_camera_fov(points, calib, image_shape):
    rect = calib.lidar_to_rect(points[:, :3])
    uv, depth = calib.rect_to_img(rect)
    mask = ((uv[:, 0] >= 0) & (uv[:, 0] < image_shape[1]) &
            (uv[:, 1] >= 0) & (uv[:, 1] < image_shape[0]) & (depth >= 0))
    return points[mask]


def load_frame(points, sample, training_dir):
    training_dir = Path(training_dir)
    calib_path = training_dir / 'calib' / f'{sample}.txt'
    image_path = training_dir / 'image_2' / f'{sample}.png'
    if not calib_path.is_file():
        raise FileNotFoundError(calib_path)
    image = cv2.imread(str(image_path))
    if image is None:
        raise ValueError(f'无法读取相机图像: {image_path}')
    return crop_camera_fov(points, calibration(calib_path), image.shape[:2])
