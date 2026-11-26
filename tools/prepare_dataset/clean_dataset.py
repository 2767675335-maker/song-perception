#!/usr/bin/env python3
# -*- coding: utf-8 -*-

import argparse
import shutil
from pathlib import Path

import cv2
import numpy as np


def parse_args():
    parser = argparse.ArgumentParser(description="清洗原始多模态数据")
    parser.add_argument("--root", type=Path, default=Path(__file__).resolve().parents[2])
    parser.add_argument("--image-ext", default=".png")
    parser.add_argument("--lidar-ext", default=".bin")
    parser.add_argument("--strict-kitti-label", action="store_true")
    return parser.parse_args()


def is_valid_image(path: Path) -> bool:
    image = cv2.imread(str(path))
    return image is not None and image.size > 0


def is_valid_lidar(path: Path) -> bool:
    if path.suffix == ".bin":
        arr = np.fromfile(path, dtype=np.float32)
        return arr.size >= 4 and arr.size % 4 == 0
    if path.suffix == ".npy":
        arr = np.load(path)
        return arr.ndim == 2 and arr.shape[1] >= 3 and arr.shape[0] > 0
    return False


def is_valid_text(path: Path) -> bool:
    return path.exists() and path.stat().st_size > 0


def is_valid_kitti_label(path: Path) -> bool:
    if not is_valid_text(path):
        return False
    lines = path.read_text(encoding="utf-8").strip().splitlines()
    if not lines:
        return False
    for line in lines:
        parts = line.split()
        if len(parts) < 15:
            return False
    return True


def main():
    args = parse_args()
    root = args.root
    raw = root / "data/raw"
    cleaned = root / "data/cleaned"

    for name in ["lidar", "image", "label", "calibration"]:
        (cleaned / name).mkdir(parents=True, exist_ok=True)

    lidar_dir = raw / "lidar"
    image_dir = raw / "image"
    label_dir = raw / "label"
    calibration_dir = raw / "calibration"

    sample_ids = sorted({p.stem for p in lidar_dir.glob("*")})
    kept = 0
    skipped = 0

    for sample_id in sample_ids:
        lidar_path = next(iter(sorted(lidar_dir.glob(f"{sample_id}.*"))), None)
        image_path = image_dir / f"{sample_id}{args.image_ext}"
        label_path = label_dir / f"{sample_id}.txt"
        calib_path = calibration_dir / f"{sample_id}.txt"

        if not lidar_path or not image_path.exists() or not label_path.exists() or not calib_path.exists():
            skipped += 1
            print(f"[skip] {sample_id}: 缺少配套文件")
            continue

        checks = [
            is_valid_lidar(lidar_path),
            is_valid_image(image_path),
            is_valid_text(calib_path),
            is_valid_kitti_label(label_path) if args.strict_kitti_label else is_valid_text(label_path),
        ]
        if not all(checks):
            skipped += 1
            print(f"[skip] {sample_id}: 文件内容校验失败")
            continue

        shutil.copy2(lidar_path, cleaned / "lidar" / lidar_path.name)
        shutil.copy2(image_path, cleaned / "image" / image_path.name)
        shutil.copy2(label_path, cleaned / "label" / label_path.name)
        shutil.copy2(calib_path, cleaned / "calibration" / calib_path.name)
        kept += 1
        print(f"[keep] {sample_id}")

    print(f"清洗完成：保留 {kept}，跳过 {skipped}")


if __name__ == "__main__":
    main()
