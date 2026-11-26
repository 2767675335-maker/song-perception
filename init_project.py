#!/usr/bin/env python3
# -*- coding: utf-8 -*-

from pathlib import Path


ROOT = Path(__file__).resolve().parent

DIRECTORIES = [
    "configs/dataset",
    "configs/model",
    "configs/train",
    "configs/eval",
    "data/raw/lidar",
    "data/raw/image",
    "data/raw/label",
    "data/raw/calibration",
    "data/cleaned/lidar",
    "data/cleaned/image",
    "data/cleaned/label",
    "data/cleaned/calibration",
    "data/processed/kitti_format/training/image_2",
    "data/processed/kitti_format/training/velodyne",
    "data/processed/kitti_format/training/label_2",
    "data/processed/kitti_format/training/calib",
    "data/processed/kitti_format/ImageSets",
    "tools/prepare_dataset",
    "src/datasets",
    "src/models",
    "src/utils",
    "scripts",
    "checkpoints",
    "outputs",
    "notebooks",
    "docs",
]


def main() -> None:
    for rel in DIRECTORIES:
        path = ROOT / rel
        path.mkdir(parents=True, exist_ok=True)
        print(f"[mkdir] {path}")


if __name__ == "__main__":
    main()
