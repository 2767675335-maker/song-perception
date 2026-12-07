#!/usr/bin/env python3
# -*- coding: utf-8 -*-

from __future__ import annotations

import argparse
from pathlib import Path


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="检查 KITTI 训练目录完整性")
    parser.add_argument(
        "--root",
        type=Path,
        default=Path(__file__).resolve().parents[1] / "data/processed/kitti_three_class_seed666",
        help="KITTI 根目录",
    )
    parser.add_argument(
        "--split",
        default="train",
        choices=["train", "val", "holdout", "test", "trainval"],
        help="要检查的 ImageSets 划分",
    )
    return parser.parse_args()


def read_ids(split_file: Path) -> list[str]:
    if not split_file.exists():
        raise FileNotFoundError(f"划分文件不存在: {split_file}")
    return [line.strip() for line in split_file.read_text(encoding="utf-8").splitlines() if line.strip()]


def main() -> None:
    args = parse_args()
    root = args.root
    training_dir = root / "training"
    image_dir = training_dir / "image_2"
    lidar_dir = training_dir / "velodyne"
    label_dir = training_dir / "label_2"
    calib_dir = training_dir / "calib"
    split_file = root / "ImageSets" / f"{args.split}.txt"

    sample_ids = read_ids(split_file)
    print(f"[split] {args.split}")
    print(f"[count] {len(sample_ids)}")
    if not sample_ids:
        raise ValueError("划分为空，无法检查或训练")
    if len(sample_ids) != len(set(sample_ids)):
        raise ValueError("划分存在重复样本")

    # Index once: globbing each of thousands of samples is quadratic.
    image_ids = {p.stem for p in image_dir.iterdir() if p.is_file()}
    lidar_ids = {p.stem for p in lidar_dir.iterdir() if p.is_file()}
    missing = []
    for sample_id in sample_ids:
        image_matches = sample_id in image_ids
        lidar_matches = sample_id in lidar_ids
        label_path = label_dir / f"{sample_id}.txt"
        calib_path = calib_dir / f"{sample_id}.txt"

        issues = []
        if not image_matches:
            issues.append("image_2")
        if not lidar_matches:
            issues.append("velodyne")
        if args.split != "test" and not label_path.exists():
            issues.append("label_2")
        if not calib_path.exists():
            issues.append("calib")

        if issues:
            missing.append((sample_id, issues))

    if missing:
        print(f"[result] 发现 {len(missing)} 个异常样本")
        for sample_id, issues in missing[:50]:
            print(f"[missing] {sample_id}: {', '.join(issues)}")
        if len(missing) > 50:
            print(f"[more] 其余 {len(missing) - 50} 个异常样本未展开")
        raise SystemExit(1)

    print("[result] 数据完整性检查通过")


if __name__ == "__main__":
    main()
