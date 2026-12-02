#!/usr/bin/env python3
# -*- coding: utf-8 -*-

from __future__ import annotations

import argparse
import random
import shutil
from pathlib import Path


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="导入官方 KITTI Object 数据到 Song 项目")
    parser.add_argument("--image-dir", type=Path, required=True, help="官方 image_2 目录")
    parser.add_argument("--velodyne-dir", type=Path, required=True, help="官方 velodyne 目录")
    parser.add_argument("--calib-dir", type=Path, required=True, help="官方 calib 目录")
    parser.add_argument("--label-dir", type=Path, required=True, help="官方 label_2 目录")
    parser.add_argument(
        "--dst-root",
        type=Path,
        default=Path(__file__).resolve().parents[1] / "data/processed/kitti_format",
        help="目标 KITTI 根目录",
    )
    parser.add_argument("--train-ratio", type=float, default=0.8, help="train 划分比例")
    parser.add_argument("--seed", type=int, default=42, help="随机种子")
    parser.add_argument("--symlink", action="store_true", help="使用软链接替代复制")
    return parser.parse_args()


def ensure_dir(path: Path) -> None:
    path.mkdir(parents=True, exist_ok=True)


def transfer(src: Path, dst: Path, symlink: bool) -> None:
    if dst.exists() or dst.is_symlink():
        dst.unlink()
    if symlink:
        dst.symlink_to(src.resolve())
    else:
        shutil.copy2(src, dst)


def write_split(path: Path, values: list[str]) -> None:
    path.write_text("\n".join(values) + ("\n" if values else ""), encoding="utf-8")


def main() -> None:
    args = parse_args()
    training_dir = args.dst_root / "training"
    image_out = training_dir / "image_2"
    velodyne_out = training_dir / "velodyne"
    calib_out = training_dir / "calib"
    label_out = training_dir / "label_2"
    image_sets = args.dst_root / "ImageSets"

    for path in [image_out, velodyne_out, calib_out, label_out, image_sets]:
        ensure_dir(path)

    sample_ids = sorted(p.stem for p in args.label_dir.glob("*.txt"))
    if not sample_ids:
        raise FileNotFoundError(f"未在 {args.label_dir} 找到任何标签文件")

    for sample_id in sample_ids:
        image_matches = sorted(args.image_dir.glob(f"{sample_id}.*"))
        velodyne_matches = sorted(args.velodyne_dir.glob(f"{sample_id}.*"))
        calib_path = args.calib_dir / f"{sample_id}.txt"
        label_path = args.label_dir / f"{sample_id}.txt"

        if not image_matches:
            raise FileNotFoundError(f"缺少图像: {sample_id}")
        if not velodyne_matches:
            raise FileNotFoundError(f"缺少点云: {sample_id}")
        if not calib_path.exists():
            raise FileNotFoundError(f"缺少标定: {calib_path}")

        image_src = image_matches[0]
        velodyne_src = velodyne_matches[0]
        transfer(image_src, image_out / image_src.name, args.symlink)
        transfer(velodyne_src, velodyne_out / velodyne_src.name, args.symlink)
        transfer(calib_path, calib_out / calib_path.name, args.symlink)
        transfer(label_path, label_out / label_path.name, args.symlink)

    rng = random.Random(args.seed)
    shuffled = sample_ids[:]
    rng.shuffle(shuffled)
    train_count = int(len(shuffled) * args.train_ratio)
    train_ids = sorted(shuffled[:train_count])
    val_ids = sorted(shuffled[train_count:])
    trainval_ids = sorted(sample_ids)

    write_split(image_sets / "train.txt", train_ids)
    write_split(image_sets / "val.txt", val_ids)
    write_split(image_sets / "trainval.txt", trainval_ids)
    write_split(image_sets / "test.txt", [])

    print(f"[imported] {len(sample_ids)}")
    print(f"[train] {len(train_ids)}")
    print(f"[val] {len(val_ids)}")
    print(f"[dst] {args.dst_root}")


if __name__ == "__main__":
    main()
