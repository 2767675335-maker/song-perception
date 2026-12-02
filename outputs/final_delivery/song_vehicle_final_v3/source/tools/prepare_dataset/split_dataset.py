#!/usr/bin/env python3
# -*- coding: utf-8 -*-

import argparse
import random
from pathlib import Path


def parse_args():
    parser = argparse.ArgumentParser(description="划分 train/val/test")
    parser.add_argument("--root", type=Path, default=Path(__file__).resolve().parents[2])
    parser.add_argument("--train", type=float, default=0.7)
    parser.add_argument("--val", type=float, default=0.2)
    parser.add_argument("--test", type=float, default=0.1)
    parser.add_argument("--seed", type=int, default=42)
    return parser.parse_args()


def write_ids(path: Path, sample_ids):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("\n".join(sample_ids) + ("\n" if sample_ids else ""), encoding="utf-8")
    print(f"[write] {path} ({len(sample_ids)})")


def main():
    args = parse_args()
    if min(args.train, args.val, args.test) < 0:
        raise ValueError("划分比例不能为负数")
    total = args.train + args.val + args.test
    if abs(total - 1.0) > 1e-6:
        raise ValueError("train + val + test 必须等于 1.0")

    label_dir = args.root / "data/cleaned/label"
    image_sets = args.root / "data/processed/kitti_format/ImageSets"
    sample_ids = sorted(p.stem for p in label_dir.glob("*.txt"))
    if not sample_ids:
        raise FileNotFoundError("未找到 cleaned/label 下的样本")

    rng = random.Random(args.seed)
    rng.shuffle(sample_ids)

    total_count = len(sample_ids)
    train_end = int(total_count * args.train)
    val_end = train_end + int(total_count * args.val)

    train_ids = sorted(sample_ids[:train_end])
    val_ids = sorted(sample_ids[train_end:val_end])
    test_ids = sorted(sample_ids[val_end:])
    trainval_ids = sorted(train_ids + val_ids)

    write_ids(image_sets / "train.txt", train_ids)
    write_ids(image_sets / "val.txt", val_ids)
    write_ids(image_sets / "test.txt", test_ids)
    write_ids(image_sets / "trainval.txt", trainval_ids)

    print(f"总数: {total_count}")
    print(f"train: {len(train_ids)} | val: {len(val_ids)} | test: {len(test_ids)}")


if __name__ == "__main__":
    main()
