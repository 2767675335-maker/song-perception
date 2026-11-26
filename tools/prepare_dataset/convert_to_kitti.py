#!/usr/bin/env python3
# -*- coding: utf-8 -*-

import argparse
import json
import shutil
from pathlib import Path


def parse_args():
    parser = argparse.ArgumentParser(description="转换 cleaned 数据到 KITTI 目录结构")
    parser.add_argument("--root", type=Path, default=Path(__file__).resolve().parents[2])
    parser.add_argument("--label-format", choices=["kitti", "json"], default="kitti")
    return parser.parse_args()


def json_to_kitti_line(item):
    cls_name = item.get("type", "Car")
    bbox = item.get("bbox", [0, 0, 50, 50])
    dims = item.get("dimensions", [1.5, 1.6, 3.9])
    location = item.get("location", [0.0, 0.0, 0.0])
    rotation_y = item.get("rotation_y", 0.0)
    values = [
        cls_name,
        0,
        0,
        0,
        *bbox,
        *dims,
        *location,
        rotation_y,
    ]
    return " ".join(map(str, values))


def convert_json_label(src: Path, dst: Path):
    data = json.loads(src.read_text(encoding="utf-8"))
    objects = data if isinstance(data, list) else data.get("objects", [])
    lines = [json_to_kitti_line(obj) for obj in objects]
    dst.write_text("\n".join(lines) + ("\n" if lines else ""), encoding="utf-8")


def main():
    args = parse_args()
    root = args.root
    cleaned = root / "data/cleaned"
    output = root / "data/processed/kitti_format/training"

    mapping = {
        "image": output / "image_2",
        "lidar": output / "velodyne",
        "calibration": output / "calib",
        "label": output / "label_2",
    }
    for path in mapping.values():
        path.mkdir(parents=True, exist_ok=True)

    sample_ids = sorted(p.stem for p in (cleaned / "label").glob("*"))
    if not sample_ids:
        raise FileNotFoundError("未找到 cleaned/label 下的数据")

    for sample_id in sample_ids:
        image_src = next(iter(sorted((cleaned / "image").glob(f"{sample_id}.*"))), None)
        lidar_src = next(iter(sorted((cleaned / "lidar").glob(f"{sample_id}.*"))), None)
        calib_src = cleaned / "calibration" / f"{sample_id}.txt"
        label_src = next(iter(sorted((cleaned / "label").glob(f"{sample_id}.*"))), None)

        if not all([image_src, lidar_src, calib_src.exists(), label_src]):
            print(f"[skip] {sample_id}: 缺失 cleaned 文件")
            continue

        shutil.copy2(image_src, mapping["image"] / f"{sample_id}{image_src.suffix}")
        shutil.copy2(lidar_src, mapping["lidar"] / f"{sample_id}{lidar_src.suffix}")
        shutil.copy2(calib_src, mapping["calibration"] / calib_src.name)

        label_dst = mapping["label"] / f"{sample_id}.txt"
        if args.label_format == "kitti":
            shutil.copy2(label_src, label_dst)
        else:
            convert_json_label(label_src, label_dst)

        print(f"[ok] {sample_id}")


if __name__ == "__main__":
    main()
