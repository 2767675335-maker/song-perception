#!/usr/bin/env python3
# -*- coding: utf-8 -*-

from __future__ import annotations

import argparse
from pathlib import Path

import cv2
import numpy as np


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="可视化单个 KITTI 样本")
    parser.add_argument(
        "sample_id",
        nargs="?",
        default="000000",
        help="样本编号，例如 000123",
    )
    parser.add_argument(
        "--root",
        type=Path,
        default=Path(__file__).resolve().parents[1] / "data/processed/kitti_format",
        help="KITTI 根目录",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=None,
        help="可视化输出路径，默认保存到 outputs/visualization",
    )
    parser.add_argument(
        "--bev-size",
        type=int,
        default=800,
        help="鸟瞰图边长像素",
    )
    return parser.parse_args()


def find_one(directory: Path, stem: str) -> Path:
    matches = sorted(directory.glob(f"{stem}.*"))
    if not matches:
        raise FileNotFoundError(f"未找到文件: {directory}/{stem}.*")
    return matches[0]


def load_lidar(path: Path) -> np.ndarray:
    if path.suffix == ".bin":
        points = np.fromfile(path, dtype=np.float32)
        if points.size % 4 != 0:
            raise ValueError(f"点云文件维度异常: {path}")
        return points.reshape(-1, 4)
    if path.suffix == ".npy":
        points = np.load(path)
        if points.ndim != 2 or points.shape[1] < 3:
            raise ValueError(f"点云文件维度异常: {path}")
        return points
    raise ValueError(f"不支持的点云格式: {path}")


def parse_kitti_labels(path: Path) -> list[dict]:
    labels = []
    if not path.exists():
        return labels
    for line in path.read_text(encoding="utf-8").splitlines():
        parts = line.split()
        if len(parts) < 15:
            continue
        labels.append(
            {
                "name": parts[0],
                "bbox": [int(float(x)) for x in parts[4:8]],
                "hwl": [float(x) for x in parts[8:11]],
                "xyz": [float(x) for x in parts[11:14]],
                "ry": float(parts[14]),
            }
        )
    return labels


def draw_boxes(image: np.ndarray, labels: list[dict]) -> np.ndarray:
    canvas = image.copy()
    for item in labels:
        x1, y1, x2, y2 = item["bbox"]
        cv2.rectangle(canvas, (x1, y1), (x2, y2), (0, 255, 0), 2)
        cv2.putText(
            canvas,
            item["name"],
            (x1, max(0, y1 - 8)),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.5,
            (0, 255, 0),
            1,
            cv2.LINE_AA,
        )
    return canvas


def build_bev(points: np.ndarray, labels: list[dict], size: int) -> np.ndarray:
    bev = np.zeros((size, size, 3), dtype=np.uint8)
    x = points[:, 0]
    y = points[:, 1]

    mask = (x >= 0.0) & (x <= 70.4) & (y >= -40.0) & (y <= 40.0)
    x = x[mask]
    y = y[mask]
    if x.size:
        u = np.clip((y + 40.0) / 80.0 * (size - 1), 0, size - 1).astype(np.int32)
        v = np.clip((1.0 - x / 70.4) * (size - 1), 0, size - 1).astype(np.int32)
        bev[v, u] = (255, 255, 255)

    for item in labels:
        center_x = item["xyz"][2]
        center_y = item["xyz"][0]
        if 0.0 <= center_x <= 70.4 and -40.0 <= center_y <= 40.0:
            u = int(np.clip((center_y + 40.0) / 80.0 * (size - 1), 0, size - 1))
            v = int(np.clip((1.0 - center_x / 70.4) * (size - 1), 0, size - 1))
            cv2.circle(bev, (u, v), 6, (0, 0, 255), -1)
            cv2.putText(bev, item["name"], (u + 8, v), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (0, 255, 0), 1, cv2.LINE_AA)

    return bev


def main() -> None:
    args = parse_args()
    root = args.root
    training_dir = root / "training"

    image_path = find_one(training_dir / "image_2", args.sample_id)
    lidar_path = find_one(training_dir / "velodyne", args.sample_id)
    label_path = training_dir / "label_2" / f"{args.sample_id}.txt"

    image = cv2.imread(str(image_path))
    if image is None:
        raise ValueError(f"图像无法读取: {image_path}")
    lidar = load_lidar(lidar_path)
    labels = parse_kitti_labels(label_path)

    vis_image = draw_boxes(image, labels)
    bev = build_bev(lidar, labels, args.bev_size)

    if bev.shape[1] != vis_image.shape[1]:
        bev = cv2.resize(bev, (vis_image.shape[1], vis_image.shape[1]))

    merged = np.vstack([vis_image, bev])

    output_dir = args.output or (Path(__file__).resolve().parents[1] / "outputs/visualization")
    output_dir.mkdir(parents=True, exist_ok=True)
    output_path = output_dir / f"{args.sample_id}_preview.jpg"
    cv2.imwrite(str(output_path), merged)

    print(f"[sample] {args.sample_id}")
    print(f"[image] {image_path}")
    print(f"[lidar] {lidar_path}")
    print(f"[labels] {len(labels)}")
    print(f"[output] {output_path}")


if __name__ == "__main__":
    main()
