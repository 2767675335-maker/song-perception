#!/usr/bin/env python3
# -*- coding: utf-8 -*-

from pathlib import Path
import textwrap


ROOT = Path("/home/sti/桌面/Song")


FILES = {
    "README.md": """
    # Song

    基于 `PointPillars` 的自动驾驶点云车辆 3D 检测项目初始化工程。

    ## 当前阶段（stage1）

    已生成内容：

    - 项目目录骨架
    - 数据准备脚本
    - 基础配置文件
    - 初始化脚本

    ## 目录结构

    ```text
    Song/
    ├── README.md
    ├── requirements.txt
    ├── .gitignore
    ├── init_project.py
    ├── configs/
    │   ├── dataset/
    │   └── model/
    ├── data/
    │   ├── raw/
    │   ├── cleaned/
    │   └── processed/
    ├── tools/
    │   └── prepare_dataset/
    ├── src/
    ├── scripts/
    ├── checkpoints/
    ├── outputs/
    ├── notebooks/
    └── docs/
    ```

    ## 快速开始

    ```bash
    cd /home/sti/桌面/Song
    python init_project.py
    python tools/prepare_dataset/clean_dataset.py --help
    python tools/prepare_dataset/split_dataset.py --help
    python tools/prepare_dataset/convert_to_kitti.py --help
    ```
    """,
    ".gitignore": """
    __pycache__/
    *.pyc
    .DS_Store
    .idea/
    .vscode/
    .pytest_cache/
    .mypy_cache/
    .venv/
    venv/
    env/
    data/raw/
    data/cleaned/
    data/processed/
    outputs/
    checkpoints/
    *.log
    """,
    "requirements.txt": """
    numpy>=1.24
    opencv-python>=4.8
    PyYAML>=6.0
    """,
    "init_project.py": """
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
    """,
    "tools/prepare_dataset/clean_dataset.py": """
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
    """,
    "tools/prepare_dataset/split_dataset.py": """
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
    """,
    "tools/prepare_dataset/convert_to_kitti.py": """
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
    """,
    "configs/dataset/kitti_pointpillars.yaml": """
    dataset:
      name: custom_kitti
      class_names: [Car]
      root_dir: /home/sti/桌面/Song/data/processed/kitti_format
      train_split: train
      val_split: val
      test_split: test

    point_cloud:
      range: [0.0, -39.68, -3.0, 69.12, 39.68, 1.0]
      voxel_size: [0.16, 0.16, 4.0]
      max_points_per_voxel: 32
      max_voxels:
        train: 16000
        test: 40000

    features:
      use_dim: 4
      point_feature_encoding: absolute_coordinates_encoding
    """,
    "configs/model/pointpillars_car.yaml": """
    model:
      name: PointPillars
      num_class: 1
      class_names: [Car]

      vfe:
        name: PillarVFE
        num_filters: [64]
        with_distance: false
        use_absolute_xyz: true
        use_norm: true

      backbone_2d:
        name: BaseBEVBackbone
        layer_nums: [3, 5, 5]
        layer_strides: [2, 2, 2]
        num_filters: [64, 128, 256]
        upsample_strides: [1, 2, 4]
        num_upsample_filters: [128, 128, 128]

      dense_head:
        name: AnchorHeadSingle
        use_direction_classifier: true
        dir_offset: 0.78539
        dir_limit_offset: 0.0
        num_dir_bins: 2

    post_processing:
      score_thresh: 0.1
      nms_thresh: 0.01
      recall_thresh_list: [0.3, 0.5, 0.7]
    """,
}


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


def write_file(path: Path, content: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(textwrap.dedent(content).lstrip("\n"), encoding="utf-8")
    print(f"[write] {path}")


def main() -> None:
    ROOT.mkdir(parents=True, exist_ok=True)
    for rel_dir in DIRECTORIES:
        dir_path = ROOT / rel_dir
        dir_path.mkdir(parents=True, exist_ok=True)
        print(f"[mkdir] {dir_path}")

    for rel_path, content in FILES.items():
        write_file(ROOT / rel_path, content)

    print("\nstage1 文件生成完成。")
    print(f"项目路径：{ROOT}")


if __name__ == "__main__":
    main()
