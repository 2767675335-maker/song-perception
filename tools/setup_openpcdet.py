#!/usr/bin/env python3
"""Attach the verified three-class configuration to OpenPCDet."""
import argparse
import shutil
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description='为 Song 项目准备 OpenPCDet 接入层')
    parser.add_argument('--openpcdet-root', type=Path, default=PROJECT_ROOT / 'external/OpenPCDet', help='OpenPCDet 仓库根目录')
    parser.add_argument('--force', action='store_true', help='已存在符号链接或配置时强制覆盖')
    return parser.parse_args()


def ensure_openpcdet_layout(openpcdet_root: Path) -> None:
    required = [
        openpcdet_root / 'tools/train.py',
        openpcdet_root / 'tools/test.py',
        openpcdet_root / 'pcdet',
    ]
    missing = [str(path) for path in required if not path.exists()]
    if missing:
        raise FileNotFoundError('OpenPCDet 目录不完整，缺少: ' + ', '.join(missing))


def main() -> None:
    args = parse_args()
    ensure_openpcdet_layout(args.openpcdet_root)
    source = PROJECT_ROOT / 'data/processed/kitti_three_class_seed666/configs/pointpillars.yaml'
    target = args.openpcdet_root / 'tools/cfgs/custom_models/song_pointpillar_three_class.yaml'
    dataset = PROJECT_ROOT / 'data/processed/kitti_three_class_seed666'
    if not source.is_file() or not (dataset / 'kitti_infos_train.pkl').is_file():
        raise FileNotFoundError('缺少三类别训练数据或配置；先准备 KITTI 三类别数据集')
    if target.exists() and target.read_bytes() != source.read_bytes() and not args.force:
        raise FileExistsError(f'{target} 与数据集配置不同；检查后再使用 --force')
    if not target.exists() or args.force:
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(source, target)
    print(f'[dataset] {dataset}')
    print(f'[model_cfg] {target}')
    print('[ready] 三类别 PointPillars；已有训练权重和评估结果不改动')


if __name__ == '__main__':
    main()
