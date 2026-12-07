#!/usr/bin/env python3
"""Create small metadata/configs without altering baseline splits or infos."""
from __future__ import annotations
import argparse
import pickle
from pathlib import Path
import yaml


def prepare(root):
    framework = root / 'external/OpenPCDet'
    data = root / 'data/processed/kitti_three_class_seed666'
    for split, count in [('train', 16), ('val', 8)]:
        source = data / f'kitti_infos_{split}.pkl'
        with source.open('rb') as f:
            infos = pickle.load(f)
        if not infos:
            raise ValueError(f'{source} 为空')
        with (data / f'kitti_infos_{split}_smoke.pkl').open('wb') as f:
            pickle.dump(infos[:count], f)
    configs = framework / 'tools/cfgs'
    dataset = yaml.safe_load((data / 'configs/dataset.yaml').read_text())
    dataset['DATA_PATH'] = str(data.resolve())
    dataset['INFO_PATH'] = {'train': ['kitti_infos_train_smoke.pkl'], 'test': ['kitti_infos_val_smoke.pkl']}
    dataset_path = configs / 'dataset_configs/song_kitti_three_class_smoke.yaml'
    dataset_path.parent.mkdir(parents=True, exist_ok=True)
    dataset_path.write_text(yaml.safe_dump(dataset, sort_keys=False))
    model = yaml.safe_load((data / 'configs/pointpillars.yaml').read_text())
    model['DATA_CONFIG']['_BASE_CONFIG_'] = str(dataset_path.resolve())
    model['OPTIMIZATION']['NUM_EPOCHS'] = 1
    model['OPTIMIZATION']['BATCH_SIZE_PER_GPU'] = 1
    model_path = configs / 'custom_models/song_pointpillar_three_class_smoke.yaml'
    model_path.parent.mkdir(parents=True, exist_ok=True)
    model_path.write_text(yaml.safe_dump(model, sort_keys=False))
    print('Smoke configs ready: python scripts/train_pointpillars.py --smoke --execute')


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--project-root', type=Path, default=Path(__file__).resolve().parents[1])
    prepare(parser.parse_args().project_root)
