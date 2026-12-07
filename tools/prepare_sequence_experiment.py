#!/usr/bin/env python3
"""Prepare drive-disjoint KITTI development splits; never train or change baseline."""
import argparse
from collections import Counter, defaultdict
import copy
import hashlib
import json
from pathlib import Path
import pickle
import random
import sys
import yaml

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(Path(__file__).resolve().parent))
from audit_sequence_split import load_mapping


def group_split(mapping, seed=666):
    groups = defaultdict(list)
    for sample, row in mapping.items():
        groups[row['drive']].append(sample)
    # Random order is fixed before inspecting labels or model predictions.
    drives = sorted(groups)
    random.Random(seed).shuffle(drives)
    targets = dict(train=.7 * len(mapping), val=.15 * len(mapping), holdout=.15 * len(mapping))
    counts = dict.fromkeys(targets, 0)
    assignment = {}
    for drive in drives:
        # Fill largest absolute remaining frame budget; indivisible drives imply
        # approximate proportions. No retries or label/performance-based selection.
        split = max(targets, key=lambda name: targets[name] - counts[name])
        assignment[drive] = split
        counts[split] += len(groups[drive])
    ids = {name: sorted(sample for drive in drives if assignment[drive] == name for sample in groups[drive]) for name in targets}
    if any(not values for values in ids.values()):
        raise ValueError('分组不足，无法生成三个非空划分')
    return ids, assignment


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path, default=ROOT / 'data/processed/kitti_sequence_seed666')
    parser.add_argument('--mapping', type=Path, default=Path('/home/sti/下载/kitti/training/devkit_object/mapping'))
    args = parser.parse_args()
    destination = args.output.resolve()
    if destination.exists():
        parser.error('不覆盖已有实验数据目录')
    mapping = load_mapping(args.mapping)
    ids, assignment = group_split(mapping)
    source = ROOT / 'data/processed/kitti_format'
    # Trusted, per-frame annotations already computed from the same public data;
    # no reuse of old train/val assignment or augmentation DB.
    indexed = {}
    metadata_sources = []
    three_class = ROOT / 'data/processed/kitti_three_class_seed666'
    for name in ['train', 'val', 'holdout']:
        path = three_class / f'kitti_infos_{name}.pkl'
        metadata_sources.append(path)
        for info in pickle.loads(path.read_bytes()):
            sample = str(info['point_cloud']['lidar_idx'])
            if sample in indexed:
                raise ValueError('原始info存在重复帧')
            indexed[sample] = info
    if set(indexed) != set(mapping):
        raise ValueError('原始info与映射未完整对应')
    for sample in mapping:
        for folder, suffix in [('image_2', '.png'), ('velodyne', '.bin'), ('calib', '.txt'), ('label_2', '.txt')]:
            if not (source / 'training' / folder / (sample + suffix)).is_file():
                raise FileNotFoundError(f'{folder}/{sample}{suffix}')
    destination.mkdir(parents=True)
    (destination / 'training').symlink_to((source / 'training').resolve(), target_is_directory=True)
    (destination / 'ImageSets').mkdir()
    stats = {}
    for split, values in ids.items():
        (destination / 'ImageSets' / f'{split}.txt').write_text('\n'.join(values) + '\n')
        infos = [indexed[sample] for sample in values]
        (destination / f'kitti_infos_{split}.pkl').write_bytes(pickle.dumps(infos))
        classes = Counter(str(name) for info in infos for name in info['annos']['name'])
        empty = sum(not any(name == 'Car' for name in info['annos']['name']) for info in infos)
        stats[split] = {'frames': len(values), 'drives': sum(value == split for value in assignment.values()),
                        'label_counts': dict(classes), 'frames_without_car': empty}
    config_dir = destination / 'configs'
    config_dir.mkdir()
    baseline_path = three_class / 'configs/pointpillars.yaml'
    baseline = yaml.safe_load(baseline_path.read_text())
    dataset_path = Path(baseline['DATA_CONFIG']['_BASE_CONFIG_'])
    dataset = yaml.safe_load(dataset_path.read_text())
    dataset['DATA_PATH'] = str(destination)
    dataset['INFO_PATH'] = {'train': ['kitti_infos_train.pkl'], 'test': ['kitti_infos_val.pkl']}
    dataset['DATA_SPLIT'] = {'train': 'train', 'test': 'val'}
    dataset_file = config_dir / 'sequence_dataset.yaml'
    dataset_file.write_text(yaml.safe_dump(dataset, sort_keys=False))
    model = copy.deepcopy(baseline)
    model['DATA_CONFIG'] = {'_BASE_CONFIG_': str(dataset_file)}
    (config_dir / 'pointpillars.yaml').write_text(yaml.safe_dump(model, sort_keys=False))
    yolo = yaml.safe_load((three_class / 'configs/yolo.yaml').read_text())
    yolo.update(data=str(destination / 'yolo/dataset.yaml'),
                project=str(ROOT / 'outputs/three_class/yolo'), name='yolov8n_3class_sequence_retrain')
    (config_dir / 'yolo_train.yaml').write_text(yaml.safe_dump(yolo, sort_keys=False))
    manifest = {'status': 'split_prepared_database_pending', 'seed': 666,
                'algorithm': 'sorted drives shuffled once by Python Random(666), allocate each whole drive to largest absolute remaining frame budget; no labels/predictions used',
                'target_fractions': {'train': .7, 'val': .15, 'holdout': .15},
                'stats': stats, 'drive_assignment': assignment,
                'source_sha256': {str(path.resolve()): hashlib.sha256(path.read_bytes()).hexdigest() for path in [*metadata_sources, args.mapping / 'train_rand.txt', args.mapping / 'train_mapping.txt', baseline_path, dataset_path]},
                'split_sha256': {split: hashlib.sha256((destination / 'ImageSets' / f'{split}.txt').read_bytes()).hexdigest() for split in ids},
                'initialization': 'PointPillars from scratch; YOLO from original COCO yolov8n.pt; never resume old trained Car weights',
                'evaluation_rule': 'Fixed final epoch80; val for development, holdout final evaluation after choices frozen; default configs expose only train/val.',
                'limitations': 'Drive-disjoint is not geographic independence. All labels were previously available in baseline development; this is a newly held-out protocol for new runs, not an external blind test. Do not compare new AP to old split AP as a model improvement.'}
    (destination / 'experiment.json').write_text(json.dumps(manifest, ensure_ascii=False, indent=2))
    print(json.dumps(stats, ensure_ascii=False, indent=2))
    print('[prepared]', destination, '; augmentation DB and YOLO conversion still pending; no training')


if __name__ == '__main__':
    main()
