#!/usr/bin/env python3
"""Relocate the frozen KITTI split and train or evaluate three-class YOLO runs."""
import argparse
from copy import deepcopy
import hashlib
import json
from pathlib import Path
import pickle

import yaml

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT/'data/processed/kitti_three_class_seed666'
KITTI = ROOT/'data/processed/kitti_format/training'
DATABASE = DATA.parent/'kitti_sequence_seed666/gt_database'
BRIDGE = ROOT/'external/OpenPCDet/tools/cfgs/custom_models'
CONFIGS = ROOT/'configs/train/retraining'
YOLO_DATA = DATA/'yolo/retraining.yaml'
YOLO_RESULTS = ROOT/'outputs/three_class/yolo'
WEIGHTS = ROOT/'checkpoints/yolo_pretrained'
CLASSES = ['Car', 'Pedestrian', 'Cyclist']


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def write_file(path, data):
    if path.exists() and path.read_bytes() == data:
        return
    tmp = path.with_suffix(path.suffix+'.partial')
    tmp.write_bytes(data)
    tmp.replace(path)


def write_yaml(path, value):
    write_file(path, yaml.safe_dump(value, sort_keys=False, allow_unicode=True).encode())


def ensure_link(path, target):
    if path.exists():
        if path.resolve() != target.resolve():
            raise ValueError(f'路径指向不同的数据 {path}')
        return
    path.symlink_to(target, target_is_directory=target.is_dir())


def verify_splits():
    manifest = json.loads((DATA/'experiment.json').read_text())
    if manifest['classes'] != CLASSES:
        raise ValueError('三类别映射不一致')
    for name, expected in manifest['config_sha256'].items():
        if digest(DATA/'configs'/name) != expected:
            raise ValueError(f'配置摘要不一致 {name}')
    splits = {}
    for split, count in (('train', 5277), ('val', 1218), ('holdout', 986)):
        path = DATA/'ImageSets'/f'{split}.txt'
        ids = path.read_text().split()
        infos = pickle.loads((DATA/f'kitti_infos_{split}.pkl').read_bytes())
        if (digest(path) != manifest['split_sha256'][split] or len(ids) != count or len(set(ids)) != count
                or [row['point_cloud']['lidar_idx'] for row in infos] != ids):
            raise ValueError(f'KITTI 帧划分或索引变化 {split}')
        splits[split] = ids
    if len(set(sum(splits.values(), []))) != sum(map(len, splits.values())):
        raise ValueError('KITTI 划分重叠')
    return manifest, splits


def prepare_holdout_labels(ids):
    from PIL import Image

    label_directory = DATA/'yolo/labels/holdout'
    label_directory.mkdir(parents=True, exist_ok=True)
    for frame in ids:
        with Image.open(KITTI/'image_2'/f'{frame}.png') as im:
            width, height = im.size
        lines = []
        for row in (KITTI/'label_2'/f'{frame}.txt').read_text().splitlines():
            fields = row.split()
            if not fields or fields[0] not in CLASSES:
                continue
            x1, y1, x2, y2 = map(float, fields[4:8])
            x1, x2 = max(0., x1), min(width, x2)
            y1, y2 = max(0., y1), min(height, y2)
            if x2 > x1 and y2 > y1:
                box = ((x1+x2)/(2*width), (y1+y2)/(2*height), (x2-x1)/width, (y2-y1)/height)
                lines.append(f'{CLASSES.index(fields[0])} ' + ' '.join(f'{value:.9f}' for value in box))
        write_file(label_directory/f'{frame}.txt', ('\n'.join(lines)+('\n' if lines else '')).encode())


def prepare(include_holdout):
    manifest, splits = verify_splits()
    ensure_link(DATA/'training', KITTI)
    source_db = DATA/'kitti_dbinfos_train.pkl'
    if digest(source_db) != manifest['dbinfo_sha256']:
        raise ValueError('增强索引摘要不一致')
    database = pickle.loads(source_db.read_bytes())
    train = set(splits['train'])
    for name in CLASSES:
        if len(database[name]) != manifest['train_augmentation_counts'][name]:
            raise ValueError(f'增强样本数量不一致 {name}')
        for row in database[name]:
            path = DATABASE/Path(row['path']).name
            if row['image_idx'] not in train or path.stat().st_size != row['num_points_in_gt']*16:
                raise ValueError(f'增强样本不符合原始数据 {path}')
            row['path'] = str(path)
    relocated_db = DATA/'wsl_retrain_dbinfos_train.pkl'
    write_file(relocated_db, pickle.dumps(database, protocol=4))
    dataset = yaml.safe_load((DATA/'configs/dataset.yaml').read_text())
    dataset['DATA_PATH'] = str(DATA)
    dataset['DATA_AUGMENTOR']['AUG_CONFIG_LIST'][0]['DB_INFO_PATH'] = [relocated_db.name]
    BRIDGE.mkdir(parents=True, exist_ok=True)
    write_yaml(BRIDGE/'song_retrain_kitti.yaml', dataset)
    baseline = yaml.safe_load((DATA/'configs/pointpillars.yaml').read_text())
    baseline['DATA_CONFIG']['_BASE_CONFIG_'] = 'cfgs/custom_models/song_retrain_kitti.yaml'
    for batch in (2, 4):
        name = f'song_retrain_pointpillars_batch{batch}.yaml'
        variant = deepcopy(baseline)
        variant['OPTIMIZATION'].update(BATCH_SIZE_PER_GPU=batch, LR=baseline['OPTIMIZATION']['LR']*batch)
        if yaml.safe_load((CONFIGS/name).read_text()) != variant:
            raise ValueError(f'配置与 batch 和学习率对照不符 {name}')
        write_file(BRIDGE/name, (CONFIGS/name).read_bytes())
    if include_holdout:
        prepare_holdout_labels(splits['holdout'])
    yolo_splits = ('train', 'val', 'holdout') if include_holdout else ('train', 'val')
    yolo = {'path': str(DATA/'yolo'), 'train': 'images/train', 'val': 'images/val',
            'names': dict(enumerate(CLASSES))}
    for split in yolo_splits:
        directory = DATA/'yolo/images'/split
        directory.mkdir(parents=True, exist_ok=True)
        for frame in splits[split]:
            image = KITTI/'image_2'/f'{frame}.png'
            if not image.is_file() or not (DATA/'yolo/labels'/split/f'{frame}.txt').is_file():
                raise ValueError(f'缺少 YOLO 输入 {split} {frame}')
            ensure_link(directory/f'{frame}.png', image)
        if {path.stem for path in directory.glob('*.png')} != set(splits[split]):
            raise ValueError(f'YOLO 图像目录与固定划分不一致 {split}')
    if include_holdout or (YOLO_DATA.is_file() and 'test' in yaml.safe_load(YOLO_DATA.read_text())):
        yolo['test'] = 'images/holdout'
    write_yaml(YOLO_DATA, yolo)
    print(f'KITTI 划分已校验 5277 / 1218 / 986 · 本机配置已生成 {BRIDGE}', flush=True)


def yolo_run(args, parser):
    from ultralytics import YOLO

    if not YOLO_DATA.is_file():
        parser.error('请先运行 prepare')
    if args.action == 'yolo-train':
        name = f'yolov8{args.model}_i{args.imgsz}_b{args.batch}_seed666'
        source = WEIGHTS/f'yolov8{args.model}.pt'
        if (YOLO_RESULTS/name).exists():
            parser.error(f'训练名已有输出 {YOLO_RESULTS/name}')
        settings = yaml.safe_load((DATA/'configs/yolo.yaml').read_text())
        settings.pop('model')
        settings.update(data=str(YOLO_DATA), project=str(YOLO_RESULTS), imgsz=args.imgsz, batch=args.batch,
                        name=name, device=args.device)
        if not source.is_file():
            parser.error(f'请先按训练指南下载官方权重 {source}')
        model = YOLO(str(source))
        model.train(**settings)
        return
    if args.split == 'test' and 'test' not in yaml.safe_load(YOLO_DATA.read_text()):
        parser.error('最终方案确定后运行 prepare --holdout')
    if not args.weights.is_file() or args.output.exists():
        parser.error('请指定已有权重和新评估文件')
    model = YOLO(str(args.weights.resolve()))
    if dict(model.names) != dict(enumerate(CLASSES)):
        raise ValueError('评估权重的三类映射不一致')
    metrics = model.val(data=str(YOLO_DATA), split=args.split, imgsz=args.imgsz, batch=1, workers=0,
                        device=args.device, conf=.001, iou=.70, half=False, plots=False,
                        project=str(YOLO_RESULTS/'evaluation'), name=args.output.stem)
    rows = {CLASSES[int(class_id)]: {'ap50_percent': 100*float(ap50), 'ap50_95_percent': 100*float(ap)}
            for class_id, ap50, ap in zip(metrics.box.ap_class_index, metrics.box.ap50, metrics.box.ap, strict=True)}
    if set(rows) != set(CLASSES):
        raise ValueError('评估应返回完整三类别指标')
    split_file = 'holdout' if args.split == 'test' else 'val'
    summary = {'split': split_file, 'imgsz': args.imgsz, 'weights_sha256': digest(args.weights),
               'split_sha256': digest(DATA/'ImageSets'/f'{split_file}.txt'), 'class_metrics': rows}
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open('x') as stream:
        json.dump(summary, stream, indent=2)
        stream.write('\n')
    print(json.dumps(summary, indent=2), flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest='action', required=True)
    preparation = commands.add_parser('prepare')
    preparation.add_argument('--holdout', action='store_true')
    train = commands.add_parser('yolo-train')
    train.add_argument('--model', choices=('n', 's', 'm'), required=True)
    train.add_argument('--batch', type=int, choices=(1, 2, 4), default=4)
    evaluate = commands.add_parser('yolo-eval')
    evaluate.add_argument('--weights', type=Path, required=True)
    evaluate.add_argument('--split', choices=('val', 'test'), default='val')
    evaluate.add_argument('--output', type=Path, required=True)
    for command in (train, evaluate):
        command.add_argument('--imgsz', type=int, choices=(768, 1024), default=768)
        command.add_argument('--device', default='0')
    args = parser.parse_args()
    if args.action == 'prepare':
        prepare(args.holdout)
    else:
        yolo_run(args, parser)


if __name__ == '__main__':
    main()
