#!/usr/bin/env python3
"""Fine-tune YOLOv8n at two resolutions and compare both on the same KITTI validation frames."""
import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import torch
from ultralytics import YOLO
import yaml

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT/'data/processed/kitti_three_class_seed666'
OUTPUT = ROOT/'outputs/three_class'
CHECKPOINT = OUTPUT/'yolo/yolov8n_3class_drive_seed666/weights/best.pt'
CLASSES = ['Car', 'Pedestrian', 'Cyclist']
SEED = 666


def split_ids(split, manifest):
    path = DATA/'ImageSets'/f'{split}.txt'
    content = path.read_bytes()
    if hashlib.sha256(content).hexdigest() != manifest['split_sha256'][split]:
        raise ValueError(f'Unexpected {split} split')
    return content.decode().split()


def dataset_yaml(folder, train_ids, val_ids):
    for split, frames in (('train', train_ids), ('val', val_ids)):
        for kind, extension in (('images', '.png'), ('labels', '.txt')):
            directory = folder/kind/split
            directory.mkdir(parents=True)
            for frame in frames:
                filename = frame+extension
                source = DATA/'yolo'/kind/split/filename
                if not source.is_file():
                    raise FileNotFoundError(source)
                (directory/filename).symlink_to(source.resolve())
    path = folder/'data.yaml'
    path.write_text(yaml.safe_dump({'path': str(folder), 'train': 'images/train',
                                    'val': 'images/val', 'names': dict(enumerate(CLASSES))}))
    return path


def evaluate(path, dataset, directory, pixels):
    model = YOLO(str(path))
    if model.names != dict(enumerate(CLASSES)):
        raise ValueError('Unexpected three-class label mapping')
    result = model.val(data=str(dataset), device='cpu', imgsz=pixels, batch=4, workers=0,
                       plots=False, conf=.001, iou=.70, project=str(directory), name=f'val_{pixels}')
    rows = {CLASSES[int(index)]: {'ap50': 100*float(ap50), 'ap50_95': 100*float(ap)}
            for index, ap50, ap in zip(result.box.ap_class_index, result.box.ap50, result.box.ap, strict=True)}
    if set(rows) != set(CLASSES):
        raise ValueError('Validation must cover all three classes')
    return rows


def save_report(path, report):
    temporary = path.with_suffix('.partial')
    temporary.write_text(json.dumps(report, indent=2, allow_nan=False)+'\n')
    temporary.replace(path)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    output = args.output.resolve()
    if OUTPUT not in output.parents or output.exists():
        parser.error('Use a new directory in outputs/three_class')
    torch.set_num_threads(4)
    manifest = json.loads((DATA/'experiment.json').read_text())
    train, val = (split_ids(split, manifest) for split in ('train', 'val'))
    positive = np.array([any(line.startswith('1 ') for line in
                             (DATA/'yolo/labels/train'/f'{frame}.txt').read_text().splitlines()) for frame in train])
    rng = np.random.default_rng(SEED)
    indexes = np.r_[rng.choice(np.flatnonzero(positive), 64, replace=False),
                    rng.choice(np.flatnonzero(~positive), 64, replace=False)]
    selected = [train[i] for i in sorted(indexes)]
    if set(selected).intersection(val):
        raise ValueError('Training and validation overlap')
    small_val = [val[i] for i in np.linspace(0, len(val)-1, 80, dtype=int)]
    training_data = dataset_yaml(output/'training_data', selected, small_val)
    validation_data = dataset_yaml(output/'validation_data', selected, val)
    settings = dict(epochs=2, batch=4, workers=0, device='cpu', seed=SEED, deterministic=True,
                    amp=False, cache=False, optimizer='AdamW', lr0=.0003, lrf=.10, warmup_epochs=0.,
                    close_mosaic=0, mosaic=0., plots=False, patience=100, freeze=0, val=False)
    report = {'scope': 'CPU fine-tuning pilot from a common trained YOLOv8n checkpoint',
              'source_checkpoint_sha256': hashlib.sha256(CHECKPOINT.read_bytes()).hexdigest(),
              'training_frames': selected, 'validation_frames': len(val), 'validation_imgsz': 768,
              'validation_sha256': manifest['split_sha256']['val'], 'training_settings': settings, 'runs': {}}
    report_path = output/'comparison.json'
    for pixels in (768, 1024):
        name = f'train_{pixels}'
        print(f'[train] {pixels}', flush=True)
        model = YOLO(str(CHECKPOINT))
        model.train(data=str(training_data), imgsz=pixels, project=str(output), name=name, **settings)
        del model
    sources = {'baseline': CHECKPOINT, **{f'train_{pixels}': output/f'train_{pixels}/weights/last.pt'
                                          for pixels in (768, 1024)}}
    for name, source in sources.items():
        print(f'[validate] {name} on {len(val)} frames at 768 pixels', flush=True)
        report['runs'][name] = {'weights': str(source.relative_to(ROOT)),
                                 'metrics_percent': evaluate(source, validation_data, output/name, 768)}
        save_report(report_path, report)
    report['fixed_1024_evaluation'] = {}
    for name in ('baseline', 'train_1024'):
        print(f'[validate] {name} on {len(val)} frames at 1024 pixels', flush=True)
        report['fixed_1024_evaluation'][name] = evaluate(sources[name], validation_data, output/name, 1024)
        save_report(report_path, report)


if __name__ == '__main__':
    main()
