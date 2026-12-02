#!/usr/bin/env python3
"""Save three-class camera predictions for the paired KITTI evaluation splits."""
import argparse
import json
from pathlib import Path
import pickle

import torch
from ultralytics import YOLO

from build_perception_demo import CLASSES, DATA, ROOT, WEIGHTS, digest


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--holdout-frames', nargs='+', help='Run only the specified KITTI holdout frames')
    parser.add_argument('--train-proposals', type=Path, help='Run the KITTI training frames listed in a local proposal cache')
    parser.add_argument('--imgsz', type=int, default=768, help='YOLO input size, a positive multiple of 32')
    parser.add_argument('--weights', type=Path, default=WEIGHTS)
    parser.add_argument('--device', default='cpu')
    parser.add_argument('--conf', type=float, default=.10, help='Minimum score to retain in the cache')
    parser.add_argument('--split', choices=('val', 'holdout'), help='Export a single complete evaluation split')
    args = parser.parse_args()
    if args.output.exists():
        parser.error('Specify a new prediction directory')
    if args.imgsz < 32 or args.imgsz % 32:
        parser.error('Image size must be a positive multiple of 32')
    if not 0 < args.conf <= 1:
        parser.error('Use a confidence threshold in (0, 1]')
    requested = args.holdout_frames
    if args.split and (requested or args.train_proposals):
        parser.error('--split selects a complete evaluation split')
    if not args.weights.is_file():
        parser.error('Use an existing local YOLO checkpoint')
    train_rows = None
    if args.train_proposals:
        path = args.train_proposals.resolve()
        if requested or ROOT/'outputs/three_class' not in path.parents:
            parser.error('Use a local Song training proposal cache, without --holdout-frames')
        train_rows = pickle.loads(path.read_bytes())
        training = set((DATA/'ImageSets/train.txt').read_text().split())
        ids = [row['frame_id'] for row in train_rows]
        if not ids or len(set(ids)) != len(ids) or not set(ids) <= training:
            parser.error('Proposal cache must contain distinct KITTI training frames')
    if requested:
        holdout = set((DATA/'ImageSets/holdout.txt').read_text().split())
        if len(requested) != len(set(requested)) or not set(requested) <= holdout:
            parser.error('Specify distinct KITTI holdout frame IDs')
    torch.set_num_threads(4)
    model = YOLO(str(args.weights))
    if set(model.names) != set(range(len(CLASSES))) or set(model.names.values()) != set(CLASSES):
        raise ValueError('Unexpected class order')
    categories = {index: CLASSES.index(name) for index, name in model.names.items()}
    args.output.mkdir()
    if train_rows is not None:
        splits = ('train',)
    elif requested:
        splits = ('holdout',)
    else:
        splits = (args.split,) if args.split else ('val', 'holdout')
    for split in splits:
        ids = ([row['frame_id'] for row in train_rows] if train_rows is not None
               else requested or (DATA/'ImageSets'/f'{split}.txt').read_text().split())
        frames = {}
        for index, frame in enumerate(ids, 1):
            if train_rows is not None and not len(train_rows[index-1]['name']):
                frames[frame] = []
                continue
            source = DATA/'training/image_2'/f'{frame}.png'
            boxes = model.predict(str(source), imgsz=args.imgsz, conf=args.conf, iou=.7, device=args.device, verbose=False)[0].boxes
            frames[frame] = [{'category': categories[int(label)], 'score': score, 'bbox': coords}
                             for label, score, coords in zip(boxes.cls.tolist(), boxes.conf.tolist(), boxes.xyxy.tolist(), strict=True)]
            if index in (1, len(ids)) or index % 100 == 0:
                print(f'[camera] {split} {index}/{len(ids)}', flush=True)
        result = {'split': split, 'weights_sha256': digest(args.weights), 'imgsz': args.imgsz,
                  'confidence_floor': args.conf, 'nms_iou': .70, 'frames': frames}
        with (args.output/f'{split}.json').open('x') as out:
            json.dump(result, out, allow_nan=False, separators=(',', ':'))
            out.write('\n')


if __name__ == '__main__':
    main()
