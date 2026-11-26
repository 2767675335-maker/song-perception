#!/usr/bin/env python3
"""Save three-class camera predictions for the paired KITTI evaluation splits."""
import argparse
import json
from pathlib import Path

import torch
from ultralytics import YOLO

from build_perception_demo import CLASSES, DATA, WEIGHTS, digest


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    if args.output.exists():
        parser.error('Specify a new prediction directory')
    torch.set_num_threads(4)
    model = YOLO(str(WEIGHTS))
    if model.names != dict(enumerate(CLASSES)):
        raise ValueError('Unexpected class order')
    args.output.mkdir()
    for split in ('val', 'holdout'):
        ids = (DATA/'ImageSets'/f'{split}.txt').read_text().split()
        frames = {}
        for index, frame in enumerate(ids, 1):
            source = DATA/'training/image_2'/f'{frame}.png'
            boxes = model.predict(str(source), imgsz=768, conf=.10, iou=.7, device='cpu', verbose=False)[0].boxes
            frames[frame] = [{'category': int(label), 'score': score, 'bbox': coords}
                             for label, score, coords in zip(boxes.cls.tolist(), boxes.conf.tolist(), boxes.xyxy.tolist(), strict=True)]
            if index in (1, len(ids)) or index % 100 == 0:
                print(f'[camera] {split} {index}/{len(ids)}', flush=True)
        result = {'split': split, 'weights_sha256': digest(WEIGHTS), 'imgsz': 768, 'frames': frames}
        with (args.output/f'{split}.json').open('x') as out:
            json.dump(result, out, allow_nan=False, separators=(',', ':'))
            out.write('\n')


if __name__ == '__main__':
    main()
