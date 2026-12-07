#!/usr/bin/env python3
"""Run the COCO RF-DETR Nano checkpoint on Song KITTI images."""
import argparse
import hashlib
from importlib.metadata import version
import json
import os
from pathlib import Path
from tempfile import TemporaryDirectory


ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT/'data/processed/kitti_three_class_seed666'
CLASSES = ('Car', 'Pedestrian', 'Cyclist')
COCO_TO_SONG = {1: 1, 3: 0}
SCORE_FLOOR = .05
DISPLAY_SCORE = .25


def select_frames():
    groups = {'20–<40 m': [], 'without pedestrian labels': []}
    validation = (DATA/'ImageSets/val.txt').read_text().split()
    for frame in validation:
        lines = (DATA/'training/label_2'/f'{frame}.txt').read_text().splitlines()
        labels = [line.split() for line in lines if line.strip()]
        people = [row for row in labels if row[0] == 'Pedestrian']
        if any(float(row[7])-float(row[5]) > 25 and int(row[2]) <= 1
               and float(row[1]) <= .30 and 20 <= float(row[13]) < 40 for row in people):
            groups['20–<40 m'].append(frame)
        elif not people:
            groups['without pedestrian labels'].append(frame)

    selected = []
    for group, count in (('20–<40 m', 12), ('without pedestrian labels', 4)):
        frames = groups[group]
        if len(frames) < count:
            raise ValueError(f'Not enough KITTI validation frames in {group}')
        for i in range(count):
            frame = frames[i*(len(frames)-1)//(count-1)]
            path = DATA/'training/image_2'/f'{frame}.png'
            if not path.is_file():
                raise FileNotFoundError(path)
            selected.append({'frame_id': frame, 'group': group, 'image': str(path.relative_to(ROOT))})
    return selected


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--dry-run', action='store_true', help='Check the KITTI sample without loading the model')
    parser.add_argument('--split', choices=('val',), help='Export the complete validation set as a prediction cache')
    parser.add_argument('--conf', type=float, default=SCORE_FLOOR, help='Retain detections above this score')
    parser.add_argument('--weights', type=Path, help='Use a local official Nano COCO checkpoint')
    parser.add_argument('--output', type=Path, default=ROOT/'outputs/three_class/rf_detr_nano_smoke')
    args = parser.parse_args()
    if not 0 < args.conf < 1:
        parser.error('--conf must be in (0, 1)')
    if args.split:
        ids = (DATA/'ImageSets'/f'{args.split}.txt').read_text().split()
        if len(ids) != 1218 or len(set(ids)) != len(ids):
            parser.error('The ordered validation split must have 1,218 distinct frames')
        frames = [{'frame_id': frame, 'image': str((DATA/'training/image_2'/f'{frame}.png').relative_to(ROOT))}
                  for frame in ids]
    else:
        frames = select_frames()
    if args.dry_run:
        print(json.dumps({'split': 'val', 'complete_split': bool(args.split), 'frames': frames},
                         ensure_ascii=False, indent=2))
        return
    output = args.output.resolve()
    if ROOT/'outputs' not in output.parents or output.exists():
        parser.error('Use a new output directory under Song/outputs')
    weights = args.weights.resolve() if args.weights else None
    if weights is not None and not weights.is_file():
        parser.error('--weights must point to an existing official Nano COCO checkpoint')

    cache = ROOT/'outputs/.rf_detr_cache'
    os.environ['CUDA_VISIBLE_DEVICES'] = '-1'
    os.environ['XDG_CACHE_HOME'] = str(cache)
    os.environ['TORCH_HOME'] = str(cache/'torch')
    os.environ['RF_HOME'] = str(cache)
    try:
        from rfdetr import RFDETRNano
    except ModuleNotFoundError as error:
        if error.name != 'rfdetr':
            raise
        parser.error('The RF-DETR package is unavailable in this Python environment')
    import torch
    from PIL import Image, ImageDraw

    torch.set_num_threads(4)
    cache.mkdir(parents=True, exist_ok=True)
    cwd = Path.cwd()
    try:
        os.chdir(cache)
        detector = (
            RFDETRNano(pretrain_weights=str(weights), device='cpu')
            if weights is not None else RFDETRNano(device='cpu')
        )
    finally:
        os.chdir(cwd)
    output.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=output.parent, prefix='.rf-detr-') as temporary:
        stage = Path(temporary)/'results'
        stage.mkdir()
        predictions = {}
        for index, record in enumerate(frames, 1):
            with Image.open(ROOT/record['image']) as original:
                image = original.convert('RGB')
            detections = detector.predict(image, threshold=args.conf)
            draw = None if args.split else ImageDraw.Draw(image)
            edge_offset = 0 if args.split else 1
            boxes = []
            for box, score, class_id in zip(
                    detections.xyxy, detections.confidence, detections.class_id, strict=True):
                category = COCO_TO_SONG.get(int(class_id))
                if category is None:
                    continue
                x1, y1, x2, y2 = map(float, box)
                coords = (max(0., x1), max(0., y1),
                          min(image.width-edge_offset, x2), min(image.height-edge_offset, y2))
                if coords[0] >= coords[2] or coords[1] >= coords[3]:
                    continue
                boxes.append({'category': category, 'bbox': coords, 'score': float(score)})
                if draw is not None and score >= DISPLAY_SCORE:
                    label = CLASSES[category]
                    color = '#fde047' if label == 'Pedestrian' else '#22d3ee'
                    draw.rectangle(coords, outline=color, width=3)
                    draw.text((coords[0]+2, max(0., coords[1]-15)), f'{label} {score:.2f}',
                              fill=color, stroke_width=1, stroke_fill='black')
            frame = record['frame_id']
            predictions[frame] = boxes
            if draw is not None:
                image.save(stage/f'{frame}.jpg', quality=92)
            if not args.split or index in (1, len(frames)) or index % 100 == 0:
                print(f"[RF-DETR] {index}/{len(frames)} {record['frame_id']} · {len(boxes)} boxes", flush=True)
        checkpoint = weights or (cache/'rf-detr-nano.pth')
        weights_sha256 = None
        if checkpoint.is_file():
            digest = hashlib.sha256()
            with checkpoint.open('rb') as stream:
                for block in iter(lambda: stream.read(1024*1024), b''):
                    digest.update(block)
            weights_sha256 = digest.hexdigest()
        report = {'model': 'RF-DETR Nano COCO', 'library_version': version('rfdetr'),
                  'weights_sha256': weights_sha256, 'device': 'cpu',
                  'split': 'val', 'complete_split': bool(args.split), 'confidence_floor': args.conf,
                  'imgsz': detector.model_config.resolution, 'nms_iou': None, 'frames': predictions}
        if not args.split:
            report.update(display_threshold=DISPLAY_SCORE, sample=frames)
        (stage/'predictions.json').write_text(json.dumps(report, ensure_ascii=False, indent=2, allow_nan=False)+'\n')
        stage.rename(output)
    print(output, flush=True)


if __name__ == '__main__':
    main()
