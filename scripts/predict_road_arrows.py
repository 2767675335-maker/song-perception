#!/usr/bin/env python3
"""Predict Arrow boxes from a Song image copy with fixed full-image preprocessing."""
import argparse
from datetime import datetime
import hashlib
import json
import os
from pathlib import Path
import sys

import cv2

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT/'tools'))
from evaluate_arrow_yolo_pilot import sparse_full_image_input, restore_full_image_detections, draw_result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--input', required=True, type=Path, help='Image copy inside Song')
    parser.add_argument('--checkpoint', type=Path, default=ROOT/'outputs/road_training/yolov8n_arrow_sparse_v2/train/weights/last.pt')
    parser.add_argument('--output', type=Path)
    parser.add_argument('--device', choices=['auto', 'cpu', 'cuda'], default='auto')
    args = parser.parse_args()
    source = args.input.resolve()
    output = (args.output or ROOT/'outputs/road_arrow_predictions'/datetime.now().strftime('%Y%m%d-%H%M%S-%f')).resolve()
    if ROOT not in source.parents or not source.is_file():
        parser.error('Use an image copy inside Song; no company source input')
    if (ROOT/'outputs').resolve() not in output.parents or output.exists():
        parser.error('Use a new output directory under Song/outputs')
    checkpoint = args.checkpoint.resolve()
    if not checkpoint.is_file():
        parser.error('Missing local detector checkpoint')
    run = checkpoint.parents[2]
    metadata = json.loads((run/'inference_preprocessing.json').read_text())
    if (metadata.get('type') != 'full_frame_area_resize_center_pad' or metadata.get('imgsz') not in (320, 640)
            or metadata.get('fill') != 114 or metadata.get('manual_roi') is not None):
        parser.error('Unsupported preprocessing protocol')
    os.environ['YOLO_CONFIG_DIR'] = str(run/'ultralytics_config')
    os.environ['YOLO_OFFLINE'] = 'true'
    import torch
    from ultralytics import YOLO
    torch.set_num_threads(2)
    device = 'cuda' if args.device == 'auto' and torch.cuda.is_available() else ('cpu' if args.device == 'auto' else args.device)
    if device == 'cuda' and not torch.cuda.is_available():
        parser.error('CUDA is not available')
    model = YOLO(str(checkpoint))
    if model.names != {0: 'Arrow'}:
        parser.error('Checkpoint classes differ from Arrow detector')
    raw = source.read_bytes()
    import numpy as np
    original = cv2.imdecode(np.frombuffer(raw, np.uint8), cv2.IMREAD_COLOR)
    if original is None:
        parser.error('Cannot decode input image')
    canvas, ratios, padding = sparse_full_image_input(original, metadata['imgsz'])
    result = model.predict(canvas, device=device, imgsz=metadata['imgsz'], conf=.25, iou=.7,
                           max_det=100, rect=False, augment=False, save=False, verbose=False)[0]
    detections, discarded = restore_full_image_detections(
        result.boxes.xyxy.cpu().tolist(), result.boxes.conf.cpu().tolist(), ratios, padding, original.shape[:2])
    report = {'schema': 'song_yolo_road_arrow_prediction_v1', 'input': str(source),
              'image_sha256': hashlib.sha256(raw).hexdigest(), 'native_size': list(original.shape[1::-1]),
              'checkpoint_sha256': hashlib.sha256(checkpoint.read_bytes()).hexdigest(), 'device': device,
              'preprocessing': metadata, 'score_threshold': .25, 'threshold_calibrated': False,
              'box_format': 'xyxy native image pixels', 'detections': detections,
              'discarded_padding_only_boxes': discarded, 'ground_truth_used': False,
              'direction_output_available': False, 'class_scope': 'road-surface arrow region only',
              'independent_accuracy': None, 'formal_training_ready': False,
              'limits': 'Small development pilot; no verified new-scene recall or direction classification. Zero boxes can be missed detections.'}
    output.mkdir(parents=True)
    draw_result(original, detections, output/'prediction.jpg', 'YOLOv8n路面箭头试验')
    (output/'prediction.json').write_text(json.dumps(report, ensure_ascii=False, indent=2)+'\n')
    print(f'[prediction] {len(detections)} Arrow boxes; {device}; no direction output')
    print(output/'prediction.jpg')
    print(output/'prediction.json')


if __name__ == '__main__':
    main()
