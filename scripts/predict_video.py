#!/usr/bin/env python3
"""Annotate a local road video with Song's 2D detector and lane baseline."""
import argparse
from collections import Counter
import hashlib
import json
import math
import os
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
from time import perf_counter


ROOT = Path(__file__).resolve().parents[1]
OUTPUTS = ROOT / 'outputs/video_perception'
WEIGHTS = ROOT / 'outputs/three_class/yolo/yolov8s_3class_1024_amp_seed666/weights/best.pt'
CLASSES = ('Car', 'Pedestrian', 'Cyclist')
COLORS = ((230, 191, 66), (116, 134, 247), (100, 230, 172))
IMAGE_SIZE = 1024
CONFIDENCE = .25


def fingerprint(path):
    checksum = hashlib.sha256()
    with path.open('rb') as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b''):
            checksum.update(chunk)
    return checksum.hexdigest()


def draw_annotations(cv2, np, frame, detections, lanes, layers):
    overlay = frame.copy()
    if 'lanes' in layers:
        for line in lanes:
            cv2.polylines(overlay, [np.rint(line).astype(np.int32)], False, (47, 241, 252), 2, cv2.LINE_AA)
    if 'objects' in layers:
        for row in detections:
            x1, y1, x2, y2 = map(round, row['bbox_xyxy'])
            color = COLORS[CLASSES.index(row['class'])]
            cv2.rectangle(overlay, (x1, y1), (x2, y2), color, 2)
            label = f"{row['class']} {row['confidence']:.2f}"
            (width, height), _ = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, .48, 1)
            y = max(height + 5, y1)
            cv2.rectangle(overlay, (x1, y - height - 5), (x1 + width + 7, y + 2), color, -1)
            cv2.putText(overlay, label, (x1 + 3, y - 2), cv2.FONT_HERSHEY_SIMPLEX, .48, (22, 26, 27), 1, cv2.LINE_AA)
    return overlay


def annotate(source, output, progress, device='cpu', lane_method='auto'):
    import cv2
    import numpy as np
    import torch

    # Keep third-party settings inside Song for both local entry points.
    os.environ.setdefault('YOLO_CONFIG_DIR', str(OUTPUTS / '.ultralytics'))
    os.environ.setdefault('MPLCONFIGDIR', str(OUTPUTS / '.matplotlib'))
    from ultralytics import YOLO

    sys.path.insert(0, str(ROOT))
    if lane_method == 'auto':
        from src.models.lane_mapillary import resolve_default_model_dir
        lane_method = 'adaptive' if resolve_default_model_dir().is_dir() else 'clrernet'
    if lane_method == 'adaptive':
        from src.models.lane_adaptive import AdaptiveLaneDetector
        lane_detector = AdaptiveLaneDetector(device=device if device != 'cpu' else None)
        detect_lanes = lambda img: [ln['points'] for ln in lane_detector.detect(img)['lines']]
        lane_label = 'AdaptiveLaneDetector (Mapillary Sem+Pan by day, CLRerNet DLA-34 by night)'
    elif lane_method == 'mapillary':
        from src.models.lane_mapillary import MapillaryEnsembleLaneDetector, resolve_default_panoptic_dir
        lane_detector = MapillaryEnsembleLaneDetector(device=device if device != 'cpu' else None)
        detect_lanes = lambda img: [ln['points'] for ln in lane_detector.detect(img)['lines']]
        lane_label = (
            'Mask2Former-Swin-Large Semantic+Panoptic (Mapillary Vistas ID 24)'
            if resolve_default_panoptic_dir() is not None
            else 'Mask2Former-Swin-Large (Mapillary Vistas ID 24 + semantic anti-curb/rail guard)'
        )
    elif lane_method == 'clrernet':
        from src.models.lane_clrernet import ClrernetLaneDetector
        lane_detector = ClrernetLaneDetector()
        detect_lanes = lambda img: lane_detector.detect(img)['lines']
        lane_label = 'CLRerNet DLA-34 (road_focus) + YOLOv8s-seg mask + paint trim'
    elif lane_method == 'geometry':
        from src.models.lane_geometry import detect_lane_geometry
        lane_detector = None
        detect_lanes = lambda img: detect_lane_geometry(img)['lines']
        lane_label = 'Song image geometry baseline'
    else:
        raise ValueError(f'Unsupported lane_method: {lane_method}')

    torch.set_num_threads(4)
    cv2.setNumThreads(2)
    capture = cv2.VideoCapture(str(source))
    writers = {}
    try:
        if not capture.isOpened():
            raise ValueError('无法读取视频，请检查文件格式或重新导出。')
        fps = capture.get(cv2.CAP_PROP_FPS)
        if not math.isfinite(fps) or fps <= 0:
            raise ValueError('无法读取视频帧率。')
        total = capture.get(cv2.CAP_PROP_FRAME_COUNT)
        total = int(total) if math.isfinite(total) and total > 0 else None
        ok, frame = capture.read()
        if not ok:
            raise ValueError('视频没有可解码的画面。')
        height, width = frame.shape[:2]
        padded = (width + width % 2, height + height % 2)
        model = YOLO(str(WEIGHTS))
        if model.names != dict(enumerate(CLASSES)):
            raise ValueError('二维权重的类别与项目配置不符。')
        for view in ('annotated', 'objects', 'lanes'):
            writers[view] = cv2.VideoWriter(str(output / f'{view}.webm'),
                                           cv2.VideoWriter_fourcc(*'VP80'), fps, padded)
            if not writers[view].isOpened():
                raise OSError('当前 OpenCV 环境无法编码 WebM。')
        seen = Counter({name: 0 for name in CLASSES})
        lane_total = 0
        number = 0
        started = perf_counter()
        with (output / 'frames.jsonl').open('w', encoding='utf-8') as stream:
            while ok:
                step = perf_counter()
                if frame.shape[:2] != (height, width):
                    raise ValueError('视频中途更改了画面分辨率。')
                result, = model.predict(frame, device=device, imgsz=IMAGE_SIZE, conf=CONFIDENCE,
                                        iou=.70, max_det=300, verbose=False)
                objects = [{'class': CLASSES[int(category)], 'confidence': confidence, 'bbox_xyxy': box}
                           for box, confidence, category in zip(result.boxes.xyxy.cpu().tolist(),
                                                               result.boxes.conf.cpu().tolist(),
                                                               result.boxes.cls.cpu().tolist(), strict=True)]
                lines = [line['points'] if isinstance(line, dict) else line for line in detect_lanes(frame)]
                frame_counts = Counter(item['class'] for item in objects)
                seen.update(frame_counts)
                lane_total += len(lines)
                for view, layers in (
                        ('annotated', ('objects', 'lanes')), ('objects', ('objects',)), ('lanes', ('lanes',))):
                    overlay = draw_annotations(cv2, np, frame, objects, lines, layers)
                    writers[view].write(cv2.copyMakeBorder(
                        overlay, 0, height % 2, 0, width % 2, cv2.BORDER_REPLICATE))
                elapsed_ms = (perf_counter() - step) * 1000
                stream.write(json.dumps({'frame_index': number, 'timestamp_s': number / fps,
                                         'frame_ms': elapsed_ms, 'objects': objects, 'lanes': lines}) + '\n')
                number += 1
                progress({'phase': 'processing', 'frames': number, 'expected_frames': total,
                          'processing_fps': number / (perf_counter() - started), 'frame_ms': elapsed_ms,
                          'class_counts': dict(seen), 'lane_segments': lane_total})
                ok, frame = capture.read()
        if total is not None and number < total:
            raise ValueError(f'视频提前结束，读到 {number} 帧，容器标记为 {total} 帧。')
    finally:
        capture.release()
        for writer in writers.values():
            writer.release()
    duration = perf_counter() - started
    progress({'phase': 'verifying'})
    for view in writers:
        reader = cv2.VideoCapture(str(output / f'{view}.webm'))
        try:
            frames = 0
            while (decoded := reader.read())[0]:
                if decoded[1].shape[1::-1] != padded:
                    raise ValueError('导出视频尺寸校验失败。')
                frames += 1
        finally:
            reader.release()
        if frames != number:
            raise ValueError(f'导出视频帧数校验失败：{view} {frames}/{number}。')
    summary = {'frames': number, 'input_size': [width, height], 'output_size': list(padded),
               'playback_fps': fps, 'processing_fps': number / duration,
               'class_counts': dict(seen), 'lane_segments': lane_total, 'object_confidence_threshold': CONFIDENCE,
               'weights_sha256': fingerprint(WEIGHTS), 'input_sha256': fingerprint(source),
               'object_model': 'YOLOv8s@1024', 'lane_method': lane_label,
               'clrernet_weights_sha256': getattr(lane_detector, 'clrernet_weights_sha256', None) if lane_detector else None,
               'vehicle_weights_sha256': getattr(lane_detector, 'vehicle_weights_sha256', None) if lane_detector else None,
               'device': device, 'audio': 'omitted', 'timestamp_basis': 'decoded frame index / nominal input FPS',
               'views': {view: f'{view}.webm' for view in writers}}
    (output / 'summary.json').write_text(json.dumps(summary, indent=2) + '\n', encoding='utf-8')
    return summary


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('input', type=Path)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--device', default='cpu')
    parser.add_argument('--lane-method', choices=('clrernet', 'geometry'), default='clrernet')
    args = parser.parse_args()
    source = args.input.resolve()
    output = args.output.resolve()
    if not source.is_file() or output.parent != OUTPUTS or output.exists():
        parser.error('请提供现有视频和 outputs/video_perception 下的新目录。')
    OUTPUTS.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=OUTPUTS) as folder:
        result = Path(folder) / 'result'
        result.mkdir()
        summary = annotate(source, result, lambda event: print(json.dumps(event, ensure_ascii=False), flush=True),
                           args.device, lane_method=args.lane_method)
        result.rename(output)
    print(json.dumps(summary, ensure_ascii=False, indent=2))


if __name__ == '__main__':
    main()
