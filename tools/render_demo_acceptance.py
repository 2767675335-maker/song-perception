#!/usr/bin/env python3
"""Validate fresh demo JSON and render actual 3D projection beside 2D detections."""
import argparse
import json
from pathlib import Path
import sys
import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from src.utils.kitti_input import calibration
from src.utils.detection_defaults import CLASSES, DATA

COLORS = dict(zip(CLASSES, ((105, 235, 90), (80, 201, 255), (255, 170, 85)), strict=True))


def validate_objects(objects, key, threshold):
    size = 7 if key == 'box_lidar' else 4
    for obj in objects:
        values = np.asarray(obj[key], dtype=float)
        score = float(obj['score'])
        if (obj['class'] not in CLASSES or values.shape != (size,)
                or not np.isfinite(values).all() or not np.isfinite(score)
                or not threshold <= score <= 1):
            raise ValueError('类别、置信度或框数据无效')
        if key == 'box_lidar' and (values[3:6] <= 0).any():
            raise ValueError('三维框尺寸必须为正')
        if key == 'bbox_xyxy' and (values[2:] <= values[:2]).any():
            raise ValueError('二维框面积必须为正')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--input', type=Path, required=True)
    args = parser.parse_args()
    output = args.input.resolve()
    status = json.loads((output / 'status.json').read_text())
    sample = status['sample']
    if len(sample) != 6 or not sample.isdigit():
        raise ValueError('KITTI帧ID无效')
    data = DATA / 'training'
    image = cv2.imread(str(data / 'image_2' / f'{sample}.png'))
    if image is None:
        raise ValueError('图像无法读取')
    calib = calibration(data / 'calib' / f'{sample}.txt')
    panels = []
    counts = {}
    for model, key in [('pointpillars', 'box_lidar'), ('yolo', 'bbox_xyxy')]:
        folder = output / model
        manifest = json.loads((folder / 'manifest.json').read_text())
        if manifest['status'] != 'complete' or len(manifest['frames']) != 1:
            raise ValueError(f'{model} 未完成单帧推理')
        frame = manifest['frames'][0]
        result = json.loads((folder / frame['file']).read_text())
        if frame['frame_id'] != sample or result['frame_id'] != sample:
            raise ValueError('帧ID不一致')
        objects = result['objects']
        validate_objects(objects, key, manifest['score_threshold'])
        counts[model] = len(objects)
        panel = image.copy()
        for obj in objects:
            color = COLORS[obj['class']]
            if key == 'box_lidar':
                x, y, z, dx, dy, dz, angle = obj[key]
                corners = np.array([[a*dx/2, b*dy/2, c*dz/2] for c in [-1, 1] for b in [-1, 1] for a in [-1, 1]])
                co, si = np.cos(angle), np.sin(angle)
                corners = corners @ np.array([[co, -si, 0], [si, co, 0], [0, 0, 1]]).T + [x, y, z]
                rect = calib.lidar_to_rect(corners)
                for i in range(8):
                    for bit in [1, 2, 4]:
                        j = i ^ bit
                        if j <= i:
                            continue
                        a, b = rect[[i, j]].copy()
                        if a[2] <= .1 and b[2] <= .1:
                            continue
                        if a[2] <= .1:
                            a += (.1 - a[2]) / (b[2] - a[2]) * (b - a)
                        if b[2] <= .1:
                            b += (.1 - b[2]) / (a[2] - b[2]) * (a - b)
                        uv, _ = calib.rect_to_img(np.array([a, b]))
                        if not np.isfinite(uv).all():
                            raise ValueError('投影坐标无效')
                        uv = np.clip(uv, -1e6, 1e6).astype(int)
                        visible, p1, p2 = cv2.clipLine((0, 0, image.shape[1], image.shape[0]), tuple(uv[0]), tuple(uv[1]))
                        if visible:
                            cv2.line(panel, p1, p2, color, 2)
            else:
                box = np.rint(obj[key]).astype(int)
                cv2.rectangle(panel, tuple(box[:2]), tuple(box[2:]), color, 2)
        banner = np.full((45, image.shape[1], 3), 25, dtype=np.uint8)
        cv2.putText(banner, f'{model} | fresh inference | {sample} | {len(objects)} detections', (12, 29), cv2.FONT_HERSHEY_SIMPLEX, .65, (240, 240, 240), 1)
        panels.append(np.vstack([banner, panel]))
    if not cv2.imwrite(str(output / 'comparison.jpg'), np.vstack(panels)):
        raise OSError('无法保存对比图')
    (output / 'index.html').write_text('<!doctype html><html lang="zh-CN"><meta charset="utf-8"><title>统一入口验收</title><h1>同帧三类别推理结果</h1><p>上方为 PointPillars 三维框投影，下方为 YOLOv8n 二维框。汽车用绿色，行人用黄色，骑行者用蓝色。本页用于验收推理和导出链路。</p><img style="max-width:100%" src="comparison.jpg"></html>', encoding='utf-8')
    (output / 'output_validation.json').write_text(json.dumps({'passed': True, 'sample': sample, 'detections': counts}, indent=2))
    print('[output validation]', counts)


if __name__ == '__main__':
    main()
