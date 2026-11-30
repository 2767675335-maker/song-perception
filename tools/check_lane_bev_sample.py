#!/usr/bin/env python3
"""Evaluate sparse visible lane paint on the local November BEV survey sample."""
import argparse
from dataclasses import asdict, replace
from hashlib import sha256
import json
from pathlib import Path
import sys

import cv2
import numpy as np

from evaluate_lane_drafts import ROOT, known_lane_coverage

sys.path.insert(0, str(ROOT))
from src.models.lane_geometry import (PREVIOUS_LANE_CONFIG, SHORT_FRAGMENT_CONFIG,
                                      detect_lane_geometry, draw_lane_geometry)

SOURCE = ROOT/'data/processed/lane_bev_sample_1126'
REPORTS = ROOT/'outputs/road_training'
SIZE = (960, 540)
TOLERANCE = 8


def trace(image, lines, color, width=1):
    for line in lines:
        cv2.polylines(image, [np.asarray(line, np.int32)], False, color, width)


def measure(lines, reference):
    label = np.full(SIZE[::-1], 255, dtype=np.uint8)
    trace(label, reference, 1)
    return known_lane_coverage(lines, label, TOLERANCE)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--compare-short-fragments', action='store_true',
                        help='Compare the original geometry settings with guarded short-marking detection')
    args = parser.parse_args()
    output = args.output.resolve()
    if output.parent != REPORTS or output.exists():
        parser.error('Use a new directory under Song/outputs/road_training')
    manifest_path = SOURCE/'manifest.json'
    reference_path = SOURCE/'visible_lane_review.json'
    manifest = json.loads(manifest_path.read_text())
    reviewed = json.loads(reference_path.read_text())
    if set(reviewed) != {str(row['keyframe_index']) for row in manifest['frames']}:
        raise ValueError('The visible paint review must match all sampled frames')
    for item in manifest['files']:
        path = (SOURCE/item['path']).resolve()
        if SOURCE not in path.parents or sha256(path.read_bytes()).hexdigest() != item['sha256']:
            raise ValueError(f'Sample file differs from the manifest: {item["path"]}')
    annotation = json.loads((SOURCE/'result/bev/labeler_output/label_output.json').read_text())
    topology = annotation['road_topology']
    current = PREVIOUS_LANE_CONFIG
    previous = replace(current, refine_outer_lane_geometry=False)
    method_labels = ('上一版几何检测', '当前几何检测')
    if args.compare_short_fragments:
        previous, current = current, SHORT_FRAGMENT_CONFIG
        method_labels = ('原几何检测', '带涂装检查的短线段检测')
    records, renders = [], {}
    for row in manifest['frames']:
        frame = str(row['keyframe_index'])
        image_path = SOURCE/row['image']
        image = cv2.imread(str(image_path))
        if image is None or image.shape[:2] != (1080, 1920):
            raise ValueError(f'Unexpected front camera dimensions for frame {frame}')
        image = cv2.resize(image, SIZE, interpolation=cv2.INTER_AREA)
        ref = reviewed[frame]
        overlay = image.copy()
        trace(overlay, ref['paint'], (65, 240, 55), 2)
        trace(overlay, ref['negative'], (220, 55, 220), 2)
        renders[f'{frame}_reference.jpg'] = overlay
        results = {}
        for name, config in (('current', current), ('previous', previous)):
            result = detect_lane_geometry(image, config)
            lines = result['lines']
            results[name] = {'lines': lines, 'paint': measure(lines, ref['paint']),
                             'interference': measure(lines, ref['negative'])}
            if name == 'current' or lines != results['current']['lines']:
                renders[f'{frame}_{name}.jpg'] = draw_lane_geometry(image, result)
        records.append({'frame': frame, 'image': row['image'], 'reference': ref, **results})

    scores = {version: {category: {field: sum(row[version][category][field] for row in records)
                        for field in ('known_positive_pixels', 'covered_known_positive_pixels')}
                        for category in ('paint', 'interference')}
              for version in ('previous', 'current')}
    report = {'source_clip': manifest['source_clip'], 'frames': records, 'totals': scores,
              'topology_boundaries': len(topology['boundaries']),
              'explicit_lane_line_objects': len(annotation['laneline_areas']) + len(topology['lanelines']),
              'manifest_sha256': sha256(manifest_path.read_bytes()).hexdigest(),
              'review_sha256': sha256(reference_path.read_bytes()).hexdigest(),
              'detector_sha256': sha256((ROOT/'src/models/lane_geometry.py').read_bytes()).hexdigest(),
              'input_size': SIZE, 'tolerance_pixels': TOLERANCE,
              'configurations': {'previous': asdict(previous), 'current': asdict(current)},
              'scope': 'Sparse paint and interference traces checked visually on one locally copied clip. BEV projection is a diagnostic only.'}
    output.mkdir()
    for name, pixels in renders.items():
        if not cv2.imwrite(str(output/name), pixels):
            raise OSError(f'Unable to write {name}')
    (output/'report.json').write_text(json.dumps(report, ensure_ascii=False, indent=2)+'\n')
    cards = []
    for row in records:
        frame = row['frame']
        counts = [row[version]['paint']['covered_known_positive_pixels'] for version in ('previous', 'current')]
        total = row['current']['paint']['known_positive_pixels']
        variants = [('reference', '可见标线与干扰参考')]
        if row['previous']['lines'] == row['current']['lines']:
            variants.append(('current', '两版检测结果'))
        else:
            variants.extend((('previous', method_labels[0]), ('current', method_labels[1])))
        panels = ''.join(f'<figure><figcaption>{label}</figcaption><img src="{frame}_{name}.jpg" '
                         f'alt="{label}" loading="lazy"></figure>' for name, label in variants)
        cards.append(f'<section><h2>帧 {frame}</h2><p>标线覆盖 {counts[0]} → {counts[1]} / {total} 像素</p>'
                     f'<div class="grid">{panels}</div></section>')
    page = '''<!doctype html><html lang="zh-CN"><meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1"><title>11 月 26 日路段车道线复核</title>
<style>
body{font:17px/1.6 system-ui;max-width:1440px;margin:24px auto;padding:0 20px;color:#17233b}
section{border-top:1px solid #dce4ed}.grid{display:grid;grid-template-columns:repeat(3,1fr);gap:12px}
figure{margin:0}img{display:block;width:100%;height:auto}
@media(max-width:760px){.grid{grid-template-columns:1fr}}
</style><h1>11 月 26 日路段车道线复核</h1>
<p>以 960×540 前视画面复核 6 帧。绿色为可见涂装参考，紫色为车身、车头和斑马线等干扰参考。覆盖计算采用 8 像素距离容差。</p>
<p>BEV 标注包含道路拓扑边界。定量部分使用可见涂装的稀疏手画参考，并跳过车辆和车头遮挡范围。全图精确率及召回率需要完整标注。</p>'''
    (output/'index.html').write_text(page+''.join(cards)+'<p><a href="report.json">逐帧统计与参考坐标</a></p></html>')
    print(json.dumps(scores, indent=2))


if __name__ == '__main__':
    main()
