#!/usr/bin/env python3
"""Compare lane geometry on a fixed clip separately from the development set."""
import argparse
from dataclasses import replace
import hashlib
import json
from pathlib import Path
import sys

import cv2
import numpy as np

from evaluate_lane_drafts import known_lane_coverage

ROOT = Path(__file__).resolve().parents[1]
REPORTS = ROOT/'outputs/road_training'
sys.path.insert(0, str(ROOT))
from src.models.lane_geometry import LaneGeometryConfig, detect_lane_geometry, draw_lane_geometry

# Drawn on the unmodified 960x540 previews before running either detector on
# this clip. Include confident visible fragments only and stop at occlusions.
REVIEWED_MARKINGS = {
    'frame_000400': [[(287, 464), (421, 328), (442, 302)], [(546, 327), (587, 355)]],
    'frame_000900': [[(293, 464), (402, 335)], [(521, 308), (711, 452)],
                     [(774, 356), (942, 403)]],
    'frame_001400': [[(264, 464), (452, 292)], [(501, 285), (666, 448)],
                     [(15, 408), (320, 307)], [(624, 306), (951, 402)]],
    'frame_001900': [[(572, 332), (634, 374)], [(700, 329), (952, 383)]],
    'frame_002400': [],
    'frame_002800': [[(309, 463), (420, 322)], [(532, 336), (665, 444)]],
}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--previous', choices=('dashed', 'paint', 'non-lane', 'candidate-refinement'),
                        default='dashed', help='Select the earlier detector configuration')
    args = parser.parse_args()
    output = args.output.resolve()
    if output.parent != REPORTS or output.exists():
        parser.error('Use a new report directory in Song/outputs/road_training')
    clip = ROOT/'data/processed/lane_crossclip_development'
    manifest = json.loads((clip/'manifest.json').read_text())
    if {f['frame'] for f in manifest['frames']} != set(REVIEWED_MARKINGS):
        raise ValueError('Fixed clip frame list differs from the visual review')
    output.mkdir()
    previous = replace(LaneGeometryConfig(), refine_outer_lane_geometry=False,
                       refine_lane_candidates=args.previous == 'candidate-refinement',
                       reject_non_lane_geometry=args.previous in ('non-lane', 'candidate-refinement'))
    if args.previous == 'dashed':
        previous = replace(previous, check_marking_color=False, recover_white_dash_centres=False)
    cv2.setNumThreads(2)
    cards, records = [], []
    for frame in manifest['frames']:
        name = frame['frame']
        source = clip/frame['view_image']
        payload = source.read_bytes()
        image_hash = hashlib.sha256(payload).hexdigest()
        if image_hash != frame['view_image_sha256']:
            raise ValueError(f'Clip preview changed: {name}')
        image = cv2.imdecode(np.frombuffer(payload, dtype=np.uint8), cv2.IMREAD_COLOR)
        if image is None or image.shape[:2] != (540, 960):
            raise ValueError(f'Unexpected clip preview dimensions: {name}')
        before = detect_lane_geometry(image, previous)
        after = detect_lane_geometry(image)
        labels = np.full(image.shape[:2], 255, dtype=np.uint8)
        review = image.copy()
        markings = REVIEWED_MARKINGS[name]
        for line in markings:
            points = np.asarray(line, dtype=np.int32)
            cv2.polylines(labels, [points], False, 1, 1)
            cv2.polylines(review, [points], False, (255, 194, 34), 3, cv2.LINE_AA)
        scores = {}
        for variant, result, overlay in [('before', before, draw_lane_geometry(image, before)),
                                         ('after', after, draw_lane_geometry(image, after))]:
            scores[variant] = known_lane_coverage(result['lines'], labels)
            scores[variant]['candidate_count'] = len(result['lines'])
            if not cv2.imwrite(str(output/f'{name}-{variant}.jpg'), overlay):
                raise OSError(f'Cannot write clip overlay: {name}')
        if not cv2.imwrite(str(output/f'{name}-reference.jpg'), review):
            raise OSError(f'Cannot write lane reference: {name}')
        records.append({'frame': name, 'image_sha256': image_hash, 'reference_polylines': markings,
                        'before_lines': before['lines'], 'after_lines': after['lines'], **scores})
        cards.append(f'<section><h2>{name}</h2><div class="grid">'
                     f'<figure><img src="{name}-reference.jpg" alt="核对标记"><figcaption>人工画出的可见线段</figcaption></figure>'
                     f'<figure><img src="{name}-before.jpg" alt="上一版"><figcaption>上一版 · {scores["before"]["candidate_count"]}条</figcaption></figure>'
                     f'<figure><img src="{name}-after.jpg" alt="本版"><figcaption>本版 · {scores["after"]["candidate_count"]}条</figcaption></figure>'
                     '</div></section>')
    total = sum(row['after']['known_positive_pixels'] for row in records)
    before_total, after_total = [
        sum(row[k]['covered_known_positive_pixels'] for row in records) for k in ('before', 'after')
    ]
    report = {'clip': manifest['frames'][0]['clip'], 'frame_count': len(records), 'records': records,
              'previous_baseline': args.previous, 'previous_configuration': before['configuration'],
              'current_configuration': after['configuration'],
              'positive_reference_pixels': total, 'before_covered_pixels': before_total,
              'after_covered_pixels': after_total, 'tolerance_pixels': 8,
              'detector_sha256': hashlib.sha256((ROOT/'src/models/lane_geometry.py').read_bytes()).hexdigest(),
              'labels_used_in_prediction': False, 'site_independence_verified': False,
              'scope': 'fixed clip outside lane development images, with sparse manual positive traces'}
    (output/'report.json').write_text(json.dumps(report, indent=2)+'\n')
    page = '''<!doctype html><html lang="zh-CN"><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>车道线跨片段检查</title><style>body{font:16px system-ui,sans-serif;max-width:1440px;margin:24px auto;padding:0 20px;color:#19283b;background:#f4f7fb}
.grid{display:grid;gap:12px;grid-template-columns:repeat(3,1fr)}figure{margin:0}img{width:100%;height:auto}section{background:white;padding:16px;margin:16px 0}
@media(max-width:850px){.grid{grid-template-columns:1fr}}</style>
<h1>另一段路况的车道线检查</h1><p>6张固定画面，含车辆遮挡和路面横向标线。蓝线为手画参考，黄线为程序输出。</p>'''
    page += (f'<p>以8像素为容差，{total}个参考像素中，上一版覆盖{before_total}个，本版覆盖{after_total}个。'
             '参考只覆盖确认可见的线段，完整精确率仍需密集标注。002400帧缺少足够清晰的参考线，该帧仅供目视检查。</p>')
    (output/'index.html').write_text(page+''.join(cards)+'<p><a href="report.json">查看逐帧坐标与统计</a></p></html>')
    print(f'{len(records)} frames, reference coverage {before_total} → {after_total} / {total}')


if __name__ == '__main__':
    main()
