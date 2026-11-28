#!/usr/bin/env python3
"""Compare lane outputs on fixed, visually checked development examples."""
import argparse
import hashlib
import html
import json
from pathlib import Path

import cv2
import numpy as np

from evaluate_lane_drafts import ROOT, known_lane_coverage

REPORTS = ROOT / 'outputs/road_training'
TOLERANCE = 8

# Coordinates are in the 960×540 detector inputs. The reference traces cover
# only the visible portions identified in each description.
REFERENCES = {
    'frame_000000': (
        '9e70dd4d901b9dd39a13fd82da2dfd9c96f7122049cc5541092e8f4a9e08c790',
        [('lane', '最右侧的两段白色虚线', [[737, 338], [771, 347]]),
         ('lane', '最右侧的两段白色虚线', [[876, 374], [909, 382]])]),
    'frame_002549': (
        '83f2eb2234d20f32209c4364ea3a2246931a050118281f34bea625876ed5b10b',
        [('lane', '箭头右侧的白色分隔线', [[205, 411], [316, 348]]),
         ('lane', '中央宽虚线', [[496, 369], [515, 398]]),
         ('interference', '画面中央转向箭头的斜笔画', [[325, 404], [352, 375]])]),
    'frame_002569': (
        '7193f0c12ecb8f64d7fdff8dfb45f1c8d67d50e4842fd5e5b7f07854a86d36fb',
        [('lane', '左侧清晰的白色分隔线', [[101, 421], [180, 389], [263, 356]])]),
    '2026-08-26-16-28-35_frame_002310': (
        'f871f0326f9cae0bf3dc19cd176fec6bcfc25c9d9de1c0269cae6cfb3c90a050',
        [('lane', '中央白色虚线', [[449, 375], [454, 423]]),
         ('interference', '左侧箭头的笔画', [[171, 362], [216, 346]])]),
    '2026-08-26-16-33-35_frame_000700': (
        'f6b2e9cfec90a36a15e1196374f33a75cde379643a83839c564d5ef98564b17d',
        [('lane', '中央黄色实铺分隔线', [[411, 414], [435, 324]]),
         ('interference', '右侧停放车辆旁裸露的路沿', [[732, 400], [776, 419]]),
         ('interference', '自行车图案与排水口附近的路面', [[656, 397], [669, 408]])]),
}


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def draw_trace(image, points, color, width):
    vertices = np.rint(points).astype(np.int32)
    cv2.polylines(image, [vertices], False, color, width)


def read_report(path):
    path = path.resolve()
    if REPORTS not in path.parents:
        raise ValueError('Use a prediction report inside Song road_training')
    report = json.loads(path.read_text())
    records = report['records']
    by_frame = {row['frame']: row for row in records}
    if len(by_frame) != len(records):
        raise ValueError(f'Duplicate prediction frames in {path}')
    return {'path': str(path.relative_to(ROOT)), 'sha256': digest(path)}, by_frame


def score_reference(points, previous, current, shape):
    # The same 8-pixel distance metric is used in both directions of review:
    # coverage on lane paint is desirable and coverage on interference is not.
    mask = np.full(shape, 255, dtype=np.uint8)
    draw_trace(mask, points, 1, 1)
    before = known_lane_coverage(previous, mask, TOLERANCE)
    after = known_lane_coverage(current, mask, TOLERANCE)
    return {'reference_pixels': before['known_positive_pixels'],
            'previous_covered_pixels': before['covered_known_positive_pixels'],
            'current_covered_pixels': after['covered_known_positive_pixels']}


def render(records, totals):
    lane = totals['lane']
    interference = totals['interference']
    cards = []
    for row in records:
        items = ''.join(
            f'<li>{html.escape(item["description"])} · {item["previous_covered_pixels"]} → '
            f'{item["current_covered_pixels"]} / {item["reference_pixels"]} px</li>'
            for item in row['references']
        )
        frame = html.escape(row['frame'])
        cards.append(f'<section><h2>{frame}</h2><ul>{items}</ul><div class="pair">'
                     f'<figure><figcaption>参考线段</figcaption><img src="{frame}_references.jpg" alt="车道线和干扰参考线"></figure>'
                     f'<figure><figcaption>当前结果</figcaption><img src="{frame}_current.jpg" alt="车道线预测"></figure>'
                     '</div></section>')
    return f'''<!doctype html><html lang="zh-CN"><meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1">
<title>车道线误检和漏检复核</title>
<style>
body{{font:17px/1.65 system-ui;max-width:1320px;margin:24px auto;padding:0 20px;color:#17233b}}
section{{border-top:1px solid #dce4ed;padding:12px 0 20px}}
.pair{{display:grid;grid-template-columns:1fr 1fr;gap:16px}}
figure{{margin:0}} img{{display:block;width:100%;height:auto}} figcaption{{margin-bottom:6px}}
@media(max-width:760px){{.pair{{grid-template-columns:1fr}}}}
</style><h1>车道线误检和漏检复核</h1>
<p>挑选五张开发图核对可见线段。绿色为车道线参考，红色为干扰参考，黄色为程序输出。数字为上一版到当前版在 8 像素容差内的参考像素数。</p>
<ul><li>车道线覆盖 {lane['previous_covered_pixels']} → {lane['current_covered_pixels']} / {lane['reference_pixels']} px</li>
<li>干扰重合 {interference['previous_covered_pixels']} → {interference['current_covered_pixels']} / {interference['reference_pixels']} px</li></ul>
<p>此处只评价特意选取的局部线段。全图精确率和独立测试成绩仍缺完整标注。</p>
{''.join(cards)}
<p><a href="report.json">坐标与评估记录</a> · <a href="../lane_detection_current/index.html">返回车道线结果</a></p></html>
'''


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--previous', type=Path, default=REPORTS / 'lane_geometry_paint_v4/report.json')
    parser.add_argument('--current', type=Path, default=REPORTS / 'lane_detection_current/report.json')
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    output = args.output.resolve()
    if output.parent != REPORTS or output.exists():
        parser.error('Use a new output directory in road_training')
    previous_source, previous = read_report(args.previous)
    current_source, current = read_report(args.current)
    totals = {kind: dict.fromkeys(('reference_pixels', 'previous_covered_pixels', 'current_covered_pixels'), 0)
              for kind in ('lane', 'interference')}
    records, images = [], {}
    for frame, (image_hash, references) in REFERENCES.items():
        before, after = previous[frame], current[frame]
        source = (ROOT / after['path']).resolve()
        if ROOT not in source.parents or digest(source) != image_hash or before['sha256'] != image_hash or after['sha256'] != image_hash:
            raise ValueError(f'The image used for {frame} differs from the fixed reference')
        image = cv2.imread(str(source))
        if image is None or image.shape[:2] != (540, 960) or before['native_size'] != [960, 540] or after['native_size'] != [960, 540]:
            raise ValueError(f'Unexpected dimensions for {frame}')
        previous_lines, current_lines = before['result']['lines'], after['result']['lines']
        record = {'frame': frame, 'image': str(source.relative_to(ROOT)),
                  'image_sha256': image_hash, 'references': []}
        overlay = image.copy()
        for kind, description, points in references:
            scores = score_reference(points, previous_lines, current_lines, image.shape[:2])
            record['references'].append({'kind': kind, 'description': description, 'points': points, **scores})
            for key, count in scores.items():
                totals[kind][key] += count
            draw_trace(overlay, points, (65, 220, 30) if kind == 'lane' else (25, 36, 245), 3)
        records.append(record)
        images[frame + '_references.jpg'] = overlay
        for line in current_lines:
            draw_trace(image, line['points'], (19, 220, 255), 2)
        images[frame + '_current.jpg'] = image

    report = {'schema': 'song_lane_error_examples_v1', 'tolerance_pixels': TOLERANCE,
              'previous': previous_source, 'current': current_source, 'totals': totals, 'records': records,
              'scope': 'Selective, post-prediction visual review of development images in Song.',
              'full_image_precision': None, 'independent_test': False}
    output.mkdir()
    for name, image in images.items():
        if not cv2.imwrite(str(output / name), image):
            raise OSError(f'Unable to write {name}')
    (output / 'report.json').write_text(json.dumps(report, ensure_ascii=False, indent=2) + '\n')
    (output / 'index.html').write_text(render(records, totals))
    print(json.dumps(totals, indent=2))


if __name__ == '__main__':
    main()
