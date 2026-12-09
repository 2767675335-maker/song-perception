#!/usr/bin/env python3
"""Compare predicted geometry with sparse lane drafts after image inference."""
import argparse
import hashlib
import json
import html
from pathlib import Path

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[1]


def known_lane_coverage(lines, labels, tolerance=8):
    if labels.ndim != 2 or not np.isin(labels, [0, 1, 255]).all():
        raise ValueError('Expected 0/1/255 lane supervision mask')
    prediction = np.zeros(labels.shape, dtype=np.uint8)
    for line in lines:
        points = np.asarray(line['points'], dtype=float)
        if points.ndim != 2 or points.shape[0] < 2 or points.shape[1] != 2 or not np.isfinite(points).all():
            raise ValueError('Expected at least two finite native-image points')
        cv2.polylines(prediction, [np.rint(points).astype(np.int32)], False, 255, 1)
    known = labels == 1
    if prediction.any():
        distance = cv2.distanceTransform(255-prediction, cv2.DIST_L2, 5)
        covered = int((known & (distance <= tolerance)).sum())
    else:
        covered = 0
    return {'known_positive_pixels': int(known.sum()), 'covered_known_positive_pixels': covered}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--report', type=Path, required=True)
    parser.add_argument('--previous', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--publish', action='store_true', help='Link this diagnostic from the matching current lane page')
    args = parser.parse_args()
    output = args.output.resolve()
    if ROOT/'outputs/road_training' not in output.parents or output.exists():
        parser.error('Use a new road_training output directory')
    current_path = args.report.resolve()/'report.json'
    previous_path = args.previous.resolve()/'report.json'
    current = json.loads(current_path.read_text())
    previous = json.loads(previous_path.read_text())
    if [(r['frame'], r['sha256']) for r in current['records']] != [(r['frame'], r['sha256']) for r in previous['records']]:
        raise ValueError('Image lists differ between reports')
    records = []
    for before, after in zip(previous['records'], current['records']):
        labels_path = ROOT/'data/processed/company_lane_pilot_v7'/after['frame']/'lane_geometry.png'
        if not labels_path.is_file():
            continue
        labels = cv2.imread(str(labels_path), cv2.IMREAD_UNCHANGED)
        if labels.shape[::-1] != tuple(after['native_size']):
            raise ValueError('Lane labels and prediction image sizes differ')
        records.append({'frame': after['frame'], 'image_sha256': after['sha256'],
                        'label_mask': str(labels_path.relative_to(ROOT)),
                        'label_sha256': hashlib.sha256(labels_path.read_bytes()).hexdigest(),
                        'before': known_lane_coverage(before['result']['lines'], labels),
                        'after': known_lane_coverage(after['result']['lines'], labels)})
    report = {'schema': 'song_sparse_lane_draft_coverage_v1', 'image_frames_with_draft_masks': len(records),
              'pixel_tolerance': 8, 'mask_values': {'1': 'known geometric-line positive', '0': 'reviewed background', '255': 'unknown'},
              'known_positive_pixels': sum(r['before']['known_positive_pixels'] for r in records),
              'before_covered_known_positive_pixels': sum(r['before']['covered_known_positive_pixels'] for r in records),
              'after_covered_known_positive_pixels': sum(r['after']['covered_known_positive_pixels'] for r in records),
              'current_report': str(current_path.relative_to(ROOT)),
              'previous_report': str(previous_path.relative_to(ROOT)),
              'current_report_sha256': hashlib.sha256(current_path.read_bytes()).hexdigest(),
              'previous_report_sha256': hashlib.sha256(previous_path.read_bytes()).hexdigest(),
              'records': records, 'labels_entered_inference': False, 'independent_accuracy': None,
              'complete_precision': None,
              'limits': ['Sparse assistant visual drafts, including repeated physical markings.',
                         'This checks proximity to known rasterised line pixels at 8 native-image pixels tolerance.',
                         'Unknown image regions are not assessed, so background false detections may remain.',
                         'Images and labels have guided development; this is not an independent test.']}
    output.mkdir()
    (output/'report.json').write_text(json.dumps(report, ensure_ascii=False, indent=2)+'\n')
    rows = ''.join(f'<tr><td>{r["frame"]}</td><td>{r["before"]["known_positive_pixels"]}</td>'
                   f'<td>{r["before"]["covered_known_positive_pixels"]}</td><td>{r["after"]["covered_known_positive_pixels"]}</td></tr>' for r in records)
    (output/'index.html').write_text('''<!doctype html><html lang="zh-CN"><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1"><title>车道草案几何覆盖检查</title><style>body{font:18px system-ui;line-height:1.7;max-width:1100px;margin:auto;padding:22px}table{border-collapse:collapse;width:100%}td,th{padding:10px;border-bottom:1px solid #ddd;text-align:left}</style><h1>已标车道草案的几何覆盖检查</h1><p>先完成图像推理，再与已有车道几何线草案核对。使用原图8像素距离容差，统计已有正标签像素的覆盖数。未知区域仍未评价，完整误检率和独立精度待进一步评估。</p><table><tr><th>帧</th><th>已标正像素</th><th>修改前覆盖</th><th>修改后覆盖</th></tr>'''+rows+'</table><p><a href="report.json">定义、标签哈希和完整记录</a></p></html>')
    if args.publish:
        section = ('<section id="lane-draft-coverage"><h2>本轮补接虚线片段</h2>'
                   '<p>新增按透视关系连接分离短片段的检查，原有长线优先保留。000000帧左侧、16-28-35片段2310帧中央的部分虚线得到恢复。'
                   '截图中000428帧的箭头笔画抑制仍保留。</p>'
                   f'<p>现有车道草案共{report["known_positive_pixels"]}个正标签像素，按原图8像素容差检查，'
                   f'覆盖{report["before_covered_known_positive_pixels"]}→{report["after_covered_known_positive_pixels"]}个。'
                   '草案不完整且已用于开发，当前仍有路缘等误候选，完整精度待评估。</p>')
        for frame in ['frame_000000', '2026-08-26-16-28-35_frame_002310']:
            before_row = next(row for row in previous['records'] if row['frame'] == frame)
            after_row = next(row for row in current['records'] if row['frame'] == frame)
            before_src = '../'+str((args.previous.resolve()/before_row['prediction_image']).relative_to(ROOT/'outputs/road_training'))
            after_src = '../'+str((args.report.resolve()/after_row['prediction_image']).relative_to(ROOT/'outputs/road_training'))
            section += (f'<h2>{html.escape(frame)}</h2><div class="pair">'
                        f'<figure><figcaption>补接前</figcaption><img src="{html.escape(before_src, quote=True)}"></figure>'
                        f'<figure><figcaption>补接后</figcaption><img src="{html.escape(after_src, quote=True)}"></figure></div>')
        evaluation_src = '../'+str((output/'index.html').relative_to(ROOT/'outputs/road_training'))
        section += f'<p><a href="{html.escape(evaluation_src, quote=True)}">逐帧草案覆盖检查与限制</a></p></section>'
        for folder in {args.report.resolve(), ROOT/'outputs/road_training/lane_detection_current'}:
            if hashlib.sha256((folder/'report.json').read_bytes()).hexdigest() != report['current_report_sha256']:
                raise ValueError('Current page changed before diagnostic publication')
            index = folder/'index.html'
            page = index.read_text()
            if 'id="lane-draft-coverage"' in page:
                raise ValueError('Coverage section already published')
            index.write_text(page.replace('<section><h2>当前进度</h2>', section+'<section><h2>当前进度</h2>', 1))
    print(json.dumps({k: report[k] for k in ['known_positive_pixels', 'before_covered_known_positive_pixels', 'after_covered_known_positive_pixels']}, indent=2))


if __name__ == '__main__':
    main()
