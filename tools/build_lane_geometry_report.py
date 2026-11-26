#!/usr/bin/env python3
"""Build a complete, fixed-image lane baseline report using Song copies."""
import argparse
from datetime import datetime
import hashlib
import html
import json
from pathlib import Path
import shutil
import sys
import time

import cv2

ROOT = Path(__file__).resolve().parents[1]
REPORTS = ROOT/'outputs/road_training'
sys.path.insert(0, str(ROOT))
from src.models.lane_geometry import detect_lane_geometry, draw_lane_geometry


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path, default=REPORTS/'lane_geometry_baseline_v1')
    parser.add_argument('--previous', type=Path, help='Previous version used to review the reported arrow-shaft error')
    parser.add_argument('--no-publish', action='store_true', help='Build the report without changing the current browser page')
    args = parser.parse_args()
    output = args.output.resolve()
    if output.parent != REPORTS or output.exists():
        parser.error('Use a new directory under Song road_training')
    pilot = ROOT/'data/processed/company_lane_pilot_v7'
    manifest_path = pilot/'manifest.json'
    manifest = json.loads(manifest_path.read_text())
    diagnostic_path = REPORTS/'crossclip_annotation_v1/annotations/annotations.json'
    diagnostic = json.loads(diagnostic_path.read_text())
    selected = [(row['folder'], pilot/row['folder']/'image.jpg', '原车道小样本') for row in manifest['frames']]
    selected.extend((row['frame'], ROOT/row['image'], '已有开发片段')
                    for row in diagnostic['records'] if row['assignment'] == 'held_out_diagnostic')
    # Freeze the entire existing frame list before computing any new results.
    inputs = [{'frame': frame, 'path': str(path.relative_to(ROOT)), 'sha256': digest(path), 'group': group}
              for frame, path, group in selected]
    previous_report = None
    if args.previous:
        args.previous = args.previous.resolve()
        previous_report = json.loads((args.previous/'report.json').read_text())
        previous_inputs = [(r['frame'], r['sha256']) for r in previous_report['records']]
        if previous_inputs != [(r['frame'], r['sha256']) for r in inputs]:
            raise ValueError('Before/after image lists differ')
    output.mkdir()
    (output/'inputs.json').write_text(json.dumps(inputs, ensure_ascii=False, indent=2)+'\n')
    cv2.setNumThreads(2)
    records, cards = [], []
    for source in inputs:
        path = ROOT/source['path']
        image = cv2.imread(str(path))
        if image is None:
            raise ValueError('Cannot decode '+source['frame'])
        started = time.perf_counter()
        result = detect_lane_geometry(image)
        elapsed = (time.perf_counter()-started)*1000
        filename = source['frame']+'.jpg'
        original_name = source['frame']+'_original.jpg'
        if not cv2.imwrite(str(output/filename), draw_lane_geometry(image, result)):
            raise OSError('Cannot save lane overlay')
        shutil.copyfile(path, output/original_name)
        result.pop('marking_mask')
        if digest(path) != source['sha256']:
            raise ValueError('Image copy changed during lane processing')
        records.append({**source, 'native_size': list(image.shape[1::-1]), 'result': result,
                        'processing_ms': elapsed, 'prediction_image': filename,
                        'original_image': original_name, 'ground_truth_used_in_forward': False})
        name = html.escape(source['frame'])
        count = len(result['lines'])
        status = f'{count}条候选几何线' if count else '当前未检出候选线，需检查漏检'
        cards.append(f'<section id="{name}"><h2>{name}</h2><p>{html.escape(source["group"])} · {status}</p>'
                     f'<div class="pair"><figure><figcaption>原图</figcaption><a href="{original_name}" target="_blank"><img loading="lazy" src="{original_name}" alt="{name}原图"></a></figure>'
                     f'<figure><figcaption>车道线输出</figcaption><a href="{filename}" target="_blank"><img loading="lazy" src="{filename}" alt="{name}车道候选几何线"></a></figure></div></section>')
    report = {'schema': 'song_lane_geometry_baseline_report_v1', 'created_at': datetime.now().astimezone().isoformat(),
              'task': 'lane marking geometry', 'method': 'classical image processing and perspective line grouping',
              'trained_model': False, 'device': 'CPU', 'image_count': len(records),
              'images_with_candidates': sum(bool(row['result']['lines']) for row in records),
              'candidate_line_count': sum(len(row['result']['lines']) for row in records),
              'camera_configuration': records[0]['result']['configuration'],
              'records': records, 'code_sha256': digest(ROOT/'src/models/lane_geometry.py'),
              'pilot_manifest_sha256': digest(manifest_path), 'diagnostic_manifest_sha256': digest(diagnostic_path),
              'image_inputs_unchanged': True, 'annotations_used_in_forward': False, 'independent_accuracy': None,
              'acceptance': 'development baseline; misses and non-lane road-marking interference remain',
              'limits': ['Camera-specific road ROI and vanishing-point assumptions are explicit in each prediction.',
                         'Straight supported geometry only; curves and occlusions need further work.',
                         'Road arrows, vehicle edges and kerbs may still produce false line candidates.',
                         'The camera-specific paint-width limit can also reject broad true lane markings.',
                         'Some faint/dashed markings are missed. Line counts do not measure accuracy.',
                         'These existing images have been inspected during development and are not an independent test.'],
              'company_original_access': 'none; Song copies only'}
    correction_section = ''
    if previous_report:
        frame = 'frame_000428'
        before = next(row for row in previous_report['records'] if row['frame'] == frame)
        after = next(row for row in records if row['frame'] == frame)
        # This region identifies the visible shaft in the user's screenshot.
        # Used only after full-image inference to compare this specific error.
        bounds = [60, 375, 260, 475]
        def shaft_lines(row):
            matches = []
            for line in row['result']['lines']:
                (x1, y1), (x2, y2) = line['points']
                inside = 0
                for i in range(101):
                    fraction = i/100
                    x, y = x1+(x2-x1)*fraction, y1+(y2-y1)*fraction
                    inside += int(bounds[0] <= x <= bounds[2] and bounds[1] <= y <= bounds[3])
                if inside >= 40:
                    matches.append(line)
            return matches
        correction = {'frame': frame, 'image_sha256': after['sha256'], 'review_region_xyxy': bounds,
                      'reviewed_object': 'visible road arrow shaft, reported as a false lane line by the user',
                      'before_false_candidate_lines': shaft_lines(before),
                      'after_false_candidate_lines': shaft_lines(after),
                      'review_region_used_in_forward': False,
                      'before_report_sha256': digest(args.previous/'report.json'),
                      'camera_specific_width_threshold': after['result']['configuration']['maximum_paint_width_per_depth'],
                      'limitations': 'A development regression check for this screenshot; not an independent accuracy metric.'}
        report['user_reported_shaft_error'] = correction
        shutil.copyfile(args.previous/before['prediction_image'], output/'reported_error_before.jpg')
        shutil.copyfile(output/after['prediction_image'], output/'reported_error_after.jpg')
        before_count, after_count = len(correction['before_false_candidate_lines']), len(correction['after_false_candidate_lines'])
        correction_section = (f'<section><h2>本次截图中的箭头笔画误检</h2><p>000428帧左侧箭头笔画上的候选线{before_count}→{after_count}条。'
                              '程序现在从原始颜色区域测量完整涂装宽度，抑制过宽笔画，并合并重叠的线条。宽度参数已按当前相机开发图调整，其他路段仍需验证。</p>'
                              '<div class="pair"><figure><figcaption>修改前</figcaption><img src="reported_error_before.jpg"></figure>'
                              '<figure><figcaption>修改后</figcaption><img src="reported_error_after.jpg"></figure></div></section>')
    (output/'report.json').write_text(json.dumps(report, ensure_ascii=False, indent=2)+'\n')
    page = '''<!doctype html><html lang="zh-CN"><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1"><title>Song 车道线识别初版</title><style>
body{font:17px system-ui,sans-serif;line-height:1.75;max-width:1440px;margin:26px auto;padding:0 22px;color:#17233b;background:#f4f7fb}h1{font-size:30px}h2{font-size:20px}section{background:white;border:1px solid #dce4f0;padding:20px;border-radius:10px;margin:22px 0}.notice{background:#fff1d6;padding:16px;border-left:5px solid #aa6610}.pair{display:grid;grid-template-columns:1fr 1fr;gap:18px}figure{margin:0}figcaption{font-weight:600;margin-bottom:9px}img{width:100%;height:auto;border-radius:6px}a{color:#175bb3}@media(max-width:850px){.pair{grid-template-columns:1fr}}
</style><h1>车道线识别初版</h1><p class="notice">已接通车道候选几何线提取和图像展示。当前仍有漏检、重复线及路面标记干扰，需继续改进。</p>
<p>黄色细线为程序从图像提取的候选几何线。当前使用传统视觉方法，在固定前视相机的道路区域内提取白色与黄色细长标记，再按透视关系拟合直线。</p>'''
    page += f'<p>固定检查{len(records)}张已有图像，完整展示全部结果。图片可点击放大。</p>'
    page += correction_section+''.join(cards)
    page += '<section><h2>当前进度</h2><p>本版使用颜色、局部对比度、细长形状与透视关系。识别范围和相机参数已记录。候选线数量仅描述输出，完整准确率待独立标注数据评估。</p>'
    page += '<p>弯道、磨损、遮挡和光照变化仍需要完善，箭头笔画、路缘或车辆边缘也可能干扰。涂装宽度限制也可能漏掉较宽的真实车道标记。现有图像已经用于开发。后续将用专用车道模型和跨路段数据对比验证。</p>'
    page += '<p>本轮图像均来自Song内副本。运行记录和逐帧坐标可在下方查看。</p><a href="report.json">逐帧输出记录</a> · <a href="inputs.json">固定图像清单</a></section></html>'
    (output/'index.html').write_text(page)
    print(json.dumps({key: report[key] for key in ('image_count', 'images_with_candidates', 'candidate_line_count', 'acceptance')}, ensure_ascii=False, indent=2))
    if args.no_publish:
        return
    publish(output)
    print('http://127.0.0.1:8765/lane_detection_current/index.html')


def publish(output):
    current = REPORTS/'lane_detection_current'
    timestamp = datetime.now().strftime('%Y%m%d-%H%M%S-%f')
    staging = REPORTS/('.lane_detection_staging_'+timestamp)
    shutil.copytree(output, staging)
    archive = REPORTS/('lane_detection_archive_'+timestamp)
    if current.exists():
        current.rename(archive)
    try:
        staging.rename(current)
    except OSError:
        if archive.exists() and not current.exists():
            archive.rename(current)
        raise
    # Existing browser tabs and old service processes can follow the old URL.
    old = REPORTS/'arrow_detection_current'
    if old.exists():
        if 'url=../lane_detection_current/index.html' not in (old/'index.html').read_text():
            shutil.copytree(old, REPORTS/('arrow_report_before_lane_'+timestamp))
            (old/'index.html').write_text('''<!doctype html><html lang="zh-CN"><meta charset="utf-8"><meta http-equiv="refresh" content="0;url=../lane_detection_current/index.html"><title>车道线识别结果</title><p><a href="../lane_detection_current/index.html">打开当前车道线结果</a></p></html>''')


if __name__ == '__main__':
    main()
