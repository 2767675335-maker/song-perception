#!/usr/bin/env python3
"""Render per-target changes in two validated pedestrian filters."""
import argparse
from collections import Counter
import html
import json
from pathlib import Path
from tempfile import TemporaryDirectory

import cv2
import numpy as np

from analyze_vehicle_errors import traced_matcher
from build_perception_demo import DATA, REPORTS, save_image
from evaluate_added_pedestrians import (
    CAMERA, RULE_FIELDS, SOURCE, filtered_scores, prepare_split, select_additions, with_additions,
)
from evaluate_three_class_nms import digest, write_report


RESULT = SOURCE.parent/'pedestrian_nms_filter/comparison.json'
TEMPLATE = Path(__file__).with_name('pedestrian_nms_review.html')
DEFAULT = 'best_f1'
MODES = {
    DEFAULT: '优先提高 F1',
    'low_extra_false_positives': '优先控制误检',
}
BASELINE_COLOR = (255, 192, 126)
ANNOTATION_COLOR = (126, 233, 102)
FOCUS_COLOR = {'recovered': (88, 190, 255), 'false_positive': (137, 121, 255)}


def decisions(trace, match, keep, expected, frame):
    trace['trace'].clear()
    predicted = filtered_scores(match, keep)
    result = trace['compute_statistics_jit'](*match[:2], predicted, *match[3:], 0., True)
    rows = trace['trace']
    assert tuple(sum(status == item[0] for item in rows) for status in ('TP', 'FP', 'FN')) == result[:3]
    for status, target, index in rows:
        if status in ('TP', 'FP') and not keep[index]:
            raise ValueError(f'Unexpected match of a hidden prediction in {frame}')
        if status == 'TP':
            expected['matches'][frame, target] = index
        elif status == 'FP':
            expected['false_positives'].add((frame, index))
        else:
            expected['misses'].add((frame, target))
    return {target: index for status, target, index in rows if status == 'TP'}, {
        index for status, _, index in rows if status == 'FP'}


def collect(report, comparison, scratch):
    policies = comparison['combined_policies']
    ids, inputs, data, _ = prepare_split('holdout', comparison, policies, scratch)
    if len(ids) != report['holdout']['frames']:
        raise ValueError('Holdout frame count differs from the published comparison')
    entries = data['Pedestrian'][policies['Pedestrian']['length_blend']]
    rules = {}
    for mode in MODES:
        saved = report['validation']['selected'][mode]['rule']
        rule = tuple(saved[key] for key in RULE_FIELDS)
        rules[mode] = rule
    trace = traced_matcher()
    decisions_by_mode = {
        mode: {'matches': {}, 'false_positives': set(), 'misses': set()}
        for mode in ('baseline', *MODES)}
    screens, cases = {}, {mode: [] for mode in MODES}
    for frame, inp, (match, _, evidence, _, names) in zip(ids, inputs, entries, strict=True):
        end, before, *_ = inp
        baseline_tp, baseline_fp = decisions(trace, match, before, decisions_by_mode['baseline'], frame)
        for mode, rule in rules.items():
            keep = with_additions(inp, select_additions(inp, rule))
            found, false = decisions(trace, match, keep, decisions_by_mode[mode], frame)
            recovered = [('recovered', target, found[target]) for target in sorted(found.keys()-baseline_tp.keys())]
            erroneous = [('false_positive', None, index) for index in sorted(false-baseline_fp)]
            if not recovered and not erroneous:
                continue
            overlaps, labels, detections, ignored_gt, *_ = match
            screens[mode, frame] = labels[ignored_gt == 0, :4], detections[:, :4], before, keep, names
            for kind, target, index in (*recovered, *erroneous):
                iou = overlaps[index, target] if target is not None else overlaps[index, ignored_gt == 0].max(initial=0.)
                score = float(detections[index, -1])
                cases[mode].append({
                    'kind': kind, 'frame': frame, 'target_index': target, 'prediction_index': index,
                    'from_new_nms': index >= end, 'best_3d_iou': float(iou),
                    'lidar_score': score, 'camera_support': float(evidence[index]),
                    'focus_box': detections[index, :4].tolist(),
                    'label_box': labels[target, :4].tolist() if target is not None else None,
                })
    original = decisions_by_mode['baseline']
    for mode, observed in decisions_by_mode.items():
        expected = report['holdout']['modes'][mode]
        for metric, key in (('tp', 'matches'), ('fp', 'false_positives'), ('fn', 'misses')):
            if len(observed[key]) != expected['Pedestrian'][metric]:
                raise ValueError(f'Replayed {mode} {metric} does not match the published evaluation')
        if mode == 'baseline':
            continue
        changes = expected['pedestrian_matching']
        recovered_ids = {tuple(item) for item in changes['recovered_targets']}
        plotted = {(row['frame'], row['target_index']) for row in cases[mode] if row['kind'] == 'recovered'}
        if plotted != recovered_ids or original['matches'].keys()-observed['matches'].keys():
            raise ValueError(f'Replayed {mode} target changes differ from the published evaluation')
        false = observed['false_positives']
        removed = original['false_positives']-false
        report['holdout']['modes'][mode]['old_fp_no_longer_counted'] = len(removed)
    return screens, cases


def crop_bounds(box, image_shape):
    height, width = image_shape[:2]
    left, top, right, bottom = box
    crop_h = min(height, int(np.ceil(max(144., 2.1*(bottom-top), 1.15*(right-left)))))
    crop_w = min(width, int(np.ceil(crop_h*1.85)))
    x = int(np.clip(round((left+right-crop_w)/2), 0, width-crop_w))
    y = int(np.clip(round((top+bottom-crop_h)/2), 0, height-crop_h))
    return x, y, x+crop_w, y+crop_h


def render(case, screen, image):
    labels, detections, before, after, names = screen
    focus = np.array(case['focus_box'])
    if case['label_box'] is not None:
        target = case['label_box']
        focus = np.r_[np.minimum(focus[:2], target[:2]), np.maximum(focus[2:], target[2:])]
    x, y, right, bottom = crop_bounds(focus, image.shape)
    crop = image[y:bottom, x:right]
    # Scale before drawing to keep small distant boxes and line widths readable.
    scale = min(3., 640/crop.shape[1])
    crop = cv2.resize(crop, None, fx=scale, fy=scale, interpolation=cv2.INTER_CUBIC)

    def draw(canvas, box, color, thickness):
        if box[2] <= x or box[3] <= y or box[0] >= right or box[1] >= bottom:
            return
        a, b, c, d = np.rint((box-[x, y, x, y])*scale).astype(int)
        cv2.rectangle(canvas, (a, b), (c, d), (19, 25, 35), thickness+2, cv2.LINE_AA)
        cv2.rectangle(canvas, (a, b), (c, d), color, thickness, cv2.LINE_AA)

    pictures = []
    for keep, revised in ((before, False), (after, True)):
        canvas = crop.copy()
        for index in np.flatnonzero(keep & (names == 'Pedestrian')):
            color = BASELINE_COLOR if before[index] else FOCUS_COLOR['recovered']
            draw(canvas, detections[index], color, 1)
        for box in labels:
            draw(canvas, box, ANNOTATION_COLOR, 2)
        if revised:
            draw(canvas, np.asarray(case['focus_box']), FOCUS_COLOR[case['kind']], 2)
        pictures.append(canvas)
    return pictures


def case_card(case, mode, stem, *, before='原综合筛选', after=None, default_mode=DEFAULT):
    recovered = case['kind'] == 'recovered'
    title = '找回行人' if recovered else '新增误检'
    if recovered:
        subject = f'标注序号 {case["target_index"] + 1}'
    else:
        iou = case['best_3d_iou']
        subject = ('与可评估行人标注重叠较高' if iou > .50 else
                   '与可评估行人标注部分重叠' if iou > .10 else '附近无达到 0.10 三维 IoU 的可评估行人标注')
    score = case['lidar_score']
    evidence = case['camera_support']
    origin = '按类别去重保留的框' if case['from_new_nms'] else '原有框在新增候选后被重新分配'
    frame = html.escape(case['frame'])
    after_title = after if after is not None else MODES[mode]
    depth = f" · 预测深度 {case['predicted_depth_m']:.1f} 米" if 'predicted_depth_m' in case else ''
    return f'''<article data-mode="{mode}" data-kind="{case['kind']}"{' hidden' if mode != default_mode else ''}>
  <div class="case-title"><h3>{title} · {frame}</h3><a href="frame-{frame}.jpg" target="_blank" rel="noopener">查看整帧 ↗</a></div>
  <p>{subject} · {origin}</p>
  <div class="pair">
    <figure><figcaption>{before}</figcaption><img src="{stem}-before.jpg" loading="lazy" alt="第 {frame} 帧原行人框"></figure>
    <figure><figcaption>{after_title}</figcaption><img src="{stem}-after.jpg" loading="lazy" alt="第 {frame} 帧{title}"></figure>
  </div>
  <p class="metrics">三维 IoU {case['best_3d_iou']:.3f} · 点云分数 {score:.3f} · 相机支持 {evidence:.3f} · 综合得分 {score+evidence:.3f}{depth}</p>
</article>'''


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path, default=REPORTS/'pedestrian_nms_review')
    args = parser.parse_args()
    output = args.output.resolve()
    if output.parent != REPORTS or output.exists():
        parser.error('Use a new child directory of the report root')
    report = json.loads(RESULT.read_text())
    source = SOURCE/'comparison.json'
    comparison = json.loads(source.read_text())
    if report['source_comparison_sha256'] != digest(source):
        raise ValueError('Source NMS comparison differs from the pedestrian filter report')
    if digest(CAMERA/'holdout.json') != comparison['inputs_sha256']['holdout_camera_cache']:
        raise ValueError('Holdout camera predictions differ from the NMS comparison')

    with TemporaryDirectory(dir=REPORTS, prefix='.ped-nms-') as temporary:
        workspace = Path(temporary)
        screens, cases = collect(report, comparison, workspace)
        stage = workspace/'report'
        stage.mkdir()
        cards = []
        rows = report['holdout']['modes']
        table = []
        for mode, title in {'baseline': '原综合筛选', **MODES}.items():
            point = rows[mode]['Pedestrian']
            table.append(f"<tr><th scope='row'>{title}</th><td>{point['fp']}</td>"
                         f"<td>{point['fn']}</td><td>{point['f1']:.2%}</td></tr>")
        for mode, records in cases.items():
            for number, case in enumerate(records):
                frame = case['frame']
                stem = f'{mode}-{frame}-{number}'
                image = cv2.imread(str(DATA/'training/image_2'/f'{frame}.png'))
                if image is None:
                    raise OSError(f'Cannot load KITTI RGB frame {frame}')
                full = stage/f'frame-{frame}.jpg'
                if not full.exists():
                    save_image(full, image)
                for label, panel in zip(('before', 'after'), render(case, screens[mode, frame], image), strict=True):
                    save_image(stage/f'{stem}-{label}.jpg', panel)
                case['images'] = {'before': f'{stem}-before.jpg', 'after': f'{stem}-after.jpg', 'full': full.name}
                cards.append(case_card(case, mode, stem))
        counts = {mode: Counter(item['kind'] for item in records) for mode, records in cases.items()}
        packet = {'input_sha256': digest(RESULT), 'holdout_frames': report['holdout']['frames'],
                  'counts': counts, 'modes': {mode: rows[mode] for mode in MODES}, 'cases': cases}
        write_report(stage/'cases.json', packet)
        page = TEMPLATE.read_text(encoding='utf-8')
        page = page.replace('<!-- TABLE -->', ''.join(table)).replace('<!-- CASES -->', '\n'.join(cards))
        (stage/'index.html').write_text(page, encoding='utf-8')
        stage.rename(output)
    print(output)
    print(json.dumps(counts, ensure_ascii=False))


if __name__ == '__main__':
    main()
