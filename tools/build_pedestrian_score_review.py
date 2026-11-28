#!/usr/bin/env python3
"""Publish the KITTI frames affected by the near-pedestrian score rule."""
import argparse
from collections import Counter
import json
from pathlib import Path
from tempfile import TemporaryDirectory

import cv2
import numpy as np

from analyze_vehicle_errors import traced_matcher
from audit_remaining_pedestrian_misses import MODE, SCORE_REPORT
from build_pedestrian_nms_review import TEMPLATE, case_card, decisions, render
from build_perception_demo import DATA, REPORTS, save_image
from evaluate_added_pedestrians import CAMERA, SOURCE, prepare_split
from evaluate_pedestrian_score_margin import AUDIT, RULE_FIELDS, relaxed_candidates, score_gate_inputs
from evaluate_three_class_holdout import load_split
from evaluate_three_class_nms import digest, write_report


INPUT = SCORE_REPORT.with_name('score_margin.json')
RULE = 'no_extra_fp'
BASE_TITLE = '原补框规则（门槛 0.70）'
RULE_TITLE = '近距离门槛 0.675'


def collect(margin, comparison, scores, scratch):
    published = margin['holdout']
    selection = published['rules'][RULE]
    rule = tuple(selection['rule'][field] for field in RULE_FIELDS)
    if rule != (.025, 'near', 0., 'added'):
        raise ValueError('The selected rule differs from the review labels')
    policies = comparison['combined_policies']
    ped = policies['Pedestrian']
    ids, frames, data, _ = prepare_split('holdout', comparison, policies, scratch)
    _, predictions, _, _ = load_split('holdout', scratch/'holdout.pkl')
    threshold = scores['holdout']['modes'][MODE]['rule']['fused_score_min']
    if len(ids) != published['frames'] or threshold != .70:
        raise ValueError('Unexpected holdout split or base threshold')
    tracer = traced_matcher()
    traces = [{'matches': {}, 'false_positives': set(), 'misses': set()} for _ in range(2)]
    cases = []
    admitted = 0
    for frame_id, frame, prediction, (match, _, evidence, _, names) in zip(
            ids, frames, predictions, data['Pedestrian'][ped['length_blend']], strict=True):
        before, gap, origins, allowed = score_gate_inputs(frame, match[2][:, -1], evidence, names, ped, threshold)
        depth = prediction['location'][:, 2]
        extra = relaxed_candidates(gap, depth, evidence, origins, allowed, rule)
        admitted += int(extra.sum())
        after = before | extra
        old_tp, old_fp = decisions(tracer, match, before, traces[0], frame_id)
        new_tp, new_fp = decisions(tracer, match, after, traces[1], frame_id)
        overlap, labels, det, ignored_gt, *_ = match
        records = [('recovered', target, new_tp[target]) for target in sorted(new_tp.keys()-old_tp.keys())]
        records.extend(('false_positive', None, index) for index in sorted(new_fp-old_fp))
        screen = labels[ignored_gt == 0, :4], det[:, :4], before, after, names
        for kind, target, index in records:
            iou = overlap[index, target] if target is not None else overlap[index, ignored_gt == 0].max(initial=0.)
            case = {
                'kind': kind, 'frame': frame_id, 'target_index': target, 'prediction_index': index,
                'from_new_nms': bool(origins[index] == 'added'), 'admitted_by_rule': bool(extra[index]),
                'best_3d_iou': float(iou), 'lidar_score': float(det[index, -1]), 'camera_support': float(evidence[index]),
                'predicted_depth_m': float(depth[index]), 'focus_box': det[index, :4].tolist(),
                'label_box': labels[target, :4].tolist() if target is not None else None,
            }
            cases.append((case, screen))
    for trace, point in zip(traces, (published['current'], selection), strict=True):
        actual = tuple(len(trace[key]) for key in ('matches', 'false_positives', 'misses'))
        expected = tuple(point['metrics'][key] for key in ('tp', 'fp', 'fn'))
        if actual != expected:
            raise ValueError(f'Review did not reproduce the published counts: {actual} vs {expected}')
    old, new = traces
    if (admitted != selection['admitted_boxes']
            or sorted(new['matches'].keys()-old['matches'].keys()) != sorted(map(tuple, selection['new_matches']))
            or sorted(old['matches'].keys()-new['matches'].keys()) != sorted(map(tuple, selection['lost_matches']))):
        raise ValueError('Review target identities or admissions differ from the evaluation')
    if selection['lost_matches'] or old['false_positives']-new['false_positives']:
        raise ValueError('This review expects additions only in KITTI matches and false positives')
    return cases


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path, default=REPORTS/'pedestrian_score_review')
    args = parser.parse_args()
    output = args.output.resolve()
    if output.parent != REPORTS or output.exists():
        parser.error('Specify a new child directory of the report root')
    comparison_file = SOURCE/'comparison.json'
    report, comparison, scores = (
        json.loads(path.read_text(encoding='utf-8')) for path in (INPUT, comparison_file, SCORE_REPORT))
    for key, path in (
            ('nms_comparison_sha256', comparison_file), ('point_filter_sha256', SCORE_REPORT), ('gate_audit_sha256', AUDIT)):
        if report[key] != digest(path):
            raise ValueError(f'Review input changed: {path.name}')
    if comparison['inputs_sha256']['holdout_camera_cache'] != digest(CAMERA/'holdout.json'):
        raise ValueError('Holdout camera cache differs')

    with TemporaryDirectory(dir=REPORTS, prefix='.ped-score-') as directory:
        scratch = Path(directory)
        cases = collect(report, comparison, scores, scratch)
        stage = scratch/'report'
        stage.mkdir()
        cards = []
        records = []
        for number, (case, screen) in enumerate(cases):
            frame = case['frame']
            stem = f'{frame}-{number}'
            image = cv2.imread(str(DATA/'training/image_2'/f'{frame}.png'))
            if image is None:
                raise OSError(f'Cannot load KITTI image {frame}')
            full_image = stage/f'frame-{frame}.jpg'
            if not full_image.exists():
                save_image(full_image, image)
            case['images'] = {'full': f'frame-{frame}.jpg'}
            for label, panel in zip(('before', 'after'), render(case, screen, image), strict=True):
                filename = f'{stem}-{label}.jpg'
                save_image(stage/filename, panel)
                case['images'][label] = filename
            cards.append(case_card(case, RULE, stem, before=BASE_TITLE, after=RULE_TITLE, default_mode=RULE))
            records.append(case)
        matrix = ''
        for section, split in (('validation', '验证集'), ('holdout', '留出集')):
            group = report[section]
            for name, result in ((BASE_TITLE, group['current']), (RULE_TITLE, group['rules'][RULE])):
                point = result['metrics']
                matrix += (f'<tr><th scope="row">{split} · {name}</th><td>{point["fp"]}</td>'
                           f'<td>{point["fn"]}</td><td>{point["f1"]:.2%}</td></tr>')
        page = TEMPLATE.read_text(encoding='utf-8')
        old_options = '<option value="best_f1">优先提高 F1</option><option value="low_extra_false_positives">优先控制误检</option>'
        if old_options not in page:
            raise ValueError('Unexpected review template options')
        page = (page.replace('行人漏检与误检复核', '近距离行人分数门槛复核')
                .replace(old_options, f'<option value="{RULE}">{RULE_TITLE}</option>')
                .replace('<label>筛选方式', '<label hidden>筛选方式')
                .replace('原方案行人框', '原补框规则保留的行人框')
                .replace('986 帧 KITTI 留出集 · KITTI Moderate · 左右使用同一图像裁剪',
                         'KITTI Moderate · 仅对深度小于 20 米的新增行人框放宽分数。逐例图来自 986 帧留出集。')
                .replace('<!-- TABLE -->', matrix)
                .replace('<!-- CASES -->', '\n'.join(cards)))
        (stage/'index.html').write_text(page, encoding='utf-8')
        counts = Counter(case['kind'] for case in records)
        write_report(stage/'cases.json', {'input_sha256': digest(INPUT), 'rule': report['holdout']['rules'][RULE]['rule'],
                                         'counts': counts, 'cases': records})
        stage.rename(output)
    print(output, dict(counts))


if __name__ == '__main__':
    main()
