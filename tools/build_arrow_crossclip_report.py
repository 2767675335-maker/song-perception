#!/usr/bin/env python3
"""Publish a preserved, comparable development report at the existing browser URL."""
import argparse
from datetime import datetime
import hashlib
import html
import json
from pathlib import Path
import shutil

ROOT = Path(__file__).resolve().parents[1]
REPORTS = ROOT/'outputs/road_training'


def read_json(path):
    return json.loads(path.read_text())


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--evaluation', type=Path, default=REPORTS/'crossclip_foreground_evaluation_v4')
    parser.add_argument('--previous', type=Path, default=REPORTS/'crossclip_evaluation_640_v2')
    parser.add_argument('--training', type=Path, default=REPORTS/'yolov8n_arrow_foreground_640_v5')
    parser.add_argument('--output', type=Path, default=REPORTS/'arrow_crossclip_progress_v3')
    parser.add_argument('--change-description', default='补充前景背景')
    parser.add_argument('--review', type=Path, default=REPORTS/'arrow_foreground_review_v1/index.html')
    parser.add_argument('--error-review', type=Path, help='Optional explicit user-confirmed false-detection review')
    parser.add_argument('--additional-reference', type=Path, help='Earlier comparison report to preserve the stronger baseline')
    args = parser.parse_args()
    for name in ('evaluation', 'previous', 'training', 'review'):
        setattr(args, name, getattr(args, name).resolve())
    out = args.output.resolve()
    if out.parent != REPORTS or out.exists():
        parser.error('Use a new direct child of Song road_training')
    previous, current = read_json(args.previous/'report.json'), read_json(args.evaluation/'report.json')
    training = read_json(args.training/'report.json')
    standalone = read_json(args.training/'standalone_reload_check/prediction.json')
    baseline, earlier, latest = previous['runs'][0], previous['runs'][1], current['runs'][1]
    additional = read_json(args.additional_reference/'report.json') if args.additional_reference else None
    # Earlier snapshots mixed planned training fields into this dictionary;
    # compare only inference fields, with the evaluator's historical defaults.
    inference_defaults = {'max_det': 100, 'rect': False, 'augment': False,
                          'padding_only_boxes_excluded': False,
                          'preprocessing': 'full_frame_AREA_resize_center_pad'}
    def inference_settings(report):
        settings = dict(inference_defaults)
        settings.update({key: value for key, value in report['same_prediction_settings'].items()
                         if key in ('imgsz', 'score_threshold', 'nms_iou', *inference_defaults)})
        return settings
    if inference_settings(previous) != inference_settings(current):
        raise ValueError('Inference settings differ; cannot attribute comparison to new training')
    if additional:
        if inference_settings(additional) != inference_settings(current):
            raise ValueError('Additional reference uses different prediction settings')
        reference_rows = additional['runs'][1]['records']
        if len(reference_rows) != len(latest['records']):
            raise ValueError('Additional reference has different diagnostic frames')
        for reference_row, current_row in zip(reference_rows, latest['records']):
            if any(reference_row[key] != current_row[key] for key in ('frame', 'image_sha256', 'known_boxes')):
                raise ValueError('Additional reference diagnostic inputs differ')
    for old, new in zip(earlier['records'], latest['records']):
        if any(old[key] != new[key] for key in ('frame', 'image_sha256', 'known_boxes')):
            raise ValueError('Diagnostic inputs/annotations changed')
    if len(earlier['records']) != len(latest['records']):
        raise ValueError('Diagnostic frame count changed')
    if baseline != current['runs'][0]:
        raise ValueError('Frozen baseline no longer reproduces')
    checkpoint = args.training/'train/weights/last.pt'
    checkpoint_hash = digest(checkpoint)
    if not (checkpoint_hash == training['checkpoint_sha256'] == latest['checkpoint_sha256'] == standalone['checkpoint_sha256']):
        raise ValueError('Training/evaluation/standalone checkpoint mismatch')
    if training['status'] != 'completed' or current['held_out_images_used_for_parameter_updates']:
        raise ValueError('Incomplete training or diagnostic leakage')
    # An independent entrypoint must reproduce the same frame without label inputs.
    same_frame = [r for r in latest['records'] if r['image_sha256'] == standalone['image_sha256']]
    if len(same_frame) != 1 or standalone['ground_truth_used']:
        raise ValueError('No matching image-only reload verification')
    actual, expected = standalone['detections'], same_frame[0]['predictions']
    if len(actual) != len(expected):
        raise ValueError('Standalone detection count differs')
    for a, b in zip(actual, expected):
        if abs(a['score']-b['score']) > 1e-5 or max(abs(x-y) for x, y in zip(a['box'], b['box'])) > 1e-3:
            raise ValueError('Standalone prediction differs')
    out.mkdir()
    cards = []
    for old, new in zip(earlier['records'], latest['records']):
        figures = []
        for label, source, record, prefix in [
            ('对照模型', args.previous, old, 'earlier'), ('本轮模型', args.evaluation, new, 'latest')]:
            filename = prefix+'_'+record['frame']+'.jpg'
            shutil.copyfile(source/record['display_image'], out/filename)
            figures.append(f'<figure><figcaption>{label}：{len(record["predictions"])}框，已标匹配'
                           f'{len(record["matches"])}/{len(record["known_boxes"])}</figcaption>'
                           f'<a href="{filename}" target="_blank"><img loading="lazy" src="{filename}" alt="{label}模型的全部预测框"></a></figure>')
        cards.append(f'<section><h2>{html.escape(new["frame"].replace("2026-08-26-16-33-35_", ""))}</h2>'
                     '<div class="pair">'+''.join(figures)+'</div></section>')
    rows = []
    comparisons = [('扩充前冻结模型（同为640推理）', baseline)]
    if additional:
        comparisons.append(('较早实验参照', additional['runs'][1]))
    comparisons.extend([('同数据对照模型', earlier), ('本轮：'+args.change_description, latest)])
    for label, run in comparisons:
        label = html.escape(label)
        rows.append(f'<tr><td>{label}</td><td>{run["known_arrows_localized_iou_0_5"]}/{run["known_arrows"]}</td>'
                    f'<td>{run["total_predictions"]}</td></tr>')
    improved_localization = latest['known_arrows_localized_iou_0_5'] >= earlier['known_arrows_localized_iou_0_5']
    fewer_boxes = latest['total_predictions'] < earlier['total_predictions']
    outcome = ('仍有明显误检，当前检测效果未达标。已标目标匹配数保持，预测框总数减少。'
               if improved_localization and fewer_boxes else
               '本轮仍有漏检或额外响应，未通过最终检测验收。')
    if not improved_localization and latest['total_predictions'] >= earlier['total_predictions']:
        outcome = (f'本轮检查效果退步：已标定位{earlier["known_arrows_localized_iou_0_5"]}/{earlier["known_arrows"]}'
                   f'→{latest["known_arrows_localized_iou_0_5"]}/{latest["known_arrows"]}，'
                   f'预测框{earlier["total_predictions"]}→{latest["total_predictions"]}。保留失败记录，不晋升默认模型。')
    elif not improved_localization:
        outcome = (f'本轮存在取舍：预测框{earlier["total_predictions"]}→{latest["total_predictions"]}，'
                   f'已标定位{earlier["known_arrows_localized_iou_0_5"]}/{earlier["known_arrows"]}'
                   f'→{latest["known_arrows_localized_iou_0_5"]}/{latest["known_arrows"]}。未确认整体改善，不晋升默认模型。')
    summary = {
        'schema': 'song_arrow_crossclip_progress_v3', 'created_at': datetime.now().astimezone().isoformat(),
        'latest_experimental_checkpoint': str(checkpoint.relative_to(ROOT)), 'checkpoint_sha256': checkpoint_hash,
        'default_inference_checkpoint': 'outputs/road_training/yolov8n_arrow_sparse_v2/train/weights/last.pt',
        'experimental_checkpoint_promoted_to_default': False,
        'training_frames': current['training_frames'], 'training_known_arrows': current['training_known_arrows'],
        'training_known_matches': current['known_training_matches_iou_0_5'],
        'epochs_completed': training['epochs_completed'],
        'training_change': args.change_description,
        'classification_review': training.get('classification_review'),
        'recorded_optimizer_steps': training['optimizer_step_values_recorded_in_checkpoint'], 'device': training['device'],
        'diagnostic_frames': current['held_out_frames'], 'diagnostic_clip': current['held_out_clip'],
        'known_diagnostic_arrows': latest['known_arrows'],
        'comparison': {name: {k: run[k] for k in ('checkpoint_sha256', 'known_arrows_localized_iou_0_5', 'total_predictions')}
                       for name, run in [('frozen_baseline', baseline), ('previous_model', earlier), ('current_model', latest)]},
        'same_prediction_settings': current['same_prediction_settings'],
        'evaluation_report': str((args.evaluation/'report.json').relative_to(ROOT)),
        'evaluation_sha256': digest(args.evaluation/'report.json'),
        'prior_evaluation_sha256': digest(args.previous/'report.json'),
        'comparison_reference_report': str((args.previous/'report.json').relative_to(ROOT)),
        'standalone_image_only_reload_verified': True, 'frozen_baseline_reproduced': True,
        'diagnostic_images_used_in_parameter_updates': False, 'diagnostic_images_used_for_development': True,
        'independent_AP': None, 'independent_precision': None, 'formal_training_ready': False,
        'direction_output_available': False, 'lane_model_updated': False,
        'outcome': outcome, 'company_originals_access_this_iteration': 'none; Song copies only',
        'limitations': current['limits'],
    }
    error_review = None
    if additional:
        reference = additional['runs'][1]
        summary['additional_reference'] = {
            'source_report': str((args.additional_reference.resolve()/'report.json').relative_to(ROOT)),
            'checkpoint_sha256': reference['checkpoint_sha256'],
            'known_matches': reference['known_arrows_localized_iou_0_5'],
            'total_predictions': reference['total_predictions'],
        }
    if args.error_review:
        args.error_review = args.error_review.resolve()
        error_review = read_json(args.error_review/'report.json')
        if error_review['cases'][1]['checkpoint_sha256'] != checkpoint_hash:
            raise ValueError('False-detection review checkpoint differs')
        summary['user_confirmed_false_detection_review'] = str((args.error_review/'report.json').relative_to(ROOT))
        summary['tracked_lane_dash_false_detections'] = len(error_review['cases'][1]['tracked_false_detections'])
        feedback_frame = next(r for r in latest['records'] if r['frame'] == error_review['frame'])
        summary['feedback_frame_known_arrow_matches'] = len(feedback_frame['matches'])
        summary['feedback_frame_known_arrow_count'] = len(feedback_frame['known_boxes'])
        if summary['tracked_lane_dash_false_detections']:
            outcome = '白色车道虚线仍被误判为箭头，当前检测效果未达标。'
        elif len(feedback_frame['matches']) < len(feedback_frame['known_boxes']):
            outcome = (f'开发检查的已标定位{latest["known_arrows_localized_iou_0_5"]}/{latest["known_arrows"]}。'
                       '用户指出的原虚线误检框本轮未再出现，但同帧真实箭头存在漏检，模型效果仍未达标。')
        summary['outcome'] = outcome
    (out/'report.json').write_text(json.dumps(summary, ensure_ascii=False, indent=2)+'\n')
    page = '''<!doctype html><html lang="zh-CN"><meta charset="utf-8"><meta name="viewport" content="width=device-width, initial-scale=1">
<title>Song · 路面箭头检测进度</title><style>
body{font:17px system-ui,sans-serif;line-height:1.7;margin:28px auto;padding:0 22px;max-width:1440px;background:#f4f7fb;color:#17233b}
h1{font-size:30px}h2{font-size:21px}.notice{padding:18px;border-left:5px solid #b66a10;background:#fff1d6}
section{background:white;border:1px solid #dde4ef;padding:20px;margin:22px 0;border-radius:10px}
.pair{display:grid;grid-template-columns:1fr 1fr;gap:18px}figure{margin:0}figcaption{margin-bottom:10px;font-weight:600}
img{width:100%;height:auto;border-radius:6px}table{border-collapse:collapse;width:100%}td,th{padding:12px;text-align:left;border-bottom:1px solid #dde4ef}
a{color:#175bb3}code{overflow-wrap:anywhere}@media(max-width:850px){.pair{grid-template-columns:1fr}}
</style><h1>路面箭头检测：本轮训练结果</h1>'''
    page += f'<p class="notice">{outcome}</p><p>本轮新增训练已完成：640×640输入，CPU，{training["epochs_completed"]}轮，'
    page += f'{max(training["optimizer_step_values_recorded_in_checkpoint"])}次优化更新。训练使用{current["training_frames"]}帧、{current["training_known_arrows"]}个已标箭头；本轮调整：{html.escape(args.change_description)}。绿色框全部是模型输出。</p>'
    if error_review:
        error_link = '../'+str((args.error_review/'index.html').relative_to(REPORTS))
        before_count = len(error_review['cases'][0]['tracked_false_detections'])
        after_count = len(error_review['cases'][1]['tracked_false_detections'])
        page += (f'<section><h2>用户指出的虚线误检</h2><p>同一处白色车道虚线，匹配误检框{before_count}→{after_count}个。'
                 f'该帧真实箭头匹配{len(feedback_frame["matches"])}/{len(feedback_frame["known_boxes"])}。'
                 f'页面中箭头文字来自模型类别输出，属于需要核查的预测。</p><a href="{html.escape(error_link, quote=True)}">打开虚线误检的放大对照</a></section>')
    page += '<section><h2>相同6帧，相同推理设置</h2><table><thead><tr><th>模型阶段</th><th>已知箭头定位匹配</th><th>整图预测框总数</th></tr></thead><tbody>'
    page += ''.join(rows)+'</tbody></table>'
    page += '<p>统一分数门限0.25，NMS IoU 0.7，640输入；原图完整缩放并居中填充。框IoU≥0.5，一对一匹配。没有用手工路面ROI筛掉预测，也没有提高门限隐藏框。</p>'
    page += '<p><strong>匹配数不是准确率，额外框数也不直接等于误报数。</strong>这6帧只有6个已知框草案，未知区域未完整标注；画面仍可见额外响应，因此没有计算完整AP或精确率。请点图片放大核对。</p></section>'
    if current['same_prediction_settings'].get('padding_only_boxes_excluded'):
        page += (f'<p>本次统一排除仅落在填充区、还原后面积为零的框。上轮排除{earlier.get("discarded_padding_only_boxes", 0)}个，'
                 f'本轮排除{latest.get("discarded_padding_only_boxes", 0)}个；所有与原图有非空交集的框均保留。旧页面含填充框的总数不直接与本表比较。</p>')
    page += ''.join(cards)
    page += '<section><h2>当前可以确定的进度</h2>'
    page += f'<p>训练来源的{current["training_known_arrows"]}个已标目标匹配{current["known_training_matches_iou_0_5"]}/{current["training_known_arrows"]}，仅用于检查拟合。此次检查片段16-33-35没有参与参数更新，但已用于选择分辨率与后续开发；它不是未触碰的最终测试，地点是否重复也尚未排除。</p>'
    page += '<p>当前只检测Arrow区域，不输出直行、左转、右转或掉头类型。车道几何线仍需独立完成。新增标注与背景审核是助手视觉草案，尚未独立复核。本轮仅读取Song内副本，未访问或修改公司原始数据。</p>'
    page += '<p>下一步优先扩充不同路段的完整箭头与困难背景标注，按行程和物理地点隔离验证；先解决漏检和额外响应，再接入方向属性。继续增加同一小批图的轮数不能替代这一步。</p></section>'
    page += '<section><h2>记录与复现</h2><p>最新权重是实验版本，保留所有旧模型，未自动替换默认推理权重。</p>'
    page += '<p><code>'+html.escape(str(checkpoint.relative_to(ROOT)))+'</code></p><p>'
    for label, path in [('本轮逐帧结果', args.evaluation/'index.html'), ('对照模型结果', args.previous/'index.html'),
                        ('训练标注与片段划分', REPORTS/'crossclip_annotation_v1/annotations/index.html'),
                        ('本轮监督审核', args.review.resolve()),
                        ('实际训练记录', args.training/'report.json'), ('无标签独立入口检查', args.training/'standalone_reload_check/prediction.json')]:
        href = '../'+str(path.relative_to(REPORTS))
        page += f'<a href="{html.escape(href, quote=True)}">{label}</a> · '
    page += '<a href="report.json">本页数据记录</a></p></section></html>'
    (out/'index.html').write_text(page)
    # Check report assets before publishing the fixed path. Preserve the whole old page.
    current_dir = REPORTS/'arrow_detection_current'
    stamp = datetime.now().strftime('%Y%m%d-%H%M%S-%f')
    archive = REPORTS/f'arrow_detection_archive_{stamp}'
    staging = REPORTS/f'.arrow_detection_staging_{stamp}'
    shutil.copytree(out, staging)
    if current_dir.exists():
        current_dir.rename(archive)
    staging.rename(current_dir)
    (out/'publication.json').write_text(json.dumps({'current': str(current_dir.relative_to(ROOT)),
        'previous_report_archive': str(archive.relative_to(ROOT)) if archive.exists() else None}, ensure_ascii=False, indent=2)+'\n')
    print(json.dumps(summary, ensure_ascii=False, indent=2))
    print('http://127.0.0.1:8765/arrow_detection_current/index.html')


if __name__ == '__main__':
    main()
