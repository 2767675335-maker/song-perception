#!/usr/bin/env python3
"""Compare frozen before/after models on annotated held-out-clip images."""
import argparse
import hashlib
import html
import json
import os
from pathlib import Path
import sys

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT/'tools'))
from evaluate_arrow_yolo_pilot import sparse_full_image_input, restore_full_image_detections, match_boxes, draw_result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--training-run', type=Path, default=ROOT/'outputs/road_training/yolov8n_arrow_crossclip_v3')
    parser.add_argument('--dataset', type=Path, default=ROOT/'data/processed/company_arrow_yolo_sparse_crossclip_v2')
    parser.add_argument('--output', type=Path, default=ROOT/'outputs/road_training/crossclip_evaluation_v1')
    args = parser.parse_args()
    bundle = ROOT/'outputs/road_training/crossclip_annotation_v1'
    out = args.output.resolve()
    if (ROOT/'outputs').resolve() not in out.parents or out.exists():
        raise SystemExit('Refusing overwrite')
    training = args.training_run.resolve()
    checkpoint = training/'train/weights/last.pt'
    if not (training/'report.json').is_file():
        raise SystemExit('Training not completed')
    train_root = args.dataset.resolve()
    if (ROOT/'data/processed').resolve() not in train_root.parents:
        raise ValueError('Use local Song dataset')
    train_manifest = json.loads((train_root/'manifest.json').read_text())
    annotations_raw = (bundle/'annotations/annotations.json').read_bytes()
    annotations = json.loads(annotations_raw)
    heldout = [r for r in annotations['records'] if r['assignment'] == 'held_out_diagnostic']
    training_hashes = {r['source_image_sha256'] for r in train_manifest['images']}
    if any(r['source_clip'] == annotations['held_out_clip'] for r in train_manifest['images']):
        raise ValueError('Held-out clip leaked into training')
    if any(r['image_sha256'] in training_hashes for r in heldout):
        raise ValueError('Exact held-out image leaked into training')
    protocol = {key: annotations['fixed_training_protocol'][key]
                for key in ('imgsz', 'score_threshold', 'nms_iou')}
    protocol.update({'max_det': 100, 'rect': False, 'augment': False,
                     'padding_only_boxes_excluded': True,
                     'preprocessing': 'full_frame_AREA_resize_center_pad'})
    trained_report = json.loads((training/'report.json').read_text())
    input_size = trained_report['inference_preprocessing']['imgsz']
    protocol['imgsz'] = input_size
    os.environ['YOLO_CONFIG_DIR'] = str(training/'ultralytics_config')
    os.environ['YOLO_OFFLINE'] = 'true'
    import torch
    from ultralytics import YOLO
    torch.set_num_threads(2)
    out.mkdir(parents=True)
    models = [('before_expansion', bundle/'frozen_before_expansion.pt'), ('after_expansion', checkpoint)]
    runs = []
    for name, path in models:
        model = YOLO(str(path))
        records = []
        for row in heldout:
            image_path = ROOT/row['image']
            raw = image_path.read_bytes()
            if hashlib.sha256(raw).hexdigest() != row['image_sha256']:
                raise ValueError('Annotated held-out image changed')
            image = cv2.imdecode(np.frombuffer(raw, np.uint8), 1)
            canvas, ratios, padding = sparse_full_image_input(image, protocol['imgsz'])
            # No annotation boxes or manual region gates enter model prediction.
            predicted = model.predict(canvas, imgsz=protocol['imgsz'], device='cpu',
                                      conf=protocol['score_threshold'], iou=protocol['nms_iou'],
                                      max_det=100, rect=False, augment=False, save=False, verbose=False)[0]
            detections, discarded = restore_full_image_detections(
                predicted.boxes.xyxy.cpu().tolist(), predicted.boxes.conf.cpu().tolist(), ratios, padding, image.shape[:2])
            matches = match_boxes([d['box'] for d in detections], row['boxes_xyxy'])
            filename = f'{name}_{row["frame"]}.jpg'
            draw_result(image, detections, out/filename, '训练外片段 · '+('扩充前' if name == 'before_expansion' else '扩充后'))
            records.append({'frame': row['frame'], 'image_sha256': row['image_sha256'],
                            'predictions': detections, 'known_boxes': row['boxes_xyxy'], 'matches': matches,
                            'discarded_padding_only_boxes': discarded,
                            'display_image': filename, 'ground_truth_used_in_forward': False})
        runs.append({'name': name, 'checkpoint_sha256': hashlib.sha256(path.read_bytes()).hexdigest(),
                     'records': records, 'known_arrows': sum(len(r['known_boxes']) for r in records),
                     'known_arrows_localized_iou_0_5': sum(len(r['matches']) for r in records),
                     'discarded_padding_only_boxes': sum(r['discarded_padding_only_boxes'] for r in records),
                     'total_predictions': sum(len(r['predictions']) for r in records)})
    model = YOLO(str(checkpoint))
    train_records = []
    for row in train_manifest['images']:
        if not row['box_count']:
            continue
        path = train_root/row['image']
        output = model.predict(str(path), imgsz=input_size, conf=.25, iou=.7, max_det=100,
                               rect=False, device='cpu', save=False, verbose=False)[0]
        predictions = [{'box': box, 'score': float(score), 'class': 'Arrow'}
                       for box, score in zip(output.boxes.xyxy.cpu().tolist(), output.boxes.conf.cpu().tolist())]
        targets = []
        for line in (train_root/row['labels']).read_text().splitlines():
            _, cx, cy, w, h = map(float, line.split())
            targets.append([(cx-w/2)*input_size, (cy-h/2)*input_size, (cx+w/2)*input_size, (cy+h/2)*input_size])
        matches = match_boxes([d['box'] for d in predictions], targets)
        train_records.append({'frame': row['source_frame'], 'predictions': predictions,
                              'known_boxes': targets, 'matches': matches})
    report = {'schema': 'song_arrow_crossclip_check_v1', 'runs': runs,
              'held_out_clip': annotations['held_out_clip'], 'held_out_frames': len(heldout),
              'held_out_images_used_for_parameter_updates': False, 'clip_assignment_fixed_before_predictions': True,
              'annotation_sha256': hashlib.sha256(annotations_raw).hexdigest(),
              'original_fixed_protocol': annotations['fixed_training_protocol'],
              'actual_training_protocol': {key: trained_report['training_settings'][key]
                                           for key in ('epochs', 'lr0', 'freeze', 'imgsz', 'warmup_epochs')},
              'resolution_selected_after_development_probe': input_size != annotations['fixed_training_protocol']['imgsz'],
              'same_prediction_settings': protocol, 'geographic_independence_established': False,
              'training_frames': train_manifest['training_images'], 'training_known_arrows': train_manifest['arrow_box_count'],
              'known_training_matches_iou_0_5': sum(len(r['matches']) for r in train_records),
              'training_checks': train_records, 'AP': None, 'precision': None, 'formal_training_ready': False,
              'limits': ['Held-out clip excluded from updates, but nearby clips may revisit the same physical arrows.',
                        'Known-arrow localization only: full images not exhaustively labelled, cannot infer complete precision/AP.',
                        'Added labels are assistant visual drafts, particularly small distant boxes need quality review.',
                        'This held-out check becomes development evidence; do not repeatedly tune on it as an untouched test.',
                        'Arrow region only; no direction output and no lane model change.']}
    (out/'report.json').write_text(json.dumps(report, ensure_ascii=False, indent=2)+'\n')
    before, after = runs
    cards = []
    for a, b in zip(before['records'], after['records']):
        cards.append(f'<section><h2>{a["frame"]}</h2><p>扩充前：预测{len(a["predictions"])}个，已标匹配{len(a["matches"])}/{len(a["known_boxes"])}。</p><img src="{a["display_image"]}"><p>扩充后：预测{len(b["predictions"])}个，已标匹配{len(b["matches"])}/{len(b["known_boxes"])}。</p><img src="{b["display_image"]}"></section>')
    outcome = f'已标箭头定位：扩充前 {before["known_arrows_localized_iou_0_5"]}/{before["known_arrows"]}，扩充后 {after["known_arrows_localized_iou_0_5"]}/{after["known_arrows"]}'
    training_link = html.escape(os.path.relpath(training/'report.json', out), quote=True)
    (out/'index.html').write_text('''<!doctype html><html lang="zh-CN"><meta charset="utf-8"><meta name="viewport" content="width=device-width, initial-scale=1"><title>跨片段箭头检查</title><style>body{font:18px system-ui,sans-serif;line-height:1.7;max-width:1060px;margin:30px auto;padding:0 20px;background:#f4f7fb;color:#17233b}img{width:100%;height:auto;border-radius:8px}section{background:#fff;border:1px solid #dde4ef;padding:18px;margin:20px 0;border-radius:10px}.notice{padding:15px;background:#fff0ce}a{color:#175bb3}</style><h1>YOLO箭头：新增片段后，检查训练外画面</h1><p class="notice">'''+outcome+'''。框IoU≥0.5，一对一匹配；这是已知标注的定位检查，不能当完整准确率。</p>
<p>训练从15帧7个箭头扩到23帧20个箭头；新增2个片段8帧13个框。第三片段16-33-35的6帧6个已标框排除训练。片段划分和标注先固定；320输入原定80轮。后续640输入来自已查看失败后的尺度诊断，因此不再视为独立调参外评估。</p>
<p>绿色框均为整图模型预测，未用真实框、路面ROI辅助前向。箭头分数不是准确率；这版只输出Arrow区域，不输出转向类型。</p>'''+''.join(cards)+'''
<section><h2>如何理解结果</h2><p>23帧中的20个箭头仍含重复物理对象；当前训练外片段可能与训练片段同地点，地理独立性尚未排除。小箭头标签是助手视觉草案，仍需独立质量复核。</p><p>只检查已标目标，整图未知区域没有自动当作背景，不能计算完整精确率、AP。此片段现已用于开发诊断，后续调参不能继续称作未触碰的测试集。</p><p><a href="report.json">逐图框与检查记录</a> · <a href="../crossclip_annotation_v1/annotations/index.html">新增标注与固定划分</a> · <a href="../yolov8n_arrow_crossclip_v3/report.json">实际训练记录</a></p></section></html>''')
    page = (out/'index.html').read_text().replace('../yolov8n_arrow_crossclip_v3/report.json', training_link)
    (out/'index.html').write_text(page)
    print(json.dumps({'heldout_before': before['known_arrows_localized_iou_0_5'],
                      'heldout_after': after['known_arrows_localized_iou_0_5'], 'heldout_known': after['known_arrows'],
                      'known_training_matches': report['known_training_matches_iou_0_5'],
                      'training_known': report['training_known_arrows']}, indent=2))
    print(out/'index.html')


if __name__ == '__main__':
    main()
