#!/usr/bin/env python3
"""Fixed-setting image-only checks for YOLO local-tile transfer learning."""
import argparse
import hashlib
import html
import json
import os
from pathlib import Path

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont

ROOT = Path(__file__).resolve().parents[1]


def box_iou(a, b):
    intersection = max(0, min(a[2], b[2])-max(a[0], b[0])) * max(0, min(a[3], b[3])-max(a[1], b[1]))
    union = (a[2]-a[0])*(a[3]-a[1])+(b[2]-b[0])*(b[3]-b[1])-intersection
    return intersection/union if union > 0 else 0.0


def match_boxes(predictions, targets, threshold=.5):
    """One-to-one greedy IoU diagnostic; a prediction cannot count twice."""
    pairs = sorted([(box_iou(p, t), i, j) for i, p in enumerate(predictions)
                    for j, t in enumerate(targets)], reverse=True)
    used_pred, used_target, matches = set(), set(), []
    for iou, i, j in pairs:
        if iou < threshold:
            break
        if i in used_pred or j in used_target:
            continue
        used_pred.add(i); used_target.add(j)
        matches.append({'prediction_index': i, 'target_index': j, 'box_iou': iou})
    return matches


def wholly_inside(box, rectangle):
    return rectangle[0] <= box[0] < box[2] <= rectangle[2] and rectangle[1] <= box[1] < box[3] <= rectangle[3]


def sparse_full_image_input(image, size):
    """Exactly match sparse training: full-frame AREA resize then central pad."""
    h, w = image.shape[:2]
    ratio = min(size/w, size/h)
    rw, rh = round(w*ratio), round(h*ratio)
    left, top = round((size-rw)/2-.1), round((size-rh)/2-.1)
    canvas = np.full((size, size, 3), 114, np.uint8)
    canvas[top:top+rh, left:left+rw] = cv2.resize(image, (rw, rh), interpolation=cv2.INTER_AREA)
    return canvas, (rw/w, rh/h), (left, top)


def restore_full_image_box(box, ratios, padding, source_shape):
    h, w = source_shape
    x1, y1, x2, y2 = box
    rx, ry = ratios; left, top = padding
    return [max(0.0, min(float(w), (x1-left)/rx)), max(0.0, min(float(h), (y1-top)/ry)),
            max(0.0, min(float(w), (x2-left)/rx)), max(0.0, min(float(h), (y2-top)/ry))]


def restore_full_image_detections(boxes, scores, ratios, padding, source_shape):
    """Exclude boxes wholly in padding; retain every nonempty image intersection."""
    if len(boxes) != len(scores):
        raise ValueError('Prediction boxes and scores differ in length')
    detections, discarded = [], 0
    for box, score in zip(boxes, scores):
        restored = restore_full_image_box(box, ratios, padding, source_shape)
        if restored[2] <= restored[0] or restored[3] <= restored[1]:
            discarded += 1
            continue
        detections.append({'box': restored, 'score': float(score), 'class': 'Arrow'})
    return detections, discarded


def draw_result(image, detections, filename, title):
    canvas = Image.fromarray(cv2.cvtColor(image, cv2.COLOR_BGR2RGB))
    draw = ImageDraw.Draw(canvas)
    font = ImageFont.truetype('/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc', 19)
    for detection in detections:
        a, b, c, d = detection['box']
        draw.rectangle((a, b, c, d), outline='#15d16e', width=3)
        label = f'箭头 {detection["score"]:.2f}'
        bounds = draw.textbbox((0, 0), label, font=font)
        tw, th = bounds[2], bounds[3]-bounds[1]
        tx, ty = min(max(0, a), max(0, canvas.width-tw-8)), max(0, b-th-10)
        draw.rectangle((tx, ty, tx+tw+8, ty+th+8), fill='#103626')
        draw.text((tx+4, ty+1-bounds[1]), label, font=font, fill='white')
    # Explicitly keep empty predictions visible, never replace them by labels.
    status = f'{title} · 预测 {len(detections)} 个箭头'
    bounds = draw.textbbox((0, 0), status, font=font)
    draw.rectangle((0, 0, min(canvas.width, bounds[2]+20), 36), fill='#17233b')
    draw.text((10, 3), status, font=font, fill='white')
    canvas.save(filename, quality=93)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--checkpoint', type=Path, default=ROOT/'outputs/road_training/yolov8n_arrow_pilot_v1/train/weights/last.pt')
    parser.add_argument('--output', type=Path, default=ROOT/'outputs/road_training/yolo_arrow_image_check_v1')
    parser.add_argument('--confidence', type=float, default=.25)
    parser.add_argument('--imgsz', type=int, default=640)
    parser.add_argument('--tile-imgsz', type=int, default=320, help='Check train tiles at their training input size')
    args = parser.parse_args()
    out = args.output.resolve()
    if (ROOT/'outputs').resolve() not in out.parents or out.exists() or not args.checkpoint.is_file():
        parser.error('Use existing checkpoint and new Song output')
    if not 0 < args.confidence < 1:
        parser.error('Invalid score threshold')
    config = args.checkpoint.resolve().parents[2]/'ultralytics_config'
    os.environ['YOLO_CONFIG_DIR'] = str(config)
    os.environ['YOLO_OFFLINE'] = 'true'
    import torch
    from ultralytics import YOLO
    torch.set_num_threads(2)
    checkpoint_raw = args.checkpoint.read_bytes()
    model = YOLO(str(args.checkpoint))
    if model.names != {0: 'Arrow'}:
        parser.error('Checkpoint is not the one-class Arrow detector')
    run_report_path = args.checkpoint.resolve().parents[2]/'report.json'
    training_report = json.loads(run_report_path.read_text()) if run_report_path.is_file() else {}
    sparse_full_scene = training_report.get('sparse_background_loss', False)
    # Images alone enter this function; labels are only read after prediction.
    def predict(path, size=None):
        input_image = str(path)
        source_shape, ratios, padding = None, None, None
        if sparse_full_scene:
            original = cv2.imread(str(path))
            if original is None:
                raise ValueError('Cannot decode input')
            source_shape = original.shape[:2]
            input_image, ratios, padding = sparse_full_image_input(original, size or args.imgsz)
        results = model.predict(source=input_image, device='cpu', imgsz=size or args.imgsz, conf=args.confidence,
                                iou=.7, max_det=100, augment=False, rect=False, save=False, verbose=False)
        boxes = results[0].boxes
        if sparse_full_scene:
            return restore_full_image_detections(boxes.xyxy.cpu().tolist(), boxes.conf.cpu().tolist(),
                                                 ratios, padding, source_shape)[0]
        return [{'box': [float(x) for x in box],
                 'score': float(score), 'class': 'Arrow'}
                for box, score in zip(boxes.xyxy.cpu().tolist(), boxes.conf.cpu().tolist())]

    out.mkdir(parents=True)
    train_root = ROOT/'data/processed/company_arrow_yolo_pilot_v1'
    tiles = json.loads((train_root/'manifest.json').read_text())['images']
    tile_records = []
    for index, row in enumerate(tiles):
        detections = predict(train_root/row['image'], args.tile_imgsz)
        im = cv2.imread(str(train_root/row['image']))
        h, w = im.shape[:2]
        labels = (train_root/row['labels']).read_text().splitlines()
        targets = []
        for line in labels:
            _, cx, cy, bw, bh = map(float, line.split())
            targets.append([(cx-bw/2)*w, (cy-bh/2)*h, (cx+bw/2)*w, (cy+bh/2)*h])
        matches = match_boxes([p['box'] for p in detections], targets)
        tile_records.append({'image': row['image'], 'ground_truth_count': len(targets),
                             'predictions': detections, 'matches': matches, 'source_frame': row['source_frame']})
        if targets:
            draw_result(im, detections, out/f'train_tile_{index}.jpg', '训练局部')

    pilot_root = ROOT/'data/processed/company_lane_pilot_v7'
    pilot_manifest = json.loads((pilot_root/'manifest.json').read_text())
    full_records, full_cards = [], []
    for row in pilot_manifest['frames']:
        if not row['arrow_instances']:
            continue
        folder = pilot_root/row['folder']
        detections = predict(folder/'image.jpg')
        # Do not count one predicted box as two known arrows.
        masks = cv2.imread(str(folder/'arrow_instances.png'), cv2.IMREAD_UNCHANGED)
        instances = json.loads((folder/'arrow_directions.json').read_text())['instances']
        targets = []
        for instance in instances:
            ys, xs = np.where(masks == instance['instance_id'])
            targets.append([int(xs.min()), int(ys.min()), int(xs.max())+1, int(ys.max())+1])
        matches = match_boxes([p['box'] for p in detections], targets)
        name = f'train_full_{row["folder"]}.jpg'
        draw_result(cv2.imread(str(folder/'image.jpg')), detections, out/name, '原训练来源整图')
        full_records.append({'frame': row['folder'], 'image_sha256': hashlib.sha256((folder/'image.jpg').read_bytes()).hexdigest(),
                             'predictions': detections, 'known_label_boxes': targets, 'matches': matches})
        full_cards.append(f'<h3>{html.escape(row["folder"])}</h3><img src="{name}"><p>已标箭头{len(targets)}个，框IoU≥0.5匹配{len(matches)}个；其余区域未完整标注。</p>')

    new_root = ROOT/'outputs/road_training/untrained_clip_check_v1'
    new_manifest = json.loads((new_root/'manifest.json').read_text())
    reviews = json.loads((new_root/'reviewed_road_diagnostic/negative_region_review.json').read_text())['frames']
    review_by_frame = {r['frame']: r for r in reviews}
    new_records, new_cards = [], []
    for row in new_manifest['frames']:
        path = new_root/row['view_image']
        raw = path.read_bytes()
        if hashlib.sha256(raw).hexdigest() != row['view_image_sha256']:
            raise ValueError('Diagnostic image changed')
        detections = predict(path)
        rectangles = review_by_frame[row['frame']]['negative_center_rectangles_half_open']
        known_negative = sum(any(wholly_inside(p['box'], rectangle) for rectangle in rectangles) for p in detections)
        name = f'new_{row["frame"]}.jpg'
        draw_result(cv2.imread(str(path)), detections, out/name, '未参与训练片段')
        new_records.append({'frame': row['frame'], 'image_sha256': row['view_image_sha256'],
                            'predictions': detections, 'predicted_boxes_wholly_in_reviewed_negative': known_negative,
                            'ground_truth_used_in_forward': False})
        new_cards.append(f'<h3>{row["frame"]}</h3><img src="{name}"><p>预测{len(detections)}个；完全落在已审背景内{known_negative}个。{("未检出不表示检测正确，路面箭头尚未完整标注。" if not detections else "绿色框是模型输出，仍需逐个复核。")}</p>')
    total_known = sum(len(r['known_label_boxes']) for r in full_records)
    matched_known = sum(len(r['matches']) for r in full_records)
    fit_matches = sum(len(r['matches']) for r in tile_records)
    new_count = sum(len(r['predictions']) for r in new_records)
    negatives_with_predictions = sum(bool(r['predictions']) for r in tile_records if r['ground_truth_count'] == 0)
    report = {'schema': 'song_yolo_arrow_image_check_v1', 'checkpoint_sha256': hashlib.sha256(checkpoint_raw).hexdigest(),
              'settings_fixed_before_inference': {'confidence': args.confidence, 'full_image_imgsz': args.imgsz, 'rect': False,
                                                  'training_tile_imgsz': args.tile_imgsz, 'nms_iou': .7, 'max_det': 100},
              'training_tile_positive_matches': fit_matches, 'training_tile_positive_boxes': 5,
              'training_negative_tiles_with_predictions': negatives_with_predictions, 'training_negative_tile_count': 10,
              'full_source_images': full_records, 'known_training_source_boxes': total_known,
              'known_training_source_matches_iou_0_5': matched_known,
              'diagnostic_clip_images': new_records, 'diagnostic_clip_prediction_count': new_count,
              'diagnostic_clip_boxes_wholly_in_reviewed_negative': sum(r['predicted_boxes_wholly_in_reviewed_negative'] for r in new_records),
              'training_tile_checks': tile_records, 'validation_AP': None, 'validation_precision': None, 'validation_recall': None,
              'inference_uses_only_image': True, 'manual_roi_filter': None, 'formal_training_ready': False,
              'training_used_sparse_full_scenes': sparse_full_scene,
              'full_image_preprocessing': 'AREA full-image resize + center padding, matching training' if sparse_full_scene else 'Ultralytics default letterbox',
              'tile_probe_note': 'Local crop-scale diagnostic; these tiles are not the current run training images.' if sparse_full_scene else 'Actual training tile checks',
              'limits': ['Training tiles are not independent validation; full source images share training arrows.',
                         'New six images are existing development diagnostics, not an untouched final benchmark.',
                         'Unknown whole-image areas remain unlabelled; no AP/precision/recall computed.',
                         'A lower prediction count alone can mean missed arrows, not better detection.',
                         'Scores are uncalibrated; this checkpoint detects Arrow only, no direction output.']}
    (out/'report.json').write_text(json.dumps(report, ensure_ascii=False, indent=2)+'\n')
    status = ('仍存在明显漏检，当前试验模型未通过验收。' if matched_known < total_known else
              '已覆盖已标来源箭头，仍需独立场景和误报复核，不能作为最终模型。')
    training_note = ('本版在15张真实场景图、7个已标箭头上微调，只监督明确背景和已标目标，未知区域忽略。' if sparse_full_scene else
                     '本版从本机YOLOv8n权重微调，只使用5个完整箭头局部和10张背景图。')
    page = '''<!doctype html><html lang="zh-CN"><meta charset="utf-8"><meta name="viewport" content="width=device-width, initial-scale=1">
<title>YOLO箭头检测试验</title><style>body{font:18px system-ui,sans-serif;line-height:1.65;margin:30px auto;padding:0 20px;max-width:1080px;color:#17233b;background:#f6f8fc}img{width:100%;height:auto;border-radius:10px}h1{font-size:30px}section{background:white;border:1px solid #e1e6f0;padding:20px;margin:20px 0;border-radius:12px}.status{padding:14px;background:#fff1cf;border-radius:8px}a{color:#175bb3}details{margin:20px 0}</style>
<h1>YOLOv8n · 路面箭头检测试验</h1>'''+f'<p class="status">{status}</p><p>{training_note}绿色框为实际预测，不画真实标签代替输出。分数门限{args.confidence}，整图推理尺寸{args.imgsz}。</p>'
    page += f'<section><h2>先检查有没有学会目标</h2><p>原来源整图7个已标箭头匹配 {matched_known}/{total_known}；局部缩放检查匹配 {fit_matches}/5；10张明确背景局部中{negatives_with_predictions}张有预测。这些均不能当独立验证精度。</p><p>现有新片段6帧共输出{new_count}个框。框少不能证明准确，仍需检查是否漏掉真实箭头。</p></section>'
    page += '<section><h2>新片段六帧</h2>'+''.join(new_cards)+'</section>'
    page += '<section><h2>原训练来源整图</h2>'+''.join(full_cards)+'</section>'
    method = ('真实整图训练使用稀疏监督：只在明确背景及官方分配的正目标位置计算分类梯度，未知区域忽略，原框回归与DFL保留。' if sparse_full_scene else
              '只对完整审核的局部图训练检测框，其余未知图像区域没有当作背景。')
    page += '<details><summary>数据、方法和限制</summary><p>'+method+'没有独立验证集，没有报告AP。方向组合属性仅保留在数据来源中，此检测器只输出Arrow一类。公司原文件未修改。</p><a href="report.json">完整检查记录</a> · <a href="../yolo_arrow_data_review_v1/index.html">训练局部与背景标注</a></details></html>'
    (out/'index.html').write_text(page)
    # A directly viewable artifact for the user who prefers images to reports.
    canvas = Image.new('RGB', (1980, 1960), '#f4f6f9')
    draw = ImageDraw.Draw(canvas)
    font = ImageFont.truetype('/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc', 31)
    draw.text((25, 20), f'YOLOv8n箭头试验 · 新片段输出{new_count}个框', font=font, fill='#17233b')
    draw.text((25, 68), f'训练来源整图已标箭头匹配 {matched_known}/{total_known}；{status}', font=font, fill='#9b3418')
    for index, row in enumerate(new_records):
        with Image.open(out/f'new_{row["frame"]}.jpg') as im:
            x = 20+(index % 2)*980; y = 145+(index//2)*590
            draw.text((x, y), row['frame'], font=font, fill='#17233b')
            canvas.paste(im.resize((960, 540)), (x, y+42))
    draw.text((25, 1915), '全部为模型预测；空图可能是漏检。尚无完整独立评估，不能当最终模型。', font=font, fill='#17233b')
    canvas.save(out/'results_overview.png')
    print(json.dumps({k: report[k] for k in ['training_tile_positive_matches', 'training_negative_tiles_with_predictions',
                                          'known_training_source_matches_iou_0_5', 'diagnostic_clip_prediction_count']}, indent=2))
    print(out/'index.html')


if __name__ == '__main__':
    main()
