#!/usr/bin/env python3
"""Track the user-confirmed lane-dash error without editing model predictions."""
import argparse
import hashlib
import json
from pathlib import Path
import sys

from PIL import Image, ImageDraw, ImageFont

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT/'tools'))
from evaluate_arrow_yolo_pilot import box_iou

FRAME = '2026-08-26-16-33-35_frame_001100'
REFERENCE = [298, 399, 355, 457]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--previous', required=True, type=Path)
    parser.add_argument('--current', required=True, type=Path)
    parser.add_argument('--output', required=True, type=Path)
    args = parser.parse_args()
    output = args.output.resolve()
    if (ROOT/'outputs/road_training') not in output.parents or output.exists():
        parser.error('Use a new Song report directory')
    annotations = json.loads((ROOT/'outputs/road_training/crossclip_annotation_v1/annotations/annotations.json').read_text())
    annotation = next(r for r in annotations['records'] if r['frame'] == FRAME)
    image_path = ROOT/annotation['image']
    if hashlib.sha256(image_path.read_bytes()).hexdigest() != annotation['image_sha256']:
        raise ValueError('Diagnostic image changed')
    image = Image.open(image_path).convert('RGB')
    output.mkdir(parents=True)
    records, cards = [], []
    font = ImageFont.truetype('/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc', 18)
    for label, source, name in [('修复前', args.previous, 'before'), ('修复后', args.current, 'after')]:
        report_path = source/'report.json'
        report = json.loads(report_path.read_text())
        run = report['runs'][1]
        row = next(r for r in run['records'] if r['frame'] == FRAME)
        if row['image_sha256'] != annotation['image_sha256']:
            raise ValueError('Evaluation image differs')
        tracked = [p for p in row['predictions'] if box_iou(p['box'], REFERENCE) >= .5]
        # The crop is for visual review after full-frame prediction only.
        view = image.crop((240, 340, 420, 490)).resize((540, 450))
        draw = ImageDraw.Draw(view)
        for p in tracked:
            x1, y1, x2, y2 = p['box']
            draw.rectangle(((x1-240)*3, (y1-340)*3, (x2-240)*3, (y2-340)*3), outline='#e02c38', width=3)
            draw.text(((x1-240)*3, max(0, (y1-340)*3-27)), f'虚线误检 {p["score"]:.2f}', font=font, fill='#a00014', stroke_width=1, stroke_fill='white')
        filename = name+'.jpg'
        view.save(output/filename, quality=94)
        records.append({'stage': name, 'checkpoint_sha256': run['checkpoint_sha256'],
                        'source_report_sha256': hashlib.sha256(report_path.read_bytes()).hexdigest(),
                        'tracked_false_detections': tracked, 'full_frame_predictions': row['predictions'],
                        'display_image': filename})
        cards.append(f'<figure><figcaption>{label}，该处虚线匹配误检{len(tracked)}个</figcaption><img src="{filename}"></figure>')
    result = {'schema': 'song_user_confirmed_lane_dash_false_positive_v1', 'frame': FRAME,
              'image_sha256': annotation['image_sha256'], 'object_type': 'white lane dash',
              'review_source': 'user explicitly confirmed this marked lane dash is not an arrow',
              'reference_box_xyxy': REFERENCE, 'matching_box_iou': .5,
              'cases': records, 'diagnostic_frame_used_for_training': False,
              'predictions_changed_by_review': False,
              'meaning': 'A localized error check on an existing development frame, not complete precision.'}
    (output/'report.json').write_text(json.dumps(result, ensure_ascii=False, indent=2)+'\n')
    (output/'index.html').write_text('''<!doctype html><html lang="zh-CN"><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>白色虚线误检复核</title><style>body{font:18px system-ui;line-height:1.7;max-width:1150px;margin:auto;padding:25px}.pair{display:flex;flex-wrap:wrap;gap:20px}figure{margin:0;flex:1;min-width:300px}img{width:100%}</style>
<h1>用户指出的白色车道虚线</h1><p>红框表示将白色虚线误判为箭头的预测。模型先对完整图像推理，再用同一位置核对。图中局部放大仅用于查看。</p><div class="pair">'''+''.join(cards)+'</div><p>该帧属于开发检查，未加入参数更新。此处结果仅核对这一处虚线，完整误检率仍需完整标注。</p><a href="report.json">预测与复核记录</a></html>')
    print(json.dumps({'before_lane_dash_false_boxes': len(records[0]['tracked_false_detections']),
                      'after_lane_dash_false_boxes': len(records[1]['tracked_false_detections'])}, indent=2))


if __name__ == '__main__':
    main()
