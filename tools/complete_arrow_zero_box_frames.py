#!/usr/bin/env python3
"""Review old zero-box frames, recovering visible arrows and hard backgrounds."""
import hashlib
import json
from pathlib import Path
import shutil

import cv2
import numpy as np
import yaml

from prepare_arrow_detection_completeness import complete_detection_regions

ROOT = Path(__file__).resolve().parents[1]
ADDED_BOXES = {
    'frame_000428': [[466, 367, 535, 447]],
    'frame_000856': [[466, 367, 535, 447]],
    'frame_001284': [[466, 367, 535, 447]],
    'frame_001713': [[466, 367, 535, 447]],
    'frame_001779': [[463, 362, 535, 447], [681, 347, 815, 395]],
    'frame_002907': [[393, 362, 543, 425]],
}
UNCERTAIN = {
    'frame_000000': [[390, 245, 620, 320]],
    'frame_000428': [[380, 240, 610, 335], [0, 330, 360, 485], [570, 315, 960, 445]],
    'frame_000856': [[380, 240, 610, 335], [0, 330, 360, 485], [570, 315, 960, 445]],
    'frame_001284': [[380, 240, 610, 335], [0, 330, 360, 485], [570, 315, 960, 445]],
    'frame_001713': [[380, 240, 610, 335], [0, 330, 360, 485], [570, 315, 960, 445]],
    'frame_001779': [[380, 240, 680, 335], [0, 330, 370, 485], [825, 315, 960, 445]],
    'frame_002141': [[400, 240, 670, 325]],
    'frame_002569': [[410, 240, 745, 355]],
    'frame_002907': [[0, 260, 390, 435], [300, 235, 630, 340]],
    'frame_002998': [[0, 400, 225, 525], [360, 220, 600, 340]],
}


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def main():
    source = ROOT/'data/processed/company_arrow_yolo_complete_regions_640_v8'
    output = ROOT/'data/processed/company_arrow_yolo_recovered_labels_640_v9'
    review = ROOT/'outputs/road_training/arrow_zero_box_frame_review_v1'
    if output.exists() or review.exists():
        raise SystemExit('Use new export directories')
    manifest = json.loads((source/'manifest.json').read_text())
    if {r['source_frame'] for r in manifest['images'] if r['box_count'] == 0} != set(UNCERTAIN):
        raise ValueError('Unexpected zero-box input frames')
    shutil.copytree(source, output, ignore=shutil.ignore_patterns('*.cache'))
    review.mkdir(parents=True)
    review_records, cards, changed = [], [], set()
    for row in manifest['images']:
        if row['source_clip'] == manifest['held_out_clip']:
            raise ValueError('Diagnostic clip entered training')
        frame = row['source_frame']
        if frame not in UNCERTAIN:
            continue
        image_path = ROOT/'data/processed/company_lane_pilot_v7'/frame/'image.jpg'
        image = cv2.imread(str(image_path))
        if image is None or image.shape[:2] != (540, 960):
            raise ValueError('Unexpected native training copy')
        if digest(image_path) != row['source_image_sha256']:
            raise ValueError('Native image differs from the source used for training export')
        boxes = ADDED_BOXES.get(frame, [])
        known = np.ones((540, 960), dtype=bool)
        for x1, y1, x2, y2 in UNCERTAIN[frame]:
            known[y1:y2, x1:x2] = False
        for x1, y1, x2, y2 in boxes:
            if not known[y1:y2, x1:x2].all():
                raise ValueError('New visible arrow overlaps ambiguous region')
        labels = []
        for x1, y1, x2, y2 in boxes:
            labels.append([0, (x1+x2)/1920, ((y1+y2)/3+140)/640,
                           (x2-x1)/960, (y2-y1)/960])
        label_path = output/row['labels']
        label_path.write_text(''.join('0 '+' '.join(f'{v:.9f}' for v in label[1:])+'\n' for label in labels))
        row['label_sha256'] = digest(label_path)
        row['box_count'] = len(boxes)
        row['image_box_review'] = str((review/'report.json').relative_to(ROOT))
        mask_path = output/row['classification_review_mask']
        encoded = complete_detection_regions(UNCERTAIN[frame])
        if not cv2.imwrite(str(mask_path), encoded):
            raise OSError('Cannot write classification review mask')
        row['classification_review_sha256'] = digest(mask_path)
        # These newly recovered boxes were unknown in the old semantic masks.
        semantic_background = cv2.imread(str(source/row['known_background_mask']), cv2.IMREAD_UNCHANGED)
        for x1, y1, x2, y2 in boxes:
            left, top = int(x1*2/3), int(y1*2/3+140)
            right, bottom = int(np.ceil(x2*2/3)), int(np.ceil(y2*2/3+140))
            if (semantic_background[top:bottom, left:right] == 0).any():
                raise ValueError('Recovered arrow conflicts with prior explicit semantic background')
        preview = image.copy()
        preview[known] = (preview[known]*.75 + np.array([190, 215, 255])*.25).astype(np.uint8)
        for x1, y1, x2, y2 in boxes:
            cv2.rectangle(preview, (x1, y1), (x2, y2), (0, 210, 0), 2)
        for x1, y1, x2, y2 in UNCERTAIN[frame]:
            cv2.rectangle(preview, (x1, y1), (x2, y2), (255, 100, 150), 2)
        filename = frame+'.jpg'
        if not cv2.imwrite(str(review/filename), preview):
            raise OSError('Cannot write review preview')
        review_records.append({'frame': frame, 'native_image': str(image_path.relative_to(ROOT)),
                               'native_image_sha256': digest(image_path),
                               'training_image_sha256': row['image_sha256'],
                               'old_labelled_box_count': 0, 'new_boxes_xyxy': boxes,
                               'uncertain_regions': UNCERTAIN[frame],
                               'label_policy': 'visible arrow extent, including visible portion of occluded arrows',
                               'review_source': 'assistant visual draft; independent review pending'})
        cards.append(f'<section><h2>{frame}，补充{len(boxes)}个可见箭头框</h2><img src="{filename}"></section>')
        changed.update([Path(row['labels']), Path(row['classification_review_mask'])])
    manifest['arrow_box_count'] = sum(r['box_count'] for r in manifest['images'])
    manifest['parent_manifest_sha256'] = digest(source/'manifest.json')
    manifest['zero_box_frame_review'] = str((review/'report.json').relative_to(ROOT))
    manifest['limitations'] = ['28 labelled arrow observations across 23 existing training frames.',
                               'Several newly labelled frames repeat the same physical arrow while waiting at a signal.',
                               'Assistant visual drafts include visible portions of occluded arrows; independent label QC pending.',
                               'Six diagnostic frames remain outside parameter updates, but are already used for development.']
    (output/'manifest.json').write_text(json.dumps(manifest, ensure_ascii=False, indent=2)+'\n')
    (output/'data.yaml').write_text(yaml.safe_dump({'path': str(output), 'train': 'images/train',
                                                  'val': 'images/train', 'names': {0: 'Arrow'}}, sort_keys=False))
    (output/'README.md').write_text('''# 补齐旧零框帧的可见箭头与困难背景

23张训练图、28个箭头框。复查10张旧零框图，其中6帧新增7个可见箭头框，部分受车辆遮挡。4张仍为零框，远处及截断不清楚的标记用未知矩形保护。清晰道路中的白色车道虚线等作为检测背景监督。

多个等待红灯的帧重复同一物理箭头，样本计数为图像观测数。所有标注为助手视觉草案，独立质量复核仍待完成。图像与语义背景mask逐字节保留。检测完整性mask配合官方正样本分配使用。人工填充区为分类负监督，开发6帧只用于检查。
''')
    changed.update(map(Path, ['manifest.json', 'README.md', 'data.yaml']))
    for path in source.rglob('*'):
        rel = path.relative_to(source)
        if path.is_file() and path.suffix != '.cache' and rel not in changed:
            if path.read_bytes() != (output/rel).read_bytes():
                raise ValueError('Unexpected changed training file')
    report = {'schema': 'song_arrow_zero_box_review_v1', 'records': review_records,
              'training_frames': 23, 'labelled_arrow_observations': manifest['arrow_box_count'],
              'new_boxes': sum(len(r['new_boxes_xyxy']) for r in review_records),
              'reviewed_old_zero_box_frames': 10, 'new_independent_scenes': 0,
              'images_and_semantic_masks_unchanged': True, 'diagnostic_frames_used_for_updates': False,
              'company_original_access': 'none; Song image copies only'}
    (review/'report.json').write_text(json.dumps(report, ensure_ascii=False, indent=2)+'\n')
    (review/'index.html').write_text('''<!doctype html><html lang="zh-CN"><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1"><title>旧零框帧补标复核</title><style>body{font:18px system-ui;line-height:1.7;max-width:1100px;margin:auto;padding:22px}img{width:100%}section{margin:25px 0}h2{font-size:20px}</style><h1>旧零框帧中的可见箭头和白色虚线</h1><p>绿色框补充7个可见箭头观测，部分受车辆遮挡。粉色区域继续保持未知，其余审核区域提供检测监督。多个帧是同一静止位置的重复观测。此处为助手视觉草案。</p>'''+''.join(cards)+'<a href="report.json">逐图审核记录</a></html>')
    print(json.dumps({k: v for k, v in report.items() if k != 'records'}, ensure_ascii=False, indent=2))


if __name__ == '__main__':
    main()
