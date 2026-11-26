#!/usr/bin/env python3
"""Export visual background review around eight existing training frames."""
import hashlib
import json
from pathlib import Path
import shutil

import cv2
import numpy as np
import yaml

ROOT = Path(__file__).resolve().parents[1]

# Coordinates reviewed on the original 960x540 Song image copies. These areas
# contain tiny distant markings or occlusion and remain without new negatives.
UNCERTAIN_REGIONS = {
    '2026-08-26-16-23-35_frame_000110': [[350, 245, 610, 333]],
    '2026-08-26-16-23-35_frame_001300': [[350, 240, 585, 315]],
    '2026-08-26-16-23-35_frame_001450': [[350, 240, 550, 330]],
    '2026-08-26-16-23-35_frame_002900': [[0, 240, 390, 345], [390, 240, 600, 305]],
    '2026-08-26-16-54-44_frame_000640': [[200, 240, 960, 320]],
    '2026-08-26-16-54-44_frame_001520': [[200, 240, 620, 315], [0, 310, 405, 432]],
    '2026-08-26-16-54-44_frame_001680': [[350, 235, 650, 315], [540, 310, 660, 350]],
    '2026-08-26-16-54-44_frame_002640': [[280, 240, 600, 325]],
}


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def reviewed_background(shape, boxes, uncertain_regions):
    if shape != (540, 960):
        raise ValueError('Review requires 960x540 source images')
    known = np.ones(shape, dtype=bool)
    for x1, y1, x2, y2 in boxes:
        if not (0 <= x1 < x2 <= 960 and 0 <= y1 < y2 <= 540):
            raise ValueError('Invalid arrow box')
        known[max(0, y1-12):min(540, y2+12), max(0, x1-12):min(960, x2+12)] = False
    for x1, y1, x2, y2 in uncertain_regions:
        if not (0 <= x1 < x2 <= 960 and 0 <= y1 < y2 <= 540):
            raise ValueError('Invalid uncertain region')
        known[y1:y2, x1:x2] = False
    return known


def model_mask(known):
    # Conservative 3x3 source footprint, repeated twice for the 640 input.
    reduced = known.reshape(180, 3, 320, 3).all(axis=(1, 3))
    result = np.zeros((640, 640), dtype=bool)
    result[140:500] = np.repeat(np.repeat(reduced, 2, axis=0), 2, axis=1)
    return result


def main():
    source = ROOT/'data/processed/company_arrow_yolo_foreground_640_v4'
    output = ROOT/'data/processed/company_arrow_yolo_surroundings_640_v6'
    review = ROOT/'outputs/road_training/arrow_surroundings_review_v1'
    if output.exists() or review.exists():
        raise SystemExit('Use a new export directory')
    bundle = ROOT/'outputs/road_training/crossclip_annotation_v1/annotations/annotations.json'
    annotations = json.loads(bundle.read_text())
    records = {r['frame']: r for r in annotations['records'] if r['assignment'] == 'train'}
    if set(records) != set(UNCERTAIN_REGIONS):
        raise ValueError('Visual review frame list differs from training annotations')
    manifest = json.loads((source/'manifest.json').read_text())
    prepared = []
    for row in manifest['images']:
        if row['source_clip'] == manifest['held_out_clip']:
            raise ValueError('Diagnostic clip entered training')
        for field, hash_field in [('image', 'image_sha256'), ('labels', 'label_sha256'),
                                  ('known_background_mask', 'known_background_sha256')]:
            if digest(source/row[field]) != row[hash_field]:
                raise ValueError('Source training dataset changed')
        if row['source_frame'] not in records:
            continue
        annotation = records[row['source_frame']]
        image_path = ROOT/annotation['image']
        if digest(image_path) != annotation['image_sha256']:
            raise ValueError('Reviewed original image copy changed')
        image = cv2.imread(str(image_path))
        known = reviewed_background(image.shape[:2], annotation['boxes_xyxy'], UNCERTAIN_REGIONS[row['source_frame']])
        addition = model_mask(known)
        before = cv2.imread(str(source/row['known_background_mask']), cv2.IMREAD_UNCHANGED)
        content_known = model_mask(np.ones((540, 960), dtype=bool))
        after = before.copy()
        # Earlier masks protected the boxes with a narrower margin. Apply this
        # review consistently and record any old negatives restored to unknown.
        after[content_known] = np.where(addition[content_known], 0, 255)
        prepared.append((row, annotation, image, known, before, after))
    shutil.copytree(source, output, ignore=shutil.ignore_patterns('*.cache'))
    review.mkdir(parents=True)
    review_records = []
    cards = []
    for row, annotation, image, known, before, after in prepared:
        mask_path = output/row['known_background_mask']
        if not cv2.imwrite(str(mask_path), after):
            raise OSError('Cannot write training mask')
        row['known_background_sha256'] = digest(mask_path)
        row['known_background_pixels'] = int((after == 0).sum())
        row['unknown_pixels'] = int((after == 255).sum())
        frame = row['source_frame']
        preview = image.copy()
        preview[known] = (preview[known]*.7 + np.array([190, 215, 255])*.3).astype(np.uint8)
        for x1, y1, x2, y2 in annotation['boxes_xyxy']:
            cv2.rectangle(preview, (x1, y1), (x2, y2), (0, 210, 0), 2)
        for x1, y1, x2, y2 in UNCERTAIN_REGIONS[frame]:
            cv2.rectangle(preview, (x1, y1), (x2, y2), (255, 100, 150), 2)
        filename = frame+'.jpg'
        if not cv2.imwrite(str(review/filename), preview):
            raise OSError('Cannot write review image')
        review_records.append({'frame': frame, 'image': annotation['image'],
                               'image_sha256': annotation['image_sha256'],
                               'protected_arrow_boxes': annotation['boxes_xyxy'], 'arrow_margin': 12,
                               'uncertain_regions': UNCERTAIN_REGIONS[frame],
                               'new_negative_pixels': int(((before == 255) & (after == 0)).sum()),
                               'old_negative_pixels_restored_to_unknown': int(((before == 0) & (after == 255)).sum()),
                               'reviewer': 'assistant_visual_draft'})
        cards.append(f'<section><h2>{frame}</h2><img src="{filename}" alt="训练图背景审核"></section>')
    manifest['parent_manifest_sha256'] = digest(source/'manifest.json')
    manifest['surroundings_background_review'] = str((review/'review.json').relative_to(ROOT))
    (output/'manifest.json').write_text(json.dumps(manifest, ensure_ascii=False, indent=2)+'\n')
    (output/'data.yaml').write_text(yaml.safe_dump({'path': str(output), 'train': 'images/train',
                                                  'val': 'images/train', 'names': {0: 'Arrow'}}, sort_keys=False))
    (output/'README.md').write_text('''# 路面箭头周边背景复核

沿用23张训练图、20个框。逐图审核8张新增训练图的建筑、植被、路边车辆及清晰可见路面，扩展明确背景。箭头框及12像素边界受保护，远处小标记和遮挡区域按逐图记录保留未知。旧mask中落入本次保护边界的负像素恢复未知，数量记录在review.json。背景mask使用完整像素足迹保守缩放，填充区保持忽略。

标注属于助手视觉草案，训练采用SparseArrowV8Loss。实际推理接收完整图像。6张开发诊断图已经用于开发，地理独立性仍待核验。所有输入来自Song副本。
''')
    changed = {Path(row['known_background_mask']) for row, *_ in prepared}
    changed.update(map(Path, ['manifest.json', 'data.yaml', 'README.md']))
    for path in source.rglob('*'):
        relative = path.relative_to(source)
        if path.is_file() and path.suffix != '.cache' and relative not in changed:
            if digest(path) != digest(output/relative):
                raise ValueError('Existing training file changed during copy')
    report = {'schema': 'song_arrow_surroundings_review_v1', 'training_frames': 23, 'known_arrow_boxes': 20,
              'records': review_records, 'new_negative_pixels': sum(r['new_negative_pixels'] for r in review_records),
              'old_negative_pixels_restored_to_unknown': sum(r['old_negative_pixels_restored_to_unknown'] for r in review_records),
              'images_and_boxes_byte_identical': True, 'diagnostic_images_used_for_updates': False,
              'geographic_independence_established': False, 'annotation_sha256': digest(bundle),
              'company_source_access': 'none; Song copies only'}
    (review/'review.json').write_text(json.dumps(report, ensure_ascii=False, indent=2)+'\n')
    (review/'index.html').write_text('''<!doctype html><html lang="zh-CN"><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>箭头周边背景审核</title><style>body{font:18px system-ui;line-height:1.7;max-width:1100px;margin:auto;padding:22px;background:#f4f7fb}section{background:white;padding:18px;margin:22px 0}h2{font-size:20px}img{width:100%}</style>
<h1>训练图中的周边背景</h1><p>浅色区域已审核为背景。绿色框是已有箭头标注，边缘保护12像素。粉色框覆盖远处小标记或遮挡区域，继续保持未知。审核记录为助手草案。</p>'''+''.join(cards)+'<p><a href="review.json">逐图记录</a></p></html>')
    print(json.dumps({k: v for k, v in report.items() if k != 'records'}, ensure_ascii=False, indent=2))


if __name__ == '__main__':
    main()
