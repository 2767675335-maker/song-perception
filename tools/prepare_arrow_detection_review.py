#!/usr/bin/env python3
"""Add detection completeness inside existing tight boxes, without changing labels."""
import hashlib
import json
from pathlib import Path
import shutil

import cv2
import numpy as np
import yaml

ROOT = Path(__file__).resolve().parents[1]
PROTOCOL = 'known_background_and_tight_annotated_boxes_v1'


def reviewed_detection_mask(background, boxes, content_y):
    """0 means reviewed for detection, not necessarily semantic background.

    All arrows inside each existing tight box are already annotated. Official
    positive assignments remain positive, while unassigned anchors there can
    now be trained as negatives, as in fully annotated object detection.
    Keep only whole pixel footprints inside boxes; uncertainty margins remain.
    """
    if (background.ndim != 2 or background.shape[0] != background.shape[1] or
            not np.isin(background, [0, 255]).all()):
        raise ValueError('Expected square 0/255 background mask')
    size = background.shape[0]
    result = background.copy()
    for cx, cy, width, height in boxes:
        values = np.array([cx, cy, width, height], dtype=float)
        if not np.isfinite(values).all() or width <= 0 or height <= 0:
            raise ValueError('Invalid normalized box')
        left, top = (cx-width/2)*size, (cy-height/2)*size
        right, bottom = (cx+width/2)*size, (cy+height/2)*size
        if left < -1e-5 or right > size+1e-5 or top < content_y[0]-1e-5 or bottom > content_y[1]+1e-5:
            raise ValueError('Reviewed box outside image content')
        x1, y1 = int(np.ceil(left)), int(np.ceil(top))
        x2, y2 = int(np.floor(right)), int(np.floor(bottom))
        if x1 >= x2 or y1 >= y2:
            raise ValueError('Reviewed box has no full pixel footprint')
        result[y1:y2, x1:x2] = 0
    return result


def anchor_counts(mask):
    size = mask.shape[0]
    return {str(s): int((mask == 0).reshape(size//s, s, size//s, s).all(axis=(1, 3)).sum())
            for s in (8, 16, 32)}


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def main():
    source = ROOT/'data/processed/company_arrow_yolo_foreground_640_v4'
    out = ROOT/'data/processed/company_arrow_yolo_detection_review_640_v5'
    review = ROOT/'outputs/road_training/arrow_detection_review_v2'
    if out.exists() or review.exists():
        raise SystemExit('Refusing overwrite')
    manifest = json.loads((source/'manifest.json').read_text())
    if manifest['imgsz'] != 640:
        raise ValueError('Review requires the existing 640 dataset')
    prepared = []
    for row in manifest['images']:
        if row['source_clip'] == manifest['held_out_clip']:
            raise ValueError('Diagnostic clip entered training')
        for key, sha_key in [('image', 'image_sha256'), ('labels', 'label_sha256'),
                             ('known_background_mask', 'known_background_sha256')]:
            if digest(source/row[key]) != row[sha_key]:
                raise ValueError('Source dataset changed')
        labels = [list(map(float, line.split())) for line in (source/row['labels']).read_text().splitlines()]
        if any(len(label) != 5 or label[0] != 0 for label in labels) or len(labels) != row['box_count']:
            raise ValueError('Expected existing single-class boxes')
        bg = cv2.imread(str(source/row['known_background_mask']), cv2.IMREAD_UNCHANGED)
        mask = reviewed_detection_mask(bg, [label[1:] for label in labels], (140, 500))
        if (mask[:140] != 255).any() or (mask[500:] != 255).any():
            raise ValueError('Padding must remain unknown')
        prepared.append((row, bg, mask))
    shutil.copytree(source, out, ignore=shutil.ignore_patterns('*.cache'))
    (out/'reviewed_detection').mkdir()
    review.mkdir(parents=True)
    records = []
    for row, bg, mask in prepared:
        path = out/'reviewed_detection'/(Path(row['image']).stem+'.png')
        if not cv2.imwrite(str(path), mask):
            raise OSError('Cannot save review mask')
        row['classification_review_mask'] = str(path.relative_to(out))
        row['classification_review_sha256'] = digest(path)
        records.append({'frame': row['source_frame'], 'box_count': row['box_count'],
                        'new_reviewed_pixels': int(((bg == 255) & (mask == 0)).sum()),
                        'negative_eligible_anchors_before': anchor_counts(bg),
                        'negative_eligible_anchors_after': anchor_counts(mask)})
    manifest['parent_manifest_sha256'] = digest(source/'manifest.json')
    manifest['classification_review'] = PROTOCOL
    manifest['classification_review_values'] = {'0': 'fully annotated detection region; official assigner chooses positives',
                                               '255': 'unknown; positives still allowed'}
    manifest['classification_review_record'] = str((review/'report.json').relative_to(ROOT))
    (out/'manifest.json').write_text(json.dumps(manifest, ensure_ascii=False, indent=2)+'\n')
    (out/'data.yaml').write_text(yaml.safe_dump({'path': str(out), 'train': 'images/train', 'val': 'images/train', 'names': {0: 'Arrow'}}, sort_keys=False))
    explanation = '''# 箭头检测局部完整监督

沿用23帧20个框，不新增图像或框。原known_background语义mask逐字节保留；新增reviewed_detection仅表示检测标注完整的区域：原已审背景，加已有紧框内部。框内的官方正分配保留；其余未分配网格接受标准检测分类负监督。没有把箭头油漆像素改成背景语义标签。

框外未知和不确定边界仍忽略，填充区仍忽略，6帧开发诊断不进入训练。所有框沿用助手视觉草案，未经独立复核；不是完整整图标注或独立验证。必须使用支持classification_review的SparseArrowV8Loss。
'''
    (out/'README.md').write_text(explanation)
    report = {'schema': 'song_arrow_detection_review_v1', 'protocol': PROTOCOL,
              'training_frames': manifest['training_images'], 'training_boxes': manifest['arrow_box_count'],
              'records': records, 'new_reviewed_pixels': sum(r['new_reviewed_pixels'] for r in records),
              'negative_eligible_anchors_added': sum(sum(r['negative_eligible_anchors_after'].values())-sum(r['negative_eligible_anchors_before'].values()) for r in records),
              'images_labels_semantic_background_unchanged': True, 'new_independent_scenes': 0,
              'diagnostic_images_used_for_updates': False, 'source_access': 'Song copies only'}
    for path in source.rglob('*'):
        rel = path.relative_to(source)
        if path.is_file() and path.suffix != '.cache' and rel not in {Path('manifest.json'), Path('data.yaml'), Path('README.md')}:
            if digest(path) != digest(out/rel):
                raise ValueError('Existing source file changed in export')
    (review/'report.json').write_text(json.dumps(report, ensure_ascii=False, indent=2)+'\n')
    (review/'index.html').write_text('<!doctype html><html lang="zh-CN"><meta charset="utf-8"><title>箭头局部检测监督</title><body><h1>紧框内补充检测分类监督</h1><p>原图、框和背景语义mask保持原样。框内保留官方正分配，其余未分配网格参与标准检测负监督；框外未知区域不变。</p><p>没有增加独立样本，不能当作检测合格或准确率提升。</p><a href="report.json">逐帧审核记录</a></body></html>')
    print(json.dumps({k: v for k, v in report.items() if k != 'records'}, ensure_ascii=False, indent=2))


if __name__ == '__main__':
    main()
