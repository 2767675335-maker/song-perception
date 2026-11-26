#!/usr/bin/env python3
"""Review foreground negatives in training clips, protecting every arrow box."""
import hashlib
import json
import shutil
from pathlib import Path

import cv2
import numpy as np
import yaml

from prepare_arrow_yolo_resolution import ROOT


def review_mask(shape, boxes, protected=()):
    """Explicit lower-region review; ambiguous instances remain unknown."""
    if shape != (540, 960):
        raise ValueError('Review coordinates require 960x540')
    known = np.zeros(shape, bool)
    known[350:] = True
    for x1, y1, x2, y2 in list(boxes)+list(protected):
        if not (0 <= x1 < x2 <= 960 and 0 <= y1 < y2 <= 540):
            raise ValueError('Review protection box outside image')
        known[max(0, y1-12):min(540, y2+12), max(0, x1-12):min(960, x2+12)] = False
    return known


def main():
    source = ROOT/'data/processed/company_arrow_yolo_sparse_crossclip_640_v3'
    out = ROOT/'data/processed/company_arrow_yolo_foreground_640_v4'
    review = ROOT/'outputs/road_training/arrow_foreground_review_v1'
    if out.exists() or review.exists():
        raise SystemExit('Refusing overwrite')
    bundle = ROOT/'outputs/road_training/crossclip_annotation_v1'
    annotations = json.loads((bundle/'annotations/annotations.json').read_text())
    train_records = {r['frame']: r for r in annotations['records'] if r['assignment'] == 'train'}
    if len(train_records) != 8:
        raise ValueError('Expected eight new training frames')
    manifest = json.loads((source/'manifest.json').read_text())
    protected = {'2026-08-26-16-54-44_frame_001520': [[0, 310, 405, 432]]}
    prepared = []
    for row in manifest['images']:
        frame = row['source_frame']
        if frame not in train_records:
            continue
        record = train_records[frame]
        path = ROOT/record['image']
        raw = path.read_bytes()
        if hashlib.sha256(raw).hexdigest() != record['image_sha256']:
            raise ValueError('Reviewed image changed')
        im = cv2.imdecode(np.frombuffer(raw, np.uint8), cv2.IMREAD_COLOR)
        known = review_mask(im.shape[:2], record['boxes_xyxy'], protected.get(frame, []))
        # Fully reviewed 3x3 source cells only; enlarge conservative320 mask to640.
        reduced = known.reshape(180, 3, 320, 3).all(axis=(1, 3))
        addition = np.zeros((640, 640), bool)
        addition[140:500] = cv2.resize(reduced.astype(np.uint8), (640, 360), interpolation=cv2.INTER_NEAREST) > 0
        previous = cv2.imread(str(source/row['known_background_mask']), cv2.IMREAD_UNCHANGED)
        after = previous.copy()
        after[addition] = 0
        if not np.all(after[:140] == 255) or not np.all(after[500:] == 255):
            raise ValueError('Padding must stay ignored')
        prepared.append((row, record, im, known, after, int(((previous == 255) & addition).sum())))
    shutil.copytree(source, out, ignore=shutil.ignore_patterns('*.cache'))
    review.mkdir(parents=True)
    records, cards = [], []
    for row, annotation, im, known, after, added in prepared:
        path = out/row['known_background_mask']
        assert cv2.imwrite(str(path), after)
        row['known_background_sha256'] = hashlib.sha256(path.read_bytes()).hexdigest()
        row['known_background_pixels'] = int((after == 0).sum())
        row['unknown_pixels'] = int((after == 255).sum())
        preview = im.copy()
        preview[known] = (preview[known]*.6 + np.array([170, 220, 255])*.4).astype(np.uint8)
        for x1, y1, x2, y2 in annotation['boxes_xyxy']:
            cv2.rectangle(preview, (x1, y1), (x2, y2), (0, 210, 0), 2)
        for x1, y1, x2, y2 in protected.get(row['source_frame'], []):
            cv2.rectangle(preview, (x1, y1), (x2, y2), (255, 100, 150), 2)
        name = row['source_frame']+'.jpg'
        assert cv2.imwrite(str(review/name), preview)
        records.append({'frame': row['source_frame'], 'image_sha256': annotation['image_sha256'],
                        'reviewed_lower_region': [0, 350, 960, 540], 'arrow_protection_margin': 12,
                        'protected_arrow_boxes': annotation['boxes_xyxy'],
                        'extra_ambiguous_regions': protected.get(row['source_frame'], []),
                        'new_negative_pixels_at_model_resolution': added,
                        'annotation_source': 'assistant_visual_draft_not_independently_verified',
                        'scope': 'Visible foreground contains no additional arrow outside protected labels/ambiguities.'})
        cards.append(f'<h2>{row["source_frame"]}</h2><img src="{name}">')
    manifest['parent_manifest_sha256'] = hashlib.sha256((source/'manifest.json').read_bytes()).hexdigest()
    manifest['foreground_background_review'] = 'outputs/road_training/arrow_foreground_review_v1/review.json'
    (out/'manifest.json').write_text(json.dumps(manifest, ensure_ascii=False, indent=2)+'\n')
    (out/'data.yaml').write_text(yaml.safe_dump({'path': str(out), 'train': 'images/train', 'val': 'images/train', 'names': {0: 'Arrow'}}, sort_keys=False))
    (out/'README.md').write_text('''# 640箭头训练：补充前景明确背景

23帧20个箭头和640输入保持不变。仅补充8张新增训练图可见前景的背景：y350以下，所有已标框及12像素边界保留未知；1520帧左侧被车遮挡的箭头区域保留未知。标签、图像以及6帧检查片段均未改。

审核为助手视觉草案，不等于独立质量验收。未知中远距离路面和填充区仍忽略。训练采用SparseArrowV8Loss，不能用普通无mask损失。训练外片段已用于尺度诊断，不属于未触碰最终验证。
''')
    report = {'schema': 'song_arrow_foreground_negative_review_v1', 'records': records,
              'total_new_negative_pixels_at_640': sum(r['new_negative_pixels_at_model_resolution'] for r in records),
              'training_frames': 23, 'training_known_arrows': 20, 'boxes_images_unchanged': True,
              'held_out_frames_used_for_training': False, 'inference_roi_filter': None,
              'source_access': 'Song copies only; no company source reads/writes'}
    (review/'review.json').write_text(json.dumps(report, ensure_ascii=False, indent=2)+'\n')
    (review/'index.html').write_text('''<!doctype html><html lang="zh-CN"><meta charset="utf-8"><meta name="viewport" content="width=device-width, initial-scale=1"><title>补充前景背景审核</title><style>body{font:18px system-ui,sans-serif;line-height:1.6;max-width:1100px;margin:auto;padding:20px}img{width:100%;height:auto}</style><h1>仅训练片段：补充可见前景的背景</h1><p>浅色区域新增明确背景，绿色框保留已有箭头，保护12像素边界。粉色框为仍不确定的区域，继续忽略。没有把图像外或整幅未知区域自动当背景。</p><p>这里只增加训练监督，推理仍使用整图。6帧检查片段未加入训练；图像与检测框均保持原样。新增审核仍为助手草案。</p>'''+''.join(cards)+'</html>')
    changed = {Path(row['known_background_mask']) for row, *_ in prepared} | {Path('manifest.json'), Path('README.md'), Path('data.yaml')}
    for path in source.rglob('*'):
        relative = path.relative_to(source)
        if path.is_file() and path.suffix != '.cache' and relative not in changed:
            assert path.read_bytes() == (out/relative).read_bytes()
    print(json.dumps({'reviewed_training_frames': len(records), 'negative_pixels_added': report['total_new_negative_pixels_at_640']}, indent=2))


if __name__ == '__main__':
    main()
