#!/usr/bin/env python3
"""Export completely reviewed local tiles for a one-class YOLO arrow pilot."""
import hashlib
import json
from pathlib import Path

import cv2
import numpy as np
import yaml

ROOT = Path(__file__).resolve().parents[1]
# Rectangles reviewed directly in the local 960x540 image copies. Each positive
# tile contains exactly one complete, existing annotated arrow, no other arrow.
POSITIVE_TILES = [
    ('frame_002549', 3, [100, 328, 270, 435]),
    ('frame_002549', 2, [300, 330, 465, 438]),
    ('frame_002549', 1, [530, 325, 720, 435]),
    ('2026-08-26-16-44-44_frame_001595', 1, [440, 340, 570, 420]),
    ('2026-08-26-16-28-35_frame_002310', 1, [480, 320, 580, 420]),
]


def label_for_tile(instance_mask, instance_id, box):
    x1, y1, x2, y2 = box
    ys, xs = np.where(instance_mask == instance_id)
    if not len(xs):
        raise ValueError('Missing labelled instance')
    bounds = [int(xs.min()), int(ys.min()), int(xs.max()) + 1, int(ys.max()) + 1]
    if not (x1 <= bounds[0] < bounds[2] <= x2 and y1 <= bounds[1] < bounds[3] <= y2):
        raise ValueError('Tile cuts a labelled arrow')
    # Never silently drop a second labelled instance inside this local tile.
    other = set(np.unique(instance_mask[y1:y2, x1:x2])) - {0, instance_id}
    if other:
        raise ValueError('Tile contains another labelled arrow')
    left, top, right, bottom = bounds
    w, h = x2-x1, y2-y1
    normalized = [((left+right)/2-x1)/w, ((top+bottom)/2-y1)/h,
                  (right-left)/w, (bottom-top)/h]
    return bounds, normalized


def main():
    source = ROOT/'data/processed/company_lane_pilot_v7'
    out = ROOT/'data/processed/company_arrow_yolo_pilot_v1'
    preview = ROOT/'outputs/road_training/yolo_arrow_data_review_v1'
    if out.exists() or preview.exists():
        raise SystemExit('Refusing overwrite')
    manifest = json.loads((source/'manifest.json').read_text())
    row_by_name = {r['folder']: r for r in manifest['frames']}
    prepared = []
    for frame, instance_id, tile_box in POSITIVE_TILES:
        folder = source/frame
        image = cv2.imread(str(folder/'image.jpg'))
        instances = cv2.imread(str(folder/'arrow_instances.png'), cv2.IMREAD_UNCHANGED)
        bounds, normalized = label_for_tile(instances, instance_id, tile_box)
        item = next(x for x in json.loads((folder/'arrow_directions.json').read_text())['instances']
                    if x['instance_id'] == instance_id)
        x1, y1, x2, y2 = tile_box
        prepared.append((f'{frame}_arrow{instance_id}', image[y1:y2, x1:x2].copy(), [normalized], {
            'source_frame': frame, 'source_clip': row_by_name[frame]['clip'],
            'source_image_sha256': hashlib.sha256((folder/'image.jpg').read_bytes()).hexdigest(),
            'tile_box_half_open': tile_box, 'kind': 'complete_local_arrow_tile',
            'instance_id': instance_id, 'source_element_id': item['element_id'],
            'native_label_box': bounds, 'directions': item['directions'],
            'direction_targets': item['direction_targets'],
            'review': 'assistant_visual_draft; local tile reviewed as complete; needs independent review'}))
    # Larger, fully known background tiles; no arbitrary unlabelled road crops.
    negative_frames = ['frame_000000', 'frame_000856', 'frame_002141', 'frame_002998',
                       '2026-08-26-16-44-44_frame_001595']
    for frame in negative_frames:
        folder = source/frame
        image = cv2.imread(str(folder/'image.jpg'))
        labels = cv2.imread(str(folder/'arrow_region.png'), cv2.IMREAD_UNCHANGED)
        for index, box in enumerate([[0, 0, 320, 220], [600, 0, 920, 220]], 1):
            x1, y1, x2, y2 = box
            if not np.all(labels[y1:y2, x1:x2] == 0):
                raise ValueError('Negative tile contains unknown or positive pixels')
            prepared.append((f'{frame}_background{index}', image[y1:y2, x1:x2].copy(), [], {
                'source_frame': frame, 'source_clip': row_by_name[frame]['clip'],
                'source_image_sha256': hashlib.sha256((folder/'image.jpg').read_bytes()).hexdigest(),
                'tile_box_half_open': box, 'kind': 'fully_explicit_background',
                'all_source_pixels_label_zero': True}))
    (out/'images/train').mkdir(parents=True)
    (out/'labels/train').mkdir(parents=True)
    preview.mkdir(parents=True)
    records, cards = [], []
    for name, image, boxes, provenance in prepared:
        image_path = out/'images/train'/f'{name}.jpg'
        if not cv2.imwrite(str(image_path), image):
            raise OSError('Image save failed')
        text = ''.join('0 '+' '.join(f'{v:.9f}' for v in box)+'\n' for box in boxes)
        (out/'labels/train'/f'{name}.txt').write_text(text)
        record = {'image': str(image_path.relative_to(out)), 'labels': f'labels/train/{name}.txt',
                  'image_sha256': hashlib.sha256(image_path.read_bytes()).hexdigest(),
                  'label_sha256': hashlib.sha256(text.encode()).hexdigest(),
                  'size': [image.shape[1], image.shape[0]], 'box_count': len(boxes), **provenance}
        records.append(record)
        annotated = image.copy()
        for cx, cy, w, h in boxes:
            ih, iw = image.shape[:2]
            cv2.rectangle(annotated, (round((cx-w/2)*iw), round((cy-h/2)*ih)),
                          (round((cx+w/2)*iw)-1, round((cy+h/2)*ih)-1), (0, 210, 0), 1)
        cv2.imwrite(str(preview/f'{name}.jpg'), annotated)
        cards.append(f'<figure><img src="{name}.jpg"><figcaption>{name} · 箭头{len(boxes)}</figcaption></figure>')
    yaml_data = {'path': str(out), 'train': 'images/train', 'val': 'images/train', 'names': {0: 'Arrow'}}
    (out/'data.yaml').write_text(yaml.safe_dump(yaml_data, sort_keys=False))
    result = {'schema': 'song_arrow_yolo_local_tile_pilot_v1', 'images': records,
              'training_images': len(records), 'positive_tiles': 5, 'background_tiles': 10,
              'arrow_box_count': 5, 'independent_physical_sites': None,
              'classes': {'0': 'Arrow'}, 'direction_order': manifest['direction_order'],
              'split': 'training only; val aliases train solely for library schema compatibility',
              'validation_enabled': False, 'formal_training_ready': False,
              'source_manifest_sha256': hashlib.sha256((source/'manifest.json').read_bytes()).hexdigest(),
              'source_access': 'Song copies only; no company source files accessed',
              'limitations': ['Five complete annotated arrows are still a tiny pilot, not a complete dataset.',
                              'Only local reviewed tiles exported, unknown full-image regions never labelled background.',
                              'One detection class; direction combinations retained as metadata, not forced to four exclusive classes.',
                              'No independent validation, no validation-selected best checkpoint, no full-image AP claim.']}
    (out/'manifest.json').write_text(json.dumps(result, ensure_ascii=False, indent=2)+'\n')
    (out/'README.md').write_text('''# YOLOv8n 箭头局部检测试验数据

5张完整箭头局部图、10张全像素显式背景图，全部用于训练。只检测Arrow一类，保留原四方向组合属性供后续使用。没有将整幅图中未标箭头区域当作背景。

data.yaml的val字段仅为兼容Ultralytics数据格式指向train；训练器必须关闭验证，禁止把该重合划分产生的指标当验证精度。本试验不产生独立AP或最佳验证权重。只有5个完整箭头，仍不足正式训练与论文精度结论。

所有输入来自Song副本，原公司数据未操作。局部完整性是助手视觉草案，需独立质量复核。预览：outputs/road_training/yolo_arrow_data_review_v1/index.html。
''')
    (preview/'index.html').write_text('''<!doctype html><html lang="zh-CN"><meta charset="utf-8"><title>YOLO箭头数据复核</title>
<style>body{font:18px sans-serif;max-width:1200px;margin:30px auto}img{max-width:100%;max-height:300px}figure{padding:12px;border:1px solid #ddd}</style>
<h1>YOLOv8n箭头检测：完整局部图与明确背景</h1><p>5个完整箭头框、10张明确无箭头背景图，只有Arrow一类。方向组合属性保留在manifest，没有将方向误做互斥分类。未标整图区域不加入训练。</p>
<p>仍为小样本试训，全部参与训练，不报告独立验证精度。框为原有草案导出的标签，不是预测。</p>'''+''.join(cards)+'</html>')
    print(json.dumps({k: result[k] for k in ['training_images', 'positive_tiles', 'background_tiles', 'arrow_box_count']}, indent=2))
    print(preview/'index.html')


if __name__ == '__main__':
    main()
