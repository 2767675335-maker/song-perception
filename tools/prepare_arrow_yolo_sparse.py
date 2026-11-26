#!/usr/bin/env python3
"""Keep real full scenes, known backgrounds and unknowns for YOLO fine tuning."""
import hashlib
import json
from pathlib import Path

import cv2
import numpy as np
import yaml

ROOT = Path(__file__).resolve().parents[1]


def main():
    source = ROOT/'data/processed/company_lane_pilot_v7'
    out = ROOT/'data/processed/company_arrow_yolo_sparse_v1'
    if out.exists():
        raise SystemExit('Refusing overwrite')
    manifest = json.loads((source/'manifest.json').read_text())
    review_path = ROOT/'outputs/company_lane_test/hood_center_review_v1/review.json'
    reviews = {r['frame']: r for r in json.loads(review_path.read_text())['records']}
    for directory in ['images/train', 'labels/train', 'known_background']:
        (out/directory).mkdir(parents=True)
    rows = []
    for row in manifest['frames']:
        folder = source/row['folder']
        image_raw = (folder/'image.jpg').read_bytes()
        image = cv2.imdecode(np.frombuffer(image_raw, np.uint8), 1)
        if image.shape[:2] != (540, 960):
            raise ValueError('Expected 960x540 pilot source')
        arrow = cv2.imread(str(folder/'arrow_region.png'), cv2.IMREAD_UNCHANGED)
        instances = cv2.imread(str(folder/'arrow_instances.png'), cv2.IMREAD_UNCHANGED)
        background = arrow == 0
        review = reviews[row['folder']]
        if hashlib.sha256(image_raw).hexdigest() != review['image_sha256']:
            raise ValueError('Reviewed image differs')
        for x1, y1, x2, y2 in review['rectangles_half_open']:
            if np.any(instances[y1:y2, x1:x2]):
                raise ValueError('Hood review overlaps known arrow')
            background[y1:y2, x1:x2] = True
        # Fixed known-background transformation; all 3x3 source pixels must be
        # explicit background for one downsampled pixel to be negative.
        reduced_bg = background.reshape(180, 3, 320, 3).all(axis=(1, 3))
        encoded = np.full((320, 320), 255, np.uint8)
        encoded[70:250] = np.where(reduced_bg, 0, 255).astype(np.uint8)
        canvas = np.full((320, 320, 3), 114, np.uint8)
        canvas[70:250] = cv2.resize(image, (320, 180), interpolation=cv2.INTER_AREA)
        labels, direction_records = [], []
        for item in json.loads((folder/'arrow_directions.json').read_text())['instances']:
            ys, xs = np.where(instances == item['instance_id'])
            a, b, c, d = xs.min()/3, ys.min()/3+70, (xs.max()+1)/3, (ys.max()+1)/3+70
            labels.append([0, (a+c)/640, (b+d)/640, (c-a)/320, (d-b)/320])
            direction_records.append({'instance_id': item['instance_id'], 'directions': item['directions']})
        name = row['folder']
        image_path, label_path, mask_path = out/'images/train'/f'{name}.jpg', out/'labels/train'/f'{name}.txt', out/'known_background'/f'{name}.png'
        assert cv2.imwrite(str(image_path), canvas)
        assert cv2.imwrite(str(mask_path), encoded)
        label_path.write_text(''.join('0 '+' '.join(f'{v:.9f}' for v in line[1:])+'\n' for line in labels))
        rows.append({'image': str(image_path.relative_to(out)), 'labels': str(label_path.relative_to(out)),
                     'known_background_mask': str(mask_path.relative_to(out)),
                     'image_sha256': hashlib.sha256(image_path.read_bytes()).hexdigest(),
                     'label_sha256': hashlib.sha256(label_path.read_bytes()).hexdigest(),
                     'known_background_sha256': hashlib.sha256(mask_path.read_bytes()).hexdigest(),
                     'source_frame': name, 'source_clip': row['clip'],
                     'source_image_sha256': hashlib.sha256(image_raw).hexdigest(),
                     'box_count': len(labels), 'directions': direction_records,
                     'known_background_pixels': int((encoded == 0).sum()),
                     'unknown_pixels': int((encoded == 255).sum())})
    result = {'schema': 'song_arrow_yolo_sparse_full_scene_v1', 'images': rows, 'imgsz': 320,
              'training_images': len(rows), 'arrow_box_count': sum(r['box_count'] for r in rows),
              'classes': {'0': 'Arrow'}, 'validation_enabled': False, 'formal_training_ready': False,
              'preprocessing': '960x540 real scene -> 320x180; centered in 320x320 with top/bottom70 padding',
              'mask_values': {'0': 'known arrow-background', '255': 'unknown, including padding'},
              'loss_requirement': 'SparseArrowV8Loss only; stock unmasked loss would incorrectly treat unknown regions as background.',
              'geometry_augmentation_allowed': False, 'source_access': 'Song copies only',
              'hood_review_sha256': hashlib.sha256(review_path.read_bytes()).hexdigest(),
              'source_manifest_sha256': hashlib.sha256((source/'manifest.json').read_bytes()).hexdigest(),
              'limitations': ['Fifteen development frames, seven annotated arrows, repeated physical objects.',
                              'No independent validation, complete ground truth, or final accuracy.',
                              'Classification background gradients restricted to fully reviewed grid footprints.',
                              'Official positive assignments, box regression and DFL losses retained.']}
    (out/'manifest.json').write_text(json.dumps(result, ensure_ascii=False, indent=2)+'\n')
    (out/'data.yaml').write_text(yaml.safe_dump({'path': str(out), 'train': 'images/train', 'val': 'images/train', 'names': {0: 'Arrow'}}, sort_keys=False))
    (out/'README.md').write_text('''# YOLO整图稀疏监督试验

15张真实场景图、7个已有箭头框。图像固定预处理为320×320，未知区域和填充区不监督背景。已审核背景及独立车头中心审核仅用于已知背景监督，不改原数据集。

必须使用src/models/sparse_arrow_yolo.py的SparseArrowV8Loss，禁止用标准无mask训练器把未知区域当负样本。所有几何增强关闭，运行时核对batch中真实框与标签文件一致，防止mask错位。官方目标分配、框回归和DFL损失不变。

全部用于试训；val字段为框架格式兼容指向train，验证禁用。无独立AP，未证明可用整图检测。公司源目录未操作。
''')
    print(json.dumps({'training_images': result['training_images'], 'known_arrows': result['arrow_box_count'],
                      'known_background_pixels': sum(r['known_background_pixels'] for r in rows)}, indent=2))


if __name__ == '__main__':
    main()
