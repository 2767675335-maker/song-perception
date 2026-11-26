#!/usr/bin/env python3
"""Increase real-image resolution while keeping masks/boxes and clip split aligned."""
import argparse
import hashlib
import json
from pathlib import Path

import cv2
import numpy as np
import yaml

ROOT = Path(__file__).resolve().parents[1]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path, default=ROOT/'data/processed/company_arrow_yolo_sparse_crossclip_640_v3')
    args = parser.parse_args()
    old = ROOT/'data/processed/company_arrow_yolo_sparse_crossclip_v2'
    out = args.output.resolve()
    if (ROOT/'data/processed').resolve() not in out.parents or out.exists():
        parser.error('Use new Song dataset output')
    manifest = json.loads((old/'manifest.json').read_text())
    annotations = json.loads((ROOT/'outputs/road_training/crossclip_annotation_v1/annotations/annotations.json').read_text())
    new_sources = {r['frame']: r for r in annotations['records'] if r['assignment'] == 'train'}
    for folder in ['images/train', 'labels/train', 'known_background']:
        (out/folder).mkdir(parents=True)
    rows = []
    for row in manifest['images']:
        if row['source_frame'] in new_sources:
            source = ROOT/new_sources[row['source_frame']]['image']
        else:
            source = ROOT/'data/processed/company_lane_pilot_v7'/row['source_frame']/'image.jpg'
        raw = source.read_bytes()
        if hashlib.sha256(raw).hexdigest() != row['source_image_sha256']:
            raise ValueError('Original real-image copy changed')
        image = cv2.imdecode(np.frombuffer(raw, np.uint8), 1)
        if image.shape[:2] != (540, 960):
            raise ValueError('Unexpected real-image dimensions')
        canvas = np.full((640, 640, 3), 114, np.uint8)
        canvas[140:500] = cv2.resize(image, (640, 360), interpolation=cv2.INTER_AREA)
        old_mask = cv2.imread(str(old/row['known_background_mask']), cv2.IMREAD_UNCHANGED)
        if old_mask.shape != (320, 320):
            raise ValueError('Invalid previous background mask')
        # Every old pixel was already a conservative full-footprint review.
        # Doubling mask pixels does not create new supervised source regions.
        mask = cv2.resize(old_mask, (640, 640), interpolation=cv2.INTER_NEAREST)
        if not np.all(mask[:140] == 255) or not np.all(mask[500:] == 255):
            raise ValueError('Padding became supervised')
        ip, lp, mp = out/row['image'], out/row['labels'], out/row['known_background_mask']
        assert cv2.imwrite(str(ip), canvas)
        assert cv2.imwrite(str(mp), mask)
        lp.write_bytes((old/row['labels']).read_bytes())
        item = dict(row)
        item.update(image_sha256=hashlib.sha256(ip.read_bytes()).hexdigest(),
                    label_sha256=hashlib.sha256(lp.read_bytes()).hexdigest(),
                    known_background_sha256=hashlib.sha256(mp.read_bytes()).hexdigest(),
                    known_background_pixels=int((mask == 0).sum()), unknown_pixels=int((mask == 255).sum()))
        rows.append(item)
    manifest.update(images=rows, imgsz=640, parent_manifest_sha256=hashlib.sha256((old/'manifest.json').read_bytes()).hexdigest(),
                    preprocessing='960x540 real scene -> 640x360; centered in640x640, top/bottom140 padding',
                    unchanged_normalized_box_coordinates=True, original_independent_scene_count_increased=False,
                    resolution_choice='Development diagnostic at320 missed all six held-out known boxes;640 scale probe matched five. Not an untouched validation choice.')
    (out/'manifest.json').write_text(json.dumps(manifest, ensure_ascii=False, indent=2)+'\n')
    (out/'data.yaml').write_text(yaml.safe_dump({'path': str(out), 'train': 'images/train', 'val': 'images/train', 'names': {0: 'Arrow'}}, sort_keys=False))
    (out/'README.md').write_text('''# 640像素真实整图箭头试验

23帧20个已标箭头保持不变，不增加独立样本。直接从Song内960×540真实图像重新缩放到640×360，居中填充为640×640；没有放大已缩成320的图像。背景mask保守从原审核范围加倍映射；归一化框坐标不变。

训练外16-33-35片段6帧6框仍未参与参数更新，但已用于发现尺度问题和选择640输入，因此属于开发诊断，不能充当独立验证。未知区域保持255，必须用SparseArrowV8Loss；验证禁用，不能报告完整AP。

企业原文件和旧数据不修改。
''')
    print(json.dumps({'training_frames': len(rows), 'training_known_arrows': sum(r['box_count'] for r in rows), 'imgsz': 640}, indent=2))


if __name__ == '__main__':
    main()
