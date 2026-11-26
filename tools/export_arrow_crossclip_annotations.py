#!/usr/bin/env python3
"""Export image-reviewed boxes with clip assignment, without source projection labels."""
import hashlib
import json
import shutil
from pathlib import Path

import cv2
import numpy as np
import yaml
from PIL import Image, ImageDraw, ImageFont

ROOT = Path(__file__).resolve().parents[1]
BUNDLE = ROOT/'outputs/road_training/crossclip_annotation_v1'
# Tight image-coordinate boxes on 960x540 copies, drawn before any new-clip
# model predictions. Type labels deliberately omitted: this detector is Arrow.
TRAIN_BOXES = {
    '2026-08-26-16-23-35_frame_000110': [[483, 358, 553, 400]],
    '2026-08-26-16-23-35_frame_001300': [[602, 362, 706, 407]],
    '2026-08-26-16-23-35_frame_001450': [[381, 362, 462, 405]],
    '2026-08-26-16-23-35_frame_002900': [[436, 307, 495, 340]],
    '2026-08-26-16-54-44_frame_000640': [[239, 350, 339, 423], [436, 348, 483, 429], [589, 343, 717, 411]],
    '2026-08-26-16-54-44_frame_001520': [[465, 331, 506, 379], [605, 327, 734, 376]],
    '2026-08-26-16-54-44_frame_001680': [[238, 335, 334, 374], [439, 335, 473, 379]],
    '2026-08-26-16-54-44_frame_002640': [[307, 326, 367, 355], [460, 325, 490, 378]],
}
CHECK_BOXES = {
    '2026-08-26-16-33-35_frame_000100': [[462, 326, 498, 341], [461, 313, 496, 324]],
    '2026-08-26-16-33-35_frame_000300': [],
    '2026-08-26-16-33-35_frame_000500': [[456, 310, 505, 323]],
    '2026-08-26-16-33-35_frame_000700': [[370, 318, 411, 331]],
    '2026-08-26-16-33-35_frame_000900': [[218, 317, 240, 330]],
    '2026-08-26-16-33-35_frame_001100': [[552, 411, 585, 443]],
}


def known_background(boxes):
    mask = np.full((540, 960), 255, np.uint8)
    mask[:220] = 0
    mask[515:] = 0
    # Local areas around each arrow were inspected for other complete arrows.
    for x1, y1, x2, y2 in boxes:
        mask[max(0, y1-12):min(540, y2+12), max(0, x1-12):min(960, x2+12)] = 0
    for x1, y1, x2, y2 in boxes:
        # Boxes do not imply dense painted-pixel segmentation. Leave the whole
        # box and a small uncertainty margin unknown for background loss.
        mask[max(0, y1-3):min(540, y2+3), max(0, x1-3):min(960, x2+3)] = 255
    return mask


def main():
    out = ROOT/'data/processed/company_arrow_yolo_sparse_crossclip_v2'
    review = BUNDLE/'annotations'
    if out.exists() or review.exists():
        raise SystemExit('Refusing overwrite')
    selection = json.loads((BUNDLE/'selection.json').read_text())
    fixed = json.loads((BUNDLE/'images.json').read_text())['frames']
    extras = json.loads((BUNDLE/'additional_train_candidates/images.json').read_text())['frames']
    sources = {r['frame']: (BUNDLE/r['image'], r) for r in fixed}
    sources.update({r['frame']: (BUNDLE/'additional_train_candidates'/r['image'], r) for r in extras})
    old = ROOT/'data/processed/company_arrow_yolo_sparse_v1'
    old_manifest = json.loads((old/'manifest.json').read_text())
    if any(sources[f][1]['clip'] == selection['held_out_clip'] for f in TRAIN_BOXES):
        raise ValueError('Held-out clip entered training selection')
    shutil.copytree(old, out, ignore=shutil.ignore_patterns('*.cache'))
    review.mkdir(parents=True)
    records, cards, heldout = [], [], []
    font = ImageFont.truetype('/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc', 18)
    for assignment, mapping in [('train', TRAIN_BOXES), ('held_out_diagnostic', CHECK_BOXES)]:
        for frame, boxes in mapping.items():
            path, source = sources[frame]
            raw = path.read_bytes()
            if hashlib.sha256(raw).hexdigest() != source['image_sha256']:
                raise ValueError('Image copy changed')
            image = cv2.imdecode(np.frombuffer(raw, np.uint8), 1)
            if image.shape[:2] != (540, 960):
                raise ValueError('Unexpected image size')
            for x1, y1, x2, y2 in boxes:
                if not 0 <= x1 < x2 <= 960 or not 0 <= y1 < y2 <= 540:
                    raise ValueError('Invalid image-coordinate annotation')
            bg = known_background(boxes)
            view = Image.fromarray(cv2.cvtColor(image, cv2.COLOR_BGR2RGB))
            draw = ImageDraw.Draw(view)
            for i, box in enumerate(boxes, 1):
                draw.rectangle(box, outline='#08d676', width=2)
                draw.text((box[0], max(0, box[1]-25)), f'标签{i}', font=font, fill='#08b465')
            name = frame+'.jpg'; view.save(review/name, quality=94)
            record = {'frame': frame, 'clip': source['clip'], 'assignment': assignment,
                      'image': str(path.relative_to(ROOT)), 'image_sha256': source['image_sha256'],
                      'source_image_sha256': source['source_image_sha256'], 'image_size': [960, 540],
                      'boxes_xyxy': boxes, 'annotation_source': 'assistant_image_coordinate_draft',
                      'independently_verified': False, 'source_projection_used_as_target': False,
                      'complete_full_image_ground_truth': False,
                      'reviewed_background_scope': 'top220, bottom25, locally reviewed rings around known boxes'}
            records.append(record)
            cards.append(f'<figure><h3>{assignment} · {frame}</h3><img src="{name}"><figcaption>绿色是本次图像标注，不是模型预测；框数{len(boxes)}。</figcaption></figure>')
            if assignment != 'train':
                heldout.append(record)
                continue
            canvas = np.full((320, 320, 3), 114, np.uint8)
            canvas[70:250] = cv2.resize(image, (320, 180), interpolation=cv2.INTER_AREA)
            encoded = np.full((320, 320), 255, np.uint8)
            reduced = (bg == 0).reshape(180, 3, 320, 3).all(axis=(1, 3))
            encoded[70:250] = np.where(reduced, 0, 255).astype(np.uint8)
            labels = []
            for x1, y1, x2, y2 in boxes:
                labels.append([((x1+x2)/6)/320, (((y1+y2)/6)+70)/320,
                               (x2-x1)/960, (y2-y1)/960])
            ip, lp, mp = out/'images/train'/name, out/'labels/train'/(frame+'.txt'), out/'known_background'/(frame+'.png')
            assert cv2.imwrite(str(ip), canvas)
            assert cv2.imwrite(str(mp), encoded)
            lp.write_text(''.join('0 '+' '.join(f'{v:.9f}' for v in label)+'\n' for label in labels))
            old_manifest['images'].append({
                'image': str(ip.relative_to(out)), 'labels': str(lp.relative_to(out)),
                'known_background_mask': str(mp.relative_to(out)),
                'image_sha256': hashlib.sha256(ip.read_bytes()).hexdigest(),
                'label_sha256': hashlib.sha256(lp.read_bytes()).hexdigest(),
                'known_background_sha256': hashlib.sha256(mp.read_bytes()).hexdigest(),
                'source_frame': frame, 'source_clip': source['clip'], 'box_count': len(boxes),
                'source_image_sha256': source['image_sha256'], 'directions': [],
                'direction_annotation': 'not inferred; detector class Arrow only',
                'known_background_pixels': int((encoded == 0).sum()),
                'unknown_pixels': int((encoded == 255).sum())})
    old_manifest.update(training_images=len(old_manifest['images']),
                        arrow_box_count=sum(r['box_count'] for r in old_manifest['images']),
                        parent_manifest_sha256=hashlib.sha256((old/'manifest.json').read_bytes()).hexdigest(),
                        held_out_clip=selection['held_out_clip'],
                        held_out_images_excluded_from_training=len(heldout),
                        annotation_review='outputs/road_training/crossclip_annotation_v1/annotations/annotations.json',
                        geographic_independence_established=False)
    old_manifest['limitations'] = ['Twenty known arrow instances across 23 training frames; static objects may repeat.',
                                    'Six frame-labelled held-out diagnostic images not used in training; geographic overlap unresolved.',
                                    'Partial image annotations only; no full-scene AP or precision conclusion.',
                                    'All added labels are assistant visual drafts, not independently reviewed.']
    (out/'manifest.json').write_text(json.dumps(old_manifest, ensure_ascii=False, indent=2)+'\n')
    (out/'data.yaml').write_text(yaml.safe_dump({'path': str(out), 'train': 'images/train', 'val': 'images/train', 'names': {0: 'Arrow'}}, sort_keys=False))
    annotations = {'schema': 'song_arrow_crossclip_boxes_v1', 'records': records,
                   'training_boxes_added': sum(len(b) for b in TRAIN_BOXES.values()),
                   'held_out_known_boxes': sum(len(b) for b in CHECK_BOXES.values()),
                   'held_out_clip': selection['held_out_clip'], 'geographic_independence_established': False,
                   'annotation_frozen_before_new_model_predictions': True,
                   'fixed_training_protocol': {'epochs': 80, 'lr': .0003, 'freeze': 10, 'imgsz': 320,
                                               'warmup_epochs': 0, 'score_threshold': .25, 'nms_iou': .7},
                   'source_access': 'Song copies only; no source edits'}
    (review/'annotations.json').write_text(json.dumps(annotations, ensure_ascii=False, indent=2)+'\n')
    (review/'index.html').write_text('''<!doctype html><html lang="zh-CN"><meta charset="utf-8"><meta name="viewport" content="width=device-width, initial-scale=1"><title>跨片段箭头标注复核</title><style>body{font:18px sans-serif;max-width:1100px;padding:20px;margin:auto;line-height:1.6}img{width:100%;height:auto}figure{margin:20px 0}</style><h1>补充跨片段标注，保留训练外检查片段</h1><p>训练新增2个片段8帧13个箭头框；原15帧7个框保留。第三片段16-33-35的6帧、6个已标箭头完全排除训练。方向未擅自推断，仅Arrow一类。</p><p>下列绿色框为助手图像标注草案，并非预测。未知整图区域不当背景，独立地理位置尚未证实，不能当正式测试精度。</p>'''+''.join(cards)+'</html>')
    (out/'README.md').write_text('''# 跨片段箭头稀疏监督数据

23张训练图、20个已标箭头实例。原15帧/7框保留，新增16-23-35和16-54-44两个片段8帧/13框。仅Arrow区域框，方向属性不凭图猜测。

16-33-35的6帧/6个已标框排除训练，用作新片段诊断，片段分配在看预测前固定，地理位置独立性未确认。完整审核标注见outputs/road_training/crossclip_annotation_v1/annotations。

必须使用SparseArrowV8Loss及固定320×320全图预处理；未知区域255不当负样本，只有明确背景0供负监督。验证禁用，不报告完整AP，training_ready=false。企业源目录未修改。
''')
    print(json.dumps({'training_images': old_manifest['training_images'], 'training_known_arrows': old_manifest['arrow_box_count'],
                      'held_out_frames': len(heldout), 'held_out_known_arrows': annotations['held_out_known_boxes']}, indent=2))


if __name__ == '__main__':
    main()
