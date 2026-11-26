#!/usr/bin/env python3
"""Review complete detection regions around known arrows and road markings."""
import hashlib
import json
from pathlib import Path
import shutil

import cv2
import numpy as np
import yaml

from prepare_arrow_detection_review import reviewed_detection_mask, anchor_counts

ROOT = Path(__file__).resolve().parents[1]

# These rectangles protect ambiguous distant or occluded road markings after
# re-reading the source image copies at increased display scale.
UNCERTAIN = {
    '2026-08-26-16-23-35_frame_000110': [[390, 250, 500, 320]],
    '2026-08-26-16-23-35_frame_001300': [[405, 250, 545, 316]],
    '2026-08-26-16-23-35_frame_001450': [[415, 250, 520, 302]],
    '2026-08-26-16-23-35_frame_002900': [[175, 260, 375, 315], [390, 245, 550, 306]],
    '2026-08-26-16-54-44_frame_000640': [[230, 245, 790, 310]],
    '2026-08-26-16-54-44_frame_001520': [[260, 245, 600, 306], [270, 310, 410, 410]],
    '2026-08-26-16-54-44_frame_001680': [[395, 240, 540, 310], [565, 315, 630, 352]],
    '2026-08-26-16-54-44_frame_002640': [[315, 250, 565, 315]],
}
NEW_FRAME = '2026-08-26-16-23-35_frame_001450'
NEW_BOX = [427, 307, 456, 316]


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def complete_detection_regions(uncertain):
    """All targets in reviewed regions are labelled, including arrow interiors."""
    known = np.ones((540, 960), dtype=bool)
    for left, top, right, bottom in uncertain:
        if not (0 <= left < right <= 960 and 0 <= top < bottom <= 540):
            raise ValueError('Invalid visual uncertainty bounds')
        known[top:bottom, left:right] = False
    reduced = known.reshape(180, 3, 320, 3).all(axis=(1, 3))
    encoded = np.full((640, 640), 255, dtype=np.uint8)
    encoded[140:500] = np.where(np.repeat(np.repeat(reduced, 2, axis=0), 2, axis=1), 0, 255)
    return encoded


def main():
    source = ROOT/'data/processed/company_arrow_yolo_surroundings_640_v6'
    output = ROOT/'data/processed/company_arrow_yolo_complete_regions_640_v8'
    review = ROOT/'outputs/road_training/arrow_detection_completeness_review_v1'
    if output.exists() or review.exists():
        raise SystemExit('Use a new dataset and review export')
    annotation_path = ROOT/'outputs/road_training/crossclip_annotation_v1/annotations/annotations.json'
    annotations = json.loads(annotation_path.read_text())
    records = {r['frame']: r for r in annotations['records'] if r['assignment'] == 'train'}
    if set(records) != set(UNCERTAIN):
        raise ValueError('Review differs from fixed training assignment')
    manifest = json.loads((source/'manifest.json').read_text())
    shutil.copytree(source, output, ignore=shutil.ignore_patterns('*.cache'))
    (output/'reviewed_detection').mkdir()
    review.mkdir(parents=True)
    reviewed, cards = [], []
    for row in manifest['images']:
        if row['source_clip'] == manifest['held_out_clip']:
            raise ValueError('Diagnostic clip entered training')
        for key, hash_key in [('image', 'image_sha256'), ('labels', 'label_sha256'),
                              ('known_background_mask', 'known_background_sha256')]:
            if digest(source/row[key]) != row[hash_key]:
                raise ValueError('Source training copy changed')
        labels = [list(map(float, line.split())) for line in (source/row['labels']).read_text().splitlines()]
        background = cv2.imread(str(source/row['known_background_mask']), cv2.IMREAD_UNCHANGED)
        frame = row['source_frame']
        if frame == NEW_FRAME:
            x1, y1, x2, y2 = NEW_BOX
            labels.append([0, (x1+x2)/1920, ((y1+y2)/3+140)/640, (x2-x1)/960, (y2-y1)/960])
            (output/row['labels']).write_text(''.join('0 '+' '.join(f'{v:.9f}' for v in label[1:])+'\n' for label in labels))
            row['box_count'] = len(labels)
            row['label_sha256'] = digest(output/row['labels'])
        if frame in records:
            encoded = complete_detection_regions(UNCERTAIN[frame])
            annotation = records[frame]
            image_path = ROOT/annotation['image']
            if digest(image_path) != annotation['image_sha256']:
                raise ValueError('Reviewed raw image copy changed')
            image = cv2.imread(str(image_path))
            boxes = list(annotation['boxes_xyxy'])
            if frame == NEW_FRAME:
                boxes.append(NEW_BOX)
            known = np.ones((540, 960), dtype=bool)
            for x1, y1, x2, y2 in UNCERTAIN[frame]:
                known[y1:y2, x1:x2] = False
            for x1, y1, x2, y2 in boxes:
                if not known[y1:y2, x1:x2].all():
                    raise ValueError('Labelled arrow overlaps an uncertain review region')
            preview = image.copy()
            preview[known] = (preview[known]*.75 + np.array([190, 215, 255])*.25).astype(np.uint8)
            for x1, y1, x2, y2 in boxes:
                cv2.rectangle(preview, (x1, y1), (x2, y2), (0, 210, 0), 2)
            for x1, y1, x2, y2 in UNCERTAIN[frame]:
                cv2.rectangle(preview, (x1, y1), (x2, y2), (255, 100, 150), 2)
            filename = frame+'.jpg'
            if not cv2.imwrite(str(review/filename), preview):
                raise OSError('Cannot save review preview')
            reviewed.append({'frame': frame, 'image': annotation['image'], 'image_sha256': annotation['image_sha256'],
                             'all_labelled_boxes_in_reviewed_regions': boxes, 'uncertain_regions': UNCERTAIN[frame],
                             'negative_eligible_grid_cells_before': anchor_counts(background),
                             'negative_eligible_grid_cells_after': anchor_counts(encoded),
                             'review_source': 'assistant_visual_draft_on_enlarged_source_copy',
                             'new_known_arrow_box': NEW_BOX if frame == NEW_FRAME else None})
            cards.append(f'<section><h2>{frame}</h2><img src="{filename}"></section>')
        else:
            encoded = reviewed_detection_mask(background, [label[1:] for label in labels], (140, 500))
        path = output/'reviewed_detection'/(Path(row['image']).stem+'.png')
        if not cv2.imwrite(str(path), encoded):
            raise OSError('Cannot save complete detection mask')
        row['classification_review_mask'] = str(path.relative_to(output))
        row['classification_review_sha256'] = digest(path)
    manifest['arrow_box_count'] = sum(r['box_count'] for r in manifest['images'])
    manifest['parent_manifest_sha256'] = digest(source/'manifest.json')
    manifest['classification_review'] = 'visually_reviewed_detection_regions_v2'
    manifest['classification_padding_content_bounds'] = [0, 140, 640, 500]
    manifest['classification_review_record'] = str((review/'report.json').relative_to(ROOT))
    manifest['new_arrow_annotation'] = {'frame': NEW_FRAME, 'box_xyxy': NEW_BOX,
                                        'image_coordinate_visual_draft': True, 'independently_verified': False}
    (output/'manifest.json').write_text(json.dumps(manifest, ensure_ascii=False, indent=2)+'\n')
    (output/'data.yaml').write_text(yaml.safe_dump({'path': str(output), 'train': 'images/train',
                                                 'val': 'images/train', 'names': {0: 'Arrow'}}, sort_keys=False))
    (output/'README.md').write_text('''# 检测完整区域复核

23张原训练图，21个箭头框。新增1450帧远处一个可见箭头框草案。8张已有训练图在放大原图后复核检测完整性，粉色远处/遮挡区域仍未知，其余审核区域的官方正分配保留、未分配网格接受分类负监督。箭头内部与邻近已审区域可共同提供完整网格监督。其余15帧沿用明确背景及紧框内部监督。

检测完整性mask与语义背景mask含义不同，图像和语义背景逐字节保留。人工填充区提供分类负监督。必须使用支持visually_reviewed_detection_regions_v2的SparseArrowV8Loss。全部审核为助手草案，开发6帧只用于检查，地点独立性仍待确认。
''')
    report = {'schema': 'song_arrow_detection_completeness_review_v1', 'records': reviewed,
              'training_frames': 23, 'known_arrow_boxes': manifest['arrow_box_count'],
              'new_arrow_boxes': 1, 'new_independent_scenes': 0,
              'classification_padding_content_bounds': [0, 140, 640, 500],
              'images_semantic_masks_unchanged': True, 'diagnostic_images_used_for_updates': False,
              'annotation_source_sha256': digest(annotation_path), 'company_original_access': 'none; Song copies only'}
    changed = {Path('manifest.json'), Path('data.yaml'), Path('README.md')}
    changed.add(next(Path(r['labels']) for r in manifest['images'] if r['source_frame'] == NEW_FRAME))
    for path in source.rglob('*'):
        relative = path.relative_to(source)
        if path.is_file() and path.suffix != '.cache' and relative not in changed:
            if path.read_bytes() != (output/relative).read_bytes():
                raise ValueError('Unexpected changed training asset')
    (review/'report.json').write_text(json.dumps(report, ensure_ascii=False, indent=2)+'\n')
    (review/'index.html').write_text('''<!doctype html><html lang="zh-CN"><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1"><title>检测完整性复核</title><style>body{font:18px system-ui;line-height:1.7;max-width:1100px;margin:auto;padding:22px}img{width:100%}section{margin:25px 0}h2{font-size:20px}</style><h1>箭头周边的检测完整性复核</h1><p>绿色为箭头框草案，新增1450帧远处一个可见箭头。粉色区域保留未知。浅色区域已核对可见目标覆盖，采用检测分类监督，箭头内官方分配为正，其余网格为负。审核为助手草案。</p>'''+''.join(cards)+'<a href="report.json">逐图记录</a></html>')
    print(json.dumps({k: v for k, v in report.items() if k != 'records'}, ensure_ascii=False, indent=2))


if __name__ == '__main__':
    main()
