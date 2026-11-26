#!/usr/bin/env python3
"""Add three visually inspected asphalt patches to a separate inspection pilot."""
import hashlib
import json
import shutil
from pathlib import Path

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[1]


def main():
    old = ROOT/'data/processed/company_lane_pilot_v2'
    out = ROOT/'data/processed/company_lane_pilot_v3'
    review = ROOT/'outputs/company_lane_test/background_review_v1'
    if out.exists() or review.exists():
        raise SystemExit('Use new output directories; refusing overwrite')
    draft = ROOT/'outputs/company_lane_test/uturn_review_v1'
    annotation = json.loads((draft/'annotations.json').read_text())
    raw = (draft/annotation['image']).read_bytes()
    assert hashlib.sha256(raw).hexdigest() == annotation['source']['source_image_sha256']
    image = cv2.imdecode(np.frombuffer(raw,np.uint8),cv2.IMREAD_COLOR)
    assert image.shape[:2] == (1080,1920)
    # Half-open native-image rectangles. Inspected individually at 5x enlargement.
    rectangles = [(850,650,925,690),(1100,750,1190,800),(1170,790,1260,820)]
    folder_name = '2026-08-26-16-44-44_frame_001595'
    shutil.copytree(old,out)
    review.mkdir(parents=True)
    row_folder = out/folder_name
    native_background = np.zeros(image.shape[:2],np.uint8)
    overlay = image.copy()
    records = []
    for i,(x1,y1,x2,y2) in enumerate(rectangles,1):
        native_background[y1:y2,x1:x2] = 1
        cv2.rectangle(overlay,(x1,y1),(x2-1,y2-1),(255,200,0),2)
        cv2.putText(overlay,f'BG{i}',(x1,y1-8),cv2.FONT_HERSHEY_SIMPLEX,.55,(255,200,0),2)
        patch = image[y1:y2,x1:x2]
        assert cv2.imwrite(str(review/f'patch_{i}.jpg'),cv2.resize(patch,None,fx=5,fy=5))
        records.append({'rectangle_native_half_open':[x1,y1,x2,y2],
                        'targets':['lane_geometry','arrow_region'],
                        'review_status':'assistant_visual_review_not_independently_verified'})
    selected = cv2.resize(native_background,(960,540),interpolation=cv2.INTER_NEAREST)>0
    ignore = cv2.imread(str(row_folder/'ignore.png'),cv2.IMREAD_UNCHANGED)
    instance = cv2.imread(str(row_folder/'arrow_instances.png'),cv2.IMREAD_UNCHANGED)
    assert not np.any(ignore[selected]) and not np.any(instance[selected])
    for name in ['lane_geometry.png','arrow_region.png']:
        mask = cv2.imread(str(row_folder/name),cv2.IMREAD_UNCHANGED)
        previous = mask.copy()
        assert np.all(mask[selected]==255), 'Background must not overwrite a positive'
        mask[selected] = 0
        assert np.array_equal(mask[~selected],previous[~selected])
        assert int((mask==1).sum()) == int((previous==1).sum())
        assert cv2.imwrite(str(row_folder/name),mask)
    manifest = json.loads((out/'manifest.json').read_text())
    pixels = int(selected.sum())
    row = next(r for r in manifest['frames'] if r['folder']==folder_name)
    row['known_background_pixels'] = pixels
    row['lane_background_pixels'] = pixels
    row['arrow_background_pixels'] = pixels
    manifest['parent_manifest_sha256'] = hashlib.sha256((old/'manifest.json').read_bytes()).hexdigest()
    manifest['mask_values']['background'] = 0
    manifest['background_review'] = 'outputs/company_lane_test/background_review_v1/review.json'
    manifest['blockers'] = [b for b in manifest['blockers'] if b != 'No verified negative/background supervision.']
    manifest['blockers'].append('Background is limited to three assistant-reviewed patches in one frame; insufficient coverage.')
    manifest['training_ready'] = False
    (out/'manifest.json').write_text(json.dumps(manifest,ensure_ascii=False,indent=2)+'\n')
    (out/'README.md').write_text(f'''# 道路元素检查集 v3

14帧、6个箭头实例，保留v2正样本，只在001595帧增加3块助手视觉核对的无标记路面背景。每项任务新增{pixels}个背景像素。背景局限于同一帧，尚未独立复核，不能因此认定可正式训练。

lane_geometry.png与arrow_region.png：1正样本，0为这3块显式背景，255未知或忽略。arrow_instances.png的0仍是“无实例ID”，不能用来推导背景；请读取arrow_region.png区分背景与未知。

车道监督为几何中心线，非涂装分割。车道和箭头轮廓草案需要质量复核；缺少独立训练/验证行程和足够纯掉头场景。training_ready=false。v1/v2与公司原始目录均未修改；未启动训练、未生成模型权重。
''')
    report = {'schema':'song_sparse_background_review_v1','image':annotation['image'],
              'source_image_sha256':hashlib.sha256(raw).hexdigest(),'camera':'CAM_FRONT',
              'frame':folder_name,'native_size':[1920,1080],'export_size':[960,540],
              'patches':records,'background_pixels_per_task':pixels,
              'positive_pixels_unchanged':True,'outside_review_pixels_unchanged':True,
              'independently_verified':False,'training_ready':False,'training_started':False,
              'source_access':'Song local copies only'}
    (review/'review.json').write_text(json.dumps(report,ensure_ascii=False,indent=2)+'\n')
    assert cv2.imwrite(str(review/'overview.jpg'),overlay)
    body=''.join(f'<h2>背景区域{i}</h2><img src="patch_{i}.jpg">' for i in range(1,4))
    (review/'index.html').write_text('''<!doctype html><html lang="zh-CN"><meta charset="utf-8"><title>道路背景补充</title>
<style>body{max-width:1100px;margin:30px auto;font:18px sans-serif}img{max-width:100%}</style>
<h1>三块无标记路面背景</h1><p>蓝色框为助手视觉核对的背景，未覆盖箭头或车道线正标签；其余未知区域仍保持255忽略。仅一张图的局部草案，尚未独立复核。不是模型预测。</p>
<img src="overview.jpg">'''+body+f'''<p>导出960×540后，每项任务新增{pixels}个背景像素。未启动训练，尚无可报告精度。</p>
<a href="review.json">来源与检查记录</a></html>''')
    changed = {Path('manifest.json'),Path('README.md'),Path(folder_name)/'lane_geometry.png',Path(folder_name)/'arrow_region.png'}
    for path in old.rglob('*'):
        if path.is_file() and path.relative_to(old) not in changed:
            assert path.read_bytes() == (out/path.relative_to(old)).read_bytes()
    print(f'[PASS] Added {pixels} background pixels per task; all positives and other frames preserved')
    print(review/'index.html')


if __name__ == '__main__':
    main()
