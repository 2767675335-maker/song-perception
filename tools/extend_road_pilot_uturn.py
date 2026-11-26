#!/usr/bin/env python3
"""Build a separate 14-frame inspection pilot using Song copies only."""
import hashlib
import json
import shutil
from pathlib import Path

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[1]


def main():
    old = ROOT/'data/processed/company_lane_pilot_v1'
    draft = ROOT/'outputs/company_lane_test/uturn_review_v1'
    out = ROOT/'data/processed/company_lane_pilot_v2'
    if out.exists():
        raise SystemExit('Refusing to overwrite existing pilot')
    raw = (draft/'annotations.json').read_bytes()
    annotation = json.loads(raw)
    assert annotation['direction_order'] == ['straight','left','right','u_turn']
    assert len(annotation['arrows']) == 1
    item = annotation['arrows'][0]
    assert item['direction_vector'] == [1,0,0,1]
    image_bytes = (draft/annotation['image']).read_bytes()
    assert hashlib.sha256(image_bytes).hexdigest() == annotation['source']['source_image_sha256']
    image = cv2.imdecode(np.frombuffer(image_bytes,np.uint8),cv2.IMREAD_COLOR)
    assert list(image.shape[1::-1]) == annotation['image_size']
    manifest = json.loads((old/'manifest.json').read_text())
    assert manifest['training_ready'] is False
    # Existing v1 is preserved, including all masks and images.
    shutil.copytree(old,out)
    name = '2026-08-26-16-44-44_frame_001595'
    folder = out/name
    folder.mkdir()
    width,height = 960,540
    scale = np.array([width/image.shape[1],height/image.shape[0]])
    polygon = np.rint(np.array(item['polygon'])*scale).astype(np.int32)
    lane = np.full((height,width),255,np.uint8)
    arrow = lane.copy()
    instance = np.zeros((height,width),np.uint16)
    cv2.fillPoly(arrow,[polygon],1)
    cv2.fillPoly(instance,[polygon],1)
    for filename,content in [('image.jpg',cv2.resize(image,(width,height),interpolation=cv2.INTER_AREA)),
                             ('lane_geometry.png',lane),('arrow_region.png',arrow),
                             ('arrow_instances.png',instance),('ignore.png',np.zeros_like(lane))]:
        assert cv2.imwrite(str(folder/filename),content)
    pixels = int((instance==1).sum())
    directions = {'direction_order':annotation['direction_order'],'instances':[{
        'instance_id':1,'element_id':item['element_id'],'global_element_id':item['global_element_id'],
        'group_id':item['group_id'],'directions':item['directions'],
        'direction_targets':item['direction_vector'],'source_symbol_type':9,
        'source_field':item['source_field'],'annotation_source':'assistant_visual_draft_not_independently_verified',
        'visible_export_pixels':pixels}]}
    (folder/'arrow_directions.json').write_text(json.dumps(directions,ensure_ascii=False,indent=2)+'\n')
    manifest['frames'].append({'frame':name,'folder':name,'image_size':[width,height],
        'lane_positive_pixels':0,'arrow_positive_pixels':pixels,'explicit_ignore_pixels':0,
        'known_background_pixels':0,'arrow_instances':1,
        'source_frame_sha256':annotation['source']['source_frame_sha256'],
        'source_image_sha256':annotation['source']['source_image_sha256'],
        'group_id':item['group_id'],'clip':annotation['source']['clip']})
    manifest['parent_manifest_sha256'] = hashlib.sha256((old/'manifest.json').read_bytes()).hexdigest()
    manifest['additional_review_sha256'] = hashlib.sha256(raw).hexdigest()
    manifest['blockers'] = [b for b in manifest['blockers'] if b != 'No u-turn samples.']
    manifest['blockers'].append('Only one unverified straight+u-turn draft; pure u-turn not corrected.')
    manifest['source_directory_access'] = 'none; uses Song pilot v1 and local visual draft only'
    (out/'manifest.json').write_text(json.dumps(manifest,ensure_ascii=False,indent=2)+'\n')
    (out/'README.md').write_text('''# 道路元素小样本 v2

14帧检查集，保留v1全部13帧，新增1帧直行＋掉头图像轮廓草案，共6个箭头实例。不同帧可能是同一物体，不能当独立场景计数。纯掉头候选未加入。

新帧只监督箭头区域，车道全部255未知；未标区域不作为背景。方向顺序straight,left,right,u_turn，新增向量[1,0,0,1]。实例图0表示未知，非背景。

没有训练/验证划分，没有可靠背景负样本，新增草案未独立验收。training_ready=false；不应直接用于训练或报告准确率。v1与公司原始目录均未修改。
''')
    # Ensure copying did not alter a single existing pilot artifact.
    checked = 0
    for path in old.rglob('*'):
        if path.is_file() and path.name not in ('manifest.json','README.md'):
            assert path.read_bytes() == (out/path.relative_to(old)).read_bytes()
            checked += 1
    print(f'[PASS] preserved {checked} v1 files; added 1 sparse arrow frame, {pixels} positive pixels')
    print(out)


if __name__ == '__main__':
    main()
