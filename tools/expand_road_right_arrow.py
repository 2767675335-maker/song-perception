#!/usr/bin/env python3
"""Add a visually traced right arrow from a new clip using Song copies only."""
import hashlib
import json
import shutil
from pathlib import Path

import cv2
import numpy as np

ROOT=Path(__file__).resolve().parents[1]


def main():
    source=ROOT/'outputs/company_lane_test/right_arrow_expansion'
    old=ROOT/'data/processed/company_lane_pilot_v5'
    out=ROOT/'data/processed/company_lane_pilot_v6'
    review=ROOT/'outputs/company_lane_test/right_arrow_review_v6'
    if out.exists() or review.exists():
        raise SystemExit('Refusing overwrite')
    metadata=next(r for r in json.loads((source/'samples.json').read_text()) if r['frame']=='frame_002310.json')
    raw=(source/metadata['image']).read_bytes()
    assert hashlib.sha256(raw).hexdigest()==metadata['source_image_sha256']
    image=cv2.imdecode(np.frombuffer(raw,np.uint8),1)
    assert image.shape[:2]==(1080,1920)
    # Visual tracing in enlarged detail crop x930..1110, y650..800 (4x).
    contour=np.array([(352,368),(476,366),(370,205),(337,182),(535,136),
                      (570,152),(596,148),(626,104),(438,59),(462,84),
                      (418,99),(188,143)],np.float64)/4+[930,650]
    polygon=np.rint(contour/2).astype(np.int32)
    lane_lines=[[[448,375],[453,423]],[[446,343],[447,348]],[[445,320],[445,327]]]
    lane=np.full((540,960),255,np.uint8)
    arrow=lane.copy();instance=np.zeros((540,960),np.uint16);ignore=np.zeros((540,960),np.uint8)
    # This explicitly inspected local ROI contains the one complete right arrow and no divider.
    lane[320:420,480:580]=0;arrow[320:420,480:580]=0
    for x1,y1,x2,y2 in [(20,80,50,110),(700,40,730,70),(420,20,450,50)]:
        lane[y1:y2,x1:x2]=0;arrow[y1:y2,x1:x2]=0
    # Painted lane fragments are hard negatives for arrow segmentation, without labelling all road.
    for x1,y1,x2,y2 in [(440,369,460,430),(440,338,453,354),(439,315,451,332)]:
        arrow[y1:y2,x1:x2]=0
    for points in lane_lines:
        cv2.polylines(lane,[np.array(points,np.int32)],False,1,5,cv2.LINE_8)
    # Uncertain worn arrow boundary is ignored, not forced positive/negative.
    cv2.polylines(arrow,[polygon],True,255,3,cv2.LINE_8)
    cv2.fillPoly(arrow,[polygon],1);cv2.fillPoly(instance,[polygon],1)
    # Arrow is not a lane centerline; this remains a deliberate task-specific negative.
    assert np.all(lane[instance>0]==0)
    folder_name='2026-08-26-16-28-35_frame_002310'
    shutil.copytree(old,out);review.mkdir(parents=True)
    folder=out/folder_name;folder.mkdir()
    resized=cv2.resize(image,(960,540),interpolation=cv2.INTER_AREA)
    for filename,content in [('image.jpg',resized),('lane_geometry.png',lane),('arrow_region.png',arrow),
                             ('arrow_instances.png',instance),('ignore.png',ignore)]:
        assert cv2.imwrite(str(folder/filename),content)
    target={'instance_id':1,'element_id':'manual_right_162835_002310','global_element_id':None,
            'group_id':'2026-08-26-16-28-35:visual_right_at_frame2310',
            'candidate_source_ids':['2790286','3360343'],
            'directions':['right'],'direction_targets':[0,0,1,0],
            'annotation_source':'assistant_visual_draft_not_independently_verified',
            'source_field':'manual_image_visual_review','source_symbol_type':4,
            'visible_export_pixels':int((instance==1).sum())}
    directions={'direction_order':['straight','left','right','u_turn'],'instances':[target]}
    (folder/'arrow_directions.json').write_text(json.dumps(directions,ensure_ascii=False,indent=2)+'\n')
    manifest=json.loads((old/'manifest.json').read_text())
    row={'frame':folder_name,'folder':folder_name,'image_size':[960,540],
         'lane_positive_pixels':int((lane==1).sum()),'arrow_positive_pixels':int((arrow==1).sum()),
         'lane_background_pixels':int((lane==0).sum()),'arrow_background_pixels':int((arrow==0).sum()),
         'known_background_pixels':int(((lane==0)&(arrow==0)).sum()),'explicit_ignore_pixels':0,
         'arrow_instances':1,'source_frame_sha256':metadata['source_frame_sha256'],
         'source_image_sha256':metadata['source_image_sha256'],'clip':metadata['clip'],
         'split_group':metadata['clip'],'split_assignment':'unassigned'}
    manifest['frames'].append(row)
    manifest['parent_manifest_sha256']=hashlib.sha256((old/'manifest.json').read_bytes()).hexdigest()
    manifest['additional_review']='outputs/company_lane_test/right_arrow_review_v6/annotation.json'
    manifest['blockers']=['Visual draft quality not independently reviewed.',
                          'Only seven arrow instances, with repeated physical objects; one u-turn-bearing example.',
                          'Only local regions have reliable background; full scene annotations absent.',
                          'No independent drive/site train-validation split; cross-clip sites not deduplicated.']
    (out/'manifest.json').write_text(json.dumps(manifest,ensure_ascii=False,indent=2)+'\n')
    (out/'README.md').write_text('''# 道路检查集 v6

15帧、7个箭头实例。新增16-28-35片段2310帧：1个纯右转箭头轮廓、3段可见车道几何线，以及箭头周围局部、车道碎片与非路面显式背景。其余未知像素保持255。候选源标签2790286与3360343投影重复，因此仅记1个视觉箭头，未伪造唯一地图ID。

0显式背景、1正标签、255未知。每项任务有各自背景范围，不能通过实例图的0推断背景；箭头磨损边界外侧3像素带保持未知。车道为几何中心线，非白色涂装分割。

标签仍为助手视觉草案，training_ready=false；只允许pilot-fit拟合诊断。片段级分组尚未形成可靠独立划分，不能报告泛化精度。旧v5和公司原文件未修改；导出只读取Song内副本。
''')
    annotation={'schema':'song_right_arrow_review_v1','metadata':metadata,'image_size':[1920,1080],
                'arrow_polygon_native':contour.tolist(),'lane_lines_at_960x540':lane_lines,
                'arrow_review_roi_at_960x540_half_open':[480,320,580,420],
                'instance':target,'training_ready':False,'row_statistics':row,
                'review_status':'assistant_visual_draft_not_independently_verified',
                'notes':['One visible arrow, two duplicate source candidate IDs; count one visual instance.',
                         'Other arrows in image remain unknown; no full-image background assumption.',
                         'New source clip does not prove independent physical location.']}
    (review/'annotation.json').write_text(json.dumps(annotation,ensure_ascii=False,indent=2)+'\n')
    overlay=resized.copy()
    cv2.rectangle(overlay,(480,320),(579,419),(255,200,0),1)
    cv2.polylines(overlay,[polygon],True,(0,255,0),1,cv2.LINE_AA)
    for line in lane_lines:cv2.polylines(overlay,[np.array(line,np.int32)],False,(255,255,0),2)
    assert cv2.imwrite(str(review/'overlay.jpg'),overlay)
    assert cv2.imwrite(str(review/'arrow_detail.jpg'),cv2.resize(overlay[320:380,480:550],(560,480)))
    (review/'index.html').write_text('''<!doctype html><html lang="zh-CN"><meta charset="utf-8"><title>新增纯右转标注</title>
<style>body{max-width:1100px;margin:30px auto;font:18px sans-serif}img{max-width:100%}</style>
<h1>新片段：完整纯右转箭头与车道碎片</h1><p>16-28-35片段2310帧，绿色是助手按图像补画的箭头轮廓，青色为可见车道几何线。蓝框为局部审核范围，框外未知区域保持ignore。这是标注草案，不是模型预测。</p>
<img src="overlay.jpg"><h2>局部轮廓</h2><img src="arrow_detail.jpg">
<p>同一个可见箭头在源标签有两条重复投影候选，只计1个视觉实例。未擅自认定某条地图ID正确。</p><a href="annotation.json">来源、坐标与检查统计</a></html>''')
    for path in old.rglob('*'):
        if path.is_file() and path.name not in ('manifest.json','README.md'):
            assert path.read_bytes()==(out/path.relative_to(old)).read_bytes()
    print(json.dumps(row,ensure_ascii=False,indent=2))


if __name__=='__main__':main()
