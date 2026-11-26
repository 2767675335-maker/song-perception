#!/usr/bin/env python3
"""Record visually reviewed upper non-road regions, preserving other tasks."""
import hashlib
import json
import shutil

import cv2
import numpy as np

from diagnose_arrow_crops import ROOT


def main():
    old=ROOT/'data/processed/company_lane_pilot_v6'
    out=ROOT/'data/processed/company_lane_pilot_v7'
    review=ROOT/'outputs/company_lane_test/upper_background_review_v7'
    if out.exists() or review.exists():raise SystemExit('Refusing overwrite')
    manifest=json.loads((old/'manifest.json').read_text());prepared=[]
    for row in manifest['frames']:
        folder=old/row['folder'];im=cv2.imread(str(folder/'image.jpg'))
        mask=cv2.imread(str(folder/'arrow_region.png'),cv2.IMREAD_UNCHANGED)
        ignore=cv2.imread(str(folder/'ignore.png'),cv2.IMREAD_UNCHANGED)
        assert im.shape[:2]==mask.shape==(540,960)
        # Reviewed 960x540 views: upper 240 rows contain sky/buildings/vegetation,
        # elevated structure or signs, no visible road-surface direction arrows.
        chosen=np.zeros_like(mask,dtype=bool);chosen[:240,:]=True
        chosen &= ignore==0
        assert not np.any(mask[chosen]==1), 'Review must not overwrite arrow positive'
        after=mask.copy();after[chosen]=0
        assert np.array_equal(after[~chosen],mask[~chosen])
        assert np.array_equal(after==1,mask==1)
        prepared.append((row,im,mask,after,chosen))
    shutil.copytree(old,out);review.mkdir(parents=True);cards=[];records=[]
    for row,im,before,after,chosen in prepared:
        frame=row['folder'];assert cv2.imwrite(str(out/frame/'arrow_region.png'),after)
        added=int(((before==255)&chosen).sum())
        row['arrow_background_pixels']=int((after==0).sum())
        # Common background count is the intersection, not either task's total.
        lane=cv2.imread(str(out/frame/'lane_geometry.png'),cv2.IMREAD_UNCHANGED)
        row['known_background_pixels']=int(((lane==0)&(after==0)).sum())
        crop=im[:240].copy();assert cv2.imwrite(str(review/f'{frame}.jpg'),crop)
        records.append({'frame':frame,'review_box_half_open':[0,0,960,240],
                        'image_sha256':hashlib.sha256((old/frame/'image.jpg').read_bytes()).hexdigest(),
                        'added_arrow_background_pixels':added,'ignore_overrides_background':True,
                        'scope':'Road-surface arrow task only; sign graphics are not surface arrows.',
                        'annotation_source':'assistant_visual_review_not_independently_verified'})
        cards.append(f'<h2>{frame}</h2><img src="{frame}.jpg">')
    manifest['parent_manifest_sha256']=hashlib.sha256((old/'manifest.json').read_bytes()).hexdigest()
    manifest['additional_background_review']='outputs/company_lane_test/upper_background_review_v7/review.json'
    (out/'manifest.json').write_text(json.dumps(manifest,ensure_ascii=False,indent=2)+'\n')
    (out/'README.md').write_text('''# 道路检查集 v7

仍为15帧、7个箭头实例。在15帧960×540副本上逐图审阅图像上方240行，标记为路面方向箭头背景；包括天空、建筑、植被、标志牌或高架结构，标志牌箭头不属于路面箭头。新增标注仍为助手草案。

仅arrow_region.png改变，车道、原图、实例方向、实例ID和ignore保持不变；ignore优先，旧箭头正样本不覆盖。范围外未标区域仍为255。此范围只用于训练标注，不用于限制推理候选。

training_ready=false；全部画面已用于开发，不能当独立验证。v6和公司源文件未修改，只用Song副本。
''')
    report={'schema':'song_reviewed_arrow_upper_background_v1','records':records,
            'added_arrow_background_pixels':sum(r['added_arrow_background_pixels'] for r in records),
            'lane_masks_unchanged':True,'arrow_positive_masks_unchanged':True,'training_ready':False,
            'inference_roi_restriction':False,'source_access':'Song local copies only'}
    (review/'review.json').write_text(json.dumps(report,ensure_ascii=False,indent=2)+'\n')
    (review/'index.html').write_text('''<!doctype html><html lang="zh-CN"><meta charset="utf-8"><title>上方非路面背景复核</title>
<style>body{font:18px sans-serif;max-width:1100px;margin:30px auto}img{max-width:100%}</style><h1>上方区域：路面箭头任务显式背景</h1>
<p>下列为15张原图副本的上方240行；逐图可见天空、建筑、植被、高架或标志牌，不含可见路面方向箭头。仅箭头任务标负，不改变车道标签。此区域仅用于训练监督，推理不裁掉它；仍保留误报供核查。</p>
<p>助手视觉草案，尚未独立验收；图像与公司原始数据不修改，ignore优先，正箭头标签保留。</p>'''+''.join(cards)+'</html>')
    for p in old.rglob('*'):
        if p.is_file() and p.name not in ('README.md','manifest.json','arrow_region.png'):
            assert p.read_bytes()==(out/p.relative_to(old)).read_bytes()
    print(json.dumps({'frames':15,'added_arrow_background_pixels':report['added_arrow_background_pixels']},indent=2))


if __name__=='__main__':main()
