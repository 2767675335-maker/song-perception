#!/usr/bin/env python3
"""Add inspected sky/building/vegetation background patches using local copies."""
import hashlib
import json
import shutil
from pathlib import Path

import cv2
import numpy as np

ROOT=Path(__file__).resolve().parents[1]
FRAMES=['frame_000000','frame_000856','frame_002141','frame_002998','2026-08-26-16-44-44_frame_001595']
RECTANGLES=[(20,80,50,110),(700,40,730,70),(420,20,450,50)]


def main():
    old=ROOT/'data/processed/company_lane_pilot_v4'
    out=ROOT/'data/processed/company_lane_pilot_v5'
    review=ROOT/'outputs/company_lane_test/offroad_background_review_v5'
    if out.exists() or review.exists():
        raise SystemExit('Refusing overwrite')
    manifest=json.loads((old/'manifest.json').read_text())
    records=[];prepared={}
    for frame in FRAMES:
        im=cv2.imread(str(old/frame/'image.jpg'))
        assert im.shape[:2]==(540,960)
        chosen=np.zeros((540,960),bool)
        for x1,y1,x2,y2 in RECTANGLES:chosen[y1:y2,x1:x2]=True
        for name in ('lane_geometry.png','arrow_region.png'):
            mask=cv2.imread(str(old/frame/name),cv2.IMREAD_UNCHANGED)
            assert np.all(mask[chosen]==255), 'Reviewed patch intersects previous supervision'
        for name in ('ignore.png','arrow_instances.png'):
            mask=cv2.imread(str(old/frame/name),cv2.IMREAD_UNCHANGED)
            assert not np.any(mask[chosen]), 'Reviewed patch intersects ignore/instance'
        prepared[frame]=(im,chosen)
    shutil.copytree(old,out);review.mkdir(parents=True)
    cards=[]
    for frame,(im,chosen) in prepared.items():
        for name in ('lane_geometry.png','arrow_region.png'):
            before=cv2.imread(str(old/frame/name),cv2.IMREAD_UNCHANGED)
            after=before.copy();after[chosen]=0
            assert np.array_equal(before==1,after==1)
            assert np.array_equal(before[~chosen],after[~chosen])
            assert cv2.imwrite(str(out/frame/name),after)
        row=next(r for r in manifest['frames'] if r['folder']==frame)
        row['known_background_pixels']=row.get('known_background_pixels',0)+int(chosen.sum())
        for task in ('lane','arrow'):
            filename='lane_geometry.png' if task=='lane' else 'arrow_region.png'
            saved=cv2.imread(str(out/frame/filename),cv2.IMREAD_UNCHANGED)
            row[task+'_background_pixels']=int((saved==0).sum())
        records.append({'frame':frame,'rectangles_half_open':RECTANGLES,'coordinate_size':[960,540],
                        'added_background_pixels_per_task':int(chosen.sum()),
                        'image_sha256':hashlib.sha256((old/frame/'image.jpg').read_bytes()).hexdigest(),
                        'annotation_source':'assistant_visual_review','independently_verified':False,
                        'scope':'Only these non-road patches are negative; all other unknown pixels remain unknown.'})
        overlay=im.copy()
        links=[]
        for i,(x1,y1,x2,y2) in enumerate(RECTANGLES,1):
            cv2.rectangle(overlay,(x1,y1),(x2-1,y2-1),(255,200,0),2)
            name=f'{frame}_patch{i}.jpg'
            assert cv2.imwrite(str(review/name),cv2.resize(im[y1:y2,x1:x2],(240,240)))
            links.append(f'<a href="{name}">背景局部{i}</a>')
        assert cv2.imwrite(str(review/f'{frame}.jpg'),overlay)
        cards.append(f'<h2>{frame}</h2><img src="{frame}.jpg">'+ ' · '.join(links))
    added=sum(r['added_background_pixels_per_task'] for r in records)
    total=sum(r.get('known_background_pixels',0) for r in manifest['frames'])
    manifest.update(parent_manifest_sha256=hashlib.sha256((old/'manifest.json').read_bytes()).hexdigest(),
                    background_review='outputs/company_lane_test/offroad_background_review_v5/review.json')
    manifest['blockers']=[b for b in manifest['blockers'] if not b.startswith('Only five frames')]
    manifest['blockers'].append('Background limited to reviewed small road/non-road patches; full-scene hard negatives not covered.')
    (out/'manifest.json').write_text(json.dumps(manifest,ensure_ascii=False,indent=2)+'\n')
    (out/'README.md').write_text(f'''# 道路检查集 v5

仍为14帧、6个箭头实例；保持全部正标签及未知区域不变，仅在5帧加入15块天空、建筑或植被等非路面背景，共新增{added}像素/任务，背景总计{total}像素/任务。

已知训练模型在天空/树木误响应，以上区域经图像核对后显式标为0。其余未知区域仍为255，不自动转背景；1为正样本。新增标注为助手视觉草案，未经独立质量验收，training_ready=false。

用来诊断错误的16-18-35片段图像未直接加入训练，但已经用于指导本次背景扩充，不能算作独立测试集。无独立验证精度。v4与公司源文件均未修改，只操作Song副本。
''')
    summary={'schema':'song_offroad_background_v1','records':records,'added_pixels_per_task':added,
             'total_background_pixels_per_task':total,'positive_masks_unchanged':True,
             'other_pixels_unchanged':True,'training_ready':False,'source_access':'Song local copies only',
             'diagnostic_image_used_for_error_driven_data_selection':'16-18-35 frame001914; not an independent test'}
    (review/'review.json').write_text(json.dumps(summary,ensure_ascii=False,indent=2)+'\n')
    (review/'index.html').write_text('''<!doctype html><html lang="zh-CN"><meta charset="utf-8"><title>非路面背景扩充</title>
<style>body{font:18px sans-serif;max-width:1100px;margin:30px auto}img{max-width:100%}</style>
<h1>为天空、建筑、植被补充背景监督</h1><p>下列蓝框局部明确标为非车道线、非路面箭头。没有把整幅未知图像当背景。新增标注仍为助手草案，尚未独立验收。</p>'''+''.join(cards)+'</html>')
    changed={Path('README.md'),Path('manifest.json')}|{Path(f)/n for f in FRAMES for n in ('lane_geometry.png','arrow_region.png')}
    for p in old.rglob('*'):
        if p.is_file() and p.relative_to(old) not in changed:
            assert p.read_bytes()==(out/p.relative_to(old)).read_bytes()
    print(json.dumps({k:summary[k] for k in ['added_pixels_per_task','total_background_pixels_per_task','positive_masks_unchanged']},indent=2))


if __name__=='__main__':
    main()
