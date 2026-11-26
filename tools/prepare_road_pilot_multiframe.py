#!/usr/bin/env python3
"""Extend inspected background coverage and audit clip-level split feasibility."""
import hashlib
import html
import json
import shutil
from pathlib import Path

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
PATCHES = {
    'frame_000000': [(440,350,510,390),(540,390,630,425)],
    'frame_000856': [(385,375,435,405),(535,390,580,415)],
    'frame_002141': [(440,340,500,380),(300,370,360,400)],
    'frame_002998': [(530,350,570,385),(350,400,410,425)],
}


def main():
    old = ROOT/'data/processed/company_lane_pilot_v3'
    out = ROOT/'data/processed/company_lane_pilot_v4'
    review = ROOT/'outputs/company_lane_test/road_pilot_readiness_v4'
    if out.exists() or review.exists():
        raise SystemExit('Refusing to overwrite existing output')
    manifest = json.loads((old/'manifest.json').read_text())
    # Validate all selected regions before creating output.
    prepared = {}
    for frame,rects in PATCHES.items():
        folder = old/frame
        im = cv2.imread(str(folder/'image.jpg'))
        assert im.shape[:2] == (540,960)
        selected = np.zeros((540,960),np.uint8)
        for x1,y1,x2,y2 in rects:
            selected[y1:y2,x1:x2] = 1
        selected = selected.astype(bool)
        masks = {}
        for filename in ['lane_geometry.png','arrow_region.png']:
            previous = cv2.imread(str(folder/filename),cv2.IMREAD_UNCHANGED)
            assert np.all(previous[selected]==255), f'{frame}: region overlaps existing supervision'
            current = previous.copy()
            current[selected] = 0
            assert np.array_equal(previous[~selected],current[~selected])
            assert np.array_equal(previous==1,current==1)
            masks[filename] = current
        for filename in ['ignore.png','arrow_instances.png']:
            mask = cv2.imread(str(folder/filename),cv2.IMREAD_UNCHANGED)
            assert not np.any(mask[selected]), f'{frame}: region intersects ignore or arrow instance'
        prepared[frame] = (im,selected,masks)
    shutil.copytree(old,out)
    review.mkdir(parents=True)
    cards,patch_records = [],[]
    groups = {}
    direction_order = manifest['direction_order']
    for row in manifest['frames']:
        frame = row['folder']
        clip = '2026-08-26-16-44-44' if frame.startswith('2026-') else '2026-08-26-17-24-44'
        row['clip'] = clip
        row['split_group'] = clip
        row['split_assignment'] = 'unassigned'
        group = groups.setdefault(clip,{'frames':[],'direction_positive_instances':[0,0,0,0],
                                      'arrow_instances':0,'object_ids':[], 'background_frames':[]})
        group['frames'].append(frame)
        if frame in PATCHES:
            im,selected,masks = prepared[frame]
            for filename,mask in masks.items():
                assert cv2.imwrite(str(out/frame/filename),mask)
            pixels = int(selected.sum())
            row.update(known_background_pixels=pixels,lane_background_pixels=pixels,arrow_background_pixels=pixels)
            record = {'frame':frame,'clip':clip,'image_sha256':hashlib.sha256((old/frame/'image.jpg').read_bytes()).hexdigest(),
                      'coordinate_size':[960,540],'rectangles_half_open':PATCHES[frame],
                      'background_pixels_per_task':pixels,'review_status':'assistant_visual_draft',
                      'independently_verified':False}
            patch_records.append(record)
            overlay = im.copy()
            for index,(x1,y1,x2,y2) in enumerate(PATCHES[frame],1):
                cv2.rectangle(overlay,(x1,y1),(x2-1,y2-1),(255,200,0),2)
                crop=im[y1:y2,x1:x2]
                assert cv2.imwrite(str(review/f'{frame}_patch{index}.jpg'),cv2.resize(crop,None,fx=5,fy=5))
            assert cv2.imwrite(str(review/f'{frame}.jpg'),overlay)
            cards.append(f'<h3>{html.escape(frame)}</h3><img src="{frame}.jpg">'+''.join(
                f'<a href="{frame}_patch{i}.jpg">背景局部{i}</a> ' for i in (1,2)))
        if row.get('known_background_pixels',0):
            group['background_frames'].append(frame)
        meta=json.loads((out/frame/'arrow_directions.json').read_text())
        for obj in meta['instances']:
            group['arrow_instances'] += 1
            # IDs are source records or local draft IDs, not deduplicated physical sites.
            group['object_ids'].append(str(obj.get('global_element_id',obj['element_id'])))
            group['direction_positive_instances'] = [a+b for a,b in zip(group['direction_positive_instances'],obj['direction_targets'])]
    matrix = []
    for clip,group in groups.items():
        group['object_ids'] = sorted(set(group['object_ids']))
        group['missing_directions'] = [d for d,n in zip(direction_order,group['direction_positive_instances']) if n==0]
        matrix.append('<tr><td>'+html.escape(clip)+'</td><td>'+str(len(group['frames']))+'</td><td>'+str(group['arrow_instances'])+
                      '</td><td>'+str(group['direction_positive_instances'])+'</td><td>'+', '.join(group['missing_directions'])+'</td></tr>')
    split_audit = {'schema':'song_clip_split_audit_v1','direction_order':direction_order,'groups':groups,
        'assignment':'unassigned','training_ready':False,
        'reason':'Neither clip has all four direction attributes. No two-sided full-coverage split is possible with current corrected labels.',
        'cross_clip_physical_site_deduplication':'not_completed; clip separation alone does not prove geographic independence',
        'nearby_frames_policy':'Keep entire clip together; never randomly split adjacent frames.',
        'object_id_note':'Source/local IDs are recorded for traceability, not a count of distinct physical arrows.'}
    (review/'split_audit.json').write_text(json.dumps(split_audit,ensure_ascii=False,indent=2)+'\n')
    totals = {'frames_added':0,'background_frames_added':len(PATCHES),'background_patches_added':sum(map(len,PATCHES.values())),
              'background_pixels_added_per_task':sum(int(v[1].sum()) for v in prepared.values()),
              'background_pixels_total_per_task':sum(r.get('known_background_pixels',0) for r in manifest['frames']),
              'background_frames_total':sum(bool(r.get('known_background_pixels',0)) for r in manifest['frames']),
              'positive_masks_unchanged':True,'other_pixels_unchanged':True,'training_started':False}
    (review/'background_review.json').write_text(json.dumps({'patches':patch_records,'summary':totals},ensure_ascii=False,indent=2)+'\n')
    manifest['parent_manifest_sha256'] = hashlib.sha256((old/'manifest.json').read_bytes()).hexdigest()
    manifest['background_review'] = 'outputs/company_lane_test/road_pilot_readiness_v4/background_review.json'
    manifest['split'] = 'unassigned; clip grouping audited, insufficient corrected direction coverage for independent validation'
    manifest['blockers'] = ['Visual labels/background need independent quality review.',
                            'Only five frames have limited plain-asphalt background; diverse hard negatives missing.',
                            'No corrected pure u-turn instance; straight+u-turn has only one draft.',
                            'Neither clip has all four directions; no usable independent full-coverage split.',
                            'Cross-clip physical-site overlap has not been ruled out.']
    (out/'manifest.json').write_text(json.dumps(manifest,ensure_ascii=False,indent=2)+'\n')
    (out/'README.md').write_text(f'''# 道路元素检查集 v4

14帧、6个箭头实例，保持v3所有正样本不变。在4帧不同路段画面增加8块助手视觉复核的纯路面背景，共新增{totals['background_pixels_added_per_task']}像素/任务。当前5帧含显式背景，共{totals['background_pixels_total_per_task']}像素/任务。仍是局部草案，尚未独立验收。

0为显式背景、1正样本、255未知/忽略；实例图的0不能推导语义背景。原v3与公司源文件未修改，只使用Song本地副本。

已按源片段记录split_group，划分仍为unassigned。两个片段均缺少部分方向标签；当前不能构成训练与验证两侧覆盖四方向的可靠划分，跨片段地点去重也未完成。不要随机按帧拆分，更不要报告独立检测准确率。training_ready=false，未训练或生成权重。

可视化与分组审计：outputs/company_lane_test/road_pilot_readiness_v4/index.html。
''')
    (review/'index.html').write_text('''<!doctype html><html lang="zh-CN"><meta charset="utf-8"><title>道路数据准备检查</title>
<style>body{max-width:1100px;margin:30px auto;font:18px sans-serif}img{max-width:100%}td,th{border:1px solid #aaa;padding:8px}table{border-collapse:collapse}</style>
<h1>道路背景扩充与划分检查</h1><p>保持14帧、6个箭头实例。新增4帧的8块路面背景，以下蓝框是助手视觉复核草案，不是预测；尚未独立验收。</p>
<h2>按片段检查方向覆盖</h2><p>方向顺序：直行、左转、右转、掉头；组合箭头计入多个属性。实例含跨帧重复，不能当成独立物体数。</p>
<table><tr><th>片段</th><th>帧</th><th>箭头实例</th><th>方向正属性数</th><th>缺少方向</th></tr>'''+''.join(matrix)+'''</table>
<p>两个片段均缺少部分方向标签，当前不强行建立训练/验证划分。跨片段地点去重未完成；同一片段整组保留，不能随机拆相邻帧。</p>
<p><a href="split_audit.json">分组审计</a> · <a href="background_review.json">背景与来源</a> · <a href="../pilot_v4_cpu_check/report.json">CPU数据检查</a></p>
<h2>新增背景范围</h2>'''+''.join(cards)+'''<p>下一步补齐独立路段的右转和掉头正样本，补车道线/箭头附近的困难背景并复核，再落实训练与验证划分。未启动训练。</p></html>''')
    # Compare every unchanged artifact and every positive mask to the prior pilot.
    changed = {Path('README.md'),Path('manifest.json')} | {Path(f)/n for f in PATCHES for n in ('lane_geometry.png','arrow_region.png')}
    for p in old.rglob('*'):
        if p.is_file() and p.relative_to(old) not in changed:
            assert p.read_bytes() == (out/p.relative_to(old)).read_bytes()
    print(json.dumps(totals,ensure_ascii=False,indent=2))
    print(review/'index.html')


if __name__ == '__main__':
    main()
