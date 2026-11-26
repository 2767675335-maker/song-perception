#!/usr/bin/env python3
"""Frozen image-only diagnostic on a nontraining clip and reviewed negatives."""
import argparse
import hashlib
import io
import json

import cv2
import numpy as np
import torch
from torch.nn import functional as F

from train_arrow_locator import ROOT,ArrowLocator,decode


def inside(point,rectangle):
    x,y=point;x1,y1,x2,y2=rectangle
    return x1<=x<x2 and y1<=y<y2


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--include-reviewed-road',action='store_true',help='Add visually inspected empty-road rectangles to post-inference audit')
    args=parser.parse_args()
    root=ROOT/'outputs/road_training/untrained_clip_check_v1'
    manifest=json.loads((root/'manifest.json').read_text())
    out=root/('reviewed_road_diagnostic' if args.include_reviewed_road else 'frozen_diagnostic')
    if out.exists():raise SystemExit('Refusing overwrite')
    raw_checkpoint=(root/manifest['checkpoint']).read_bytes()
    if hashlib.sha256(raw_checkpoint).hexdigest()!=manifest['checkpoint_sha256']:
        raise ValueError('Frozen model changed')
    state=torch.load(io.BytesIO(raw_checkpoint),weights_only=True,map_location='cpu')
    # Confirm byte-level absence of these image copies in the training artifacts.
    train_root=ROOT/'data/processed/company_lane_pilot_v7'
    train_manifest=json.loads((train_root/'manifest.json').read_text())
    training_clips={r['clip'] for r in train_manifest['frames']}
    trained_hashes={v for k,v in state['input_hashes'].items() if k.endswith('/image.jpg')}
    trained_source_hashes={r['source_image_sha256'] for r in train_manifest['frames']}
    torch.set_num_threads(2);model=ArrowLocator().eval();model.load_state_dict(state['state_dict'],strict=True)
    out.mkdir(parents=True);records=[];reviews=[];cards=[]
    for row in manifest['frames']:
        if row['clip'] in training_clips:raise ValueError('Clip unexpectedly in training')
        image_path=root/row['view_image'];raw=image_path.read_bytes()
        if hashlib.sha256(raw).hexdigest()!=row['view_image_sha256']:raise ValueError('Local image changed')
        if row['source_image_sha256'] in trained_source_hashes or hashlib.sha256(raw).hexdigest() in trained_hashes:
            raise ValueError('Exact image duplicated in training')
        im=cv2.imdecode(np.frombuffer(raw,np.uint8),1)
        if im.shape[:2]!=(540,960):raise ValueError('Unexpected image dimensions')
        image=torch.from_numpy(cv2.cvtColor(im,cv2.COLOR_BGR2RGB).transpose(2,0,1).copy()).float()[None]/255
        image=F.interpolate(image,size=(180,320),mode='bilinear',align_corners=False)
        with torch.no_grad():output=model(image)[0]
        # No ROI mask, review labels, or box coordinates enter model/decoder.
        candidates=decode(output,320,180)
        # Visually inspected new images: upper200 sky/building/vegetation/truck/sign,
        # lower25 ego hood/windshield. Neither contains road-surface arrow centers.
        rectangles=[[0,0,960,200],[0,515,960,540]]
        road_rectangles={'frame_000400':[[400,350,750,430]],
                         'frame_001400':[[100,340,850,420]],
                         'frame_001900':[[450,350,850,420]]}
        if args.include_reviewed_road:
            rectangles+=road_rectangles.get(row['frame'],[])
        overlay=im.copy();false_centers=0;unknown=0;candidate_records=[]
        for index,candidate in enumerate(candidates,1):
            center=[v*3 for v in candidate['center_xy']]
            certified_negative=any(inside(center,r) for r in rectangles)
            false_centers+=int(certified_negative);unknown+=int(not certified_negative)
            native_box=[v*3 for v in candidate['box']]
            c={**candidate,'id':index,'box_native':native_box,'peak_native':center,
               'review_status':'center_in_reviewed_negative_region' if certified_negative else 'unreviewed_candidate'}
            candidate_records.append(c)
            x1,y1,x2,y2=[round(v) for v in native_box]
            color=(50,50,255) if certified_negative else (0,165,255)
            cv2.rectangle(overlay,(x1,y1),(x2,y2),color,1)
            cv2.circle(overlay,tuple(round(v) for v in center),2,color,-1)
        for x1,y1,x2,y2 in rectangles:cv2.rectangle(overlay,(x1,y1),(x2-1,y2-1),(255,200,0),1)
        filename=row['frame']+'.jpg';assert cv2.imwrite(str(out/filename),overlay)
        reviews.append({'frame':row['frame'],'image_sha256':row['view_image_sha256'],
                        'image_size':[960,540],'negative_center_rectangles_half_open':rectangles,
                        'status':'assistant_visual_draft_not_independently_verified',
                        'scope':'Visible road-surface arrow centers absent in reviewed rectangles; road rectangles, if present, may include lane dividers. Remaining image unknown.'})
        records.append({'frame':row['frame'],'candidates':candidate_records,'candidate_count':len(candidates),
                        'candidate_centers_in_reviewed_negative_regions':false_centers,'unreviewed_candidates':unknown,
                        'no_ground_truth_in_forward':True})
        cards.append(f'<h2>{row["frame"]}</h2><img src="{filename}"><p>候选{len(candidates)}；落入明确无箭头的已审区域的中心{false_centers}；其余{unknown}个待审核。</p>')
    total=sum(r['candidate_count'] for r in records);wrong=sum(r['candidate_centers_in_reviewed_negative_regions'] for r in records)
    report={'schema':'song_frozen_untrained_clip_diagnostic_v1','source_clip':manifest['frames'][0]['clip'],
            'checkpoint_sha256':manifest['checkpoint_sha256'],'frames':records,'frame_count':len(records),
            'inference_code_sha256':hashlib.sha256((ROOT/'tools/train_arrow_locator.py').read_bytes()).hexdigest(),
            'total_candidates':total,'candidate_centers_in_reviewed_negative_regions':wrong,
            'remaining_unreviewed_candidates':total-wrong,
            'source_clip_absent_from_training_manifest':True,'exact_image_hash_duplicates_with_training':0,
            'model_parameters_updated':False,'thresholds_tuned_on_new_frames':False,
            'inference_settings':{'threshold':.5,'nms_iou':.4,'topk':40},
            'geographic_independence_established':False,'AP':None,'precision':None,'recall':None,
            'empty_road_review_included':args.include_reviewed_road,
            'limitations':['These six frames are from a clip absent from training; physical locations may overlap other clips.',
                           'Only specified nonroad negative regions reviewed; road arrows not exhaustively annotated.',
                           'Reviewed negative-center count is a diagnostic, not whole-image detection precision.',
                           'Images are now development diagnostics; future tuning must not call them an untouched final test.']}
    (out/'report.json').write_text(json.dumps(report,ensure_ascii=False,indent=2)+'\n')
    (out/'negative_region_review.json').write_text(json.dumps({'frames':reviews},ensure_ascii=False,indent=2)+'\n')
    (out/'index.html').write_text('''<!doctype html><html lang="zh-CN"><meta charset="utf-8"><title>未训练片段检查</title>
<style>body{max-width:1100px;margin:30px auto;font:18px sans-serif;line-height:1.6}img{max-width:100%}</style>
<h1>冻结模型：未训练片段的六帧检查</h1><p>片段16-13-35未出现在当前15帧训练集；先固定检查点，再取帧400、900、1400、1900、2400、2800，未按预测好坏挑图。原公司文件只读复制、复制前后内容核对通过。</p>
<p>模型仅输入整图，无人工框、无区域裁剪，无更新参数或门限。推理后审阅上方200行及底部25行非路面区域；扩展版另审阅400、1400、1900帧的局部无箭头路面。红框表示候选中心落入已审背景，橙框其余待审；蓝框为审核范围。审核是助手视觉草案，仍需质量复核。</p>'''+f'<p><strong>6帧共{total}个候选，其中{wrong}个中心落入明确无箭头的已审区域，另有{total-wrong}个未审核。</strong>训练7/7定位尚未转化为可靠新画面检测。</p>'+''.join(cards)+'''
<p>地理位置独立性未确认，路面箭头未完整标注，不能计算AP、完整精确率或召回率。审核是助手草案；这些新图现已用于诊断，后续调参不能继续称作未触碰的最终测试集。</p>
<p><a href="report.json">冻结模型、逐候选位置与限制</a> · <a href="negative_region_review.json">背景审核坐标</a> · <a href="../manifest.json">原图副本来源与哈希</a></p>
<p>下一步优先补齐跨路段完整箭头标注和困难背景，并保留独立路段评估。无需仅为压低训练画面候选数继续增加轮次。</p></html>''')
    print(json.dumps({k:report[k] for k in ['frame_count','total_candidates','candidate_centers_in_reviewed_negative_regions','remaining_unreviewed_candidates','model_parameters_updated']},indent=2))
    print(out/'index.html')


if __name__=='__main__':main()
