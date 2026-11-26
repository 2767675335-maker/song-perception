#!/usr/bin/env python3
"""Sparse center/box locator fit; unknown cells are not background."""
import argparse
import hashlib
import html
import json
import sys
from pathlib import Path

import cv2
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from diagnose_arrow_crops import ROOT
from check_arrow_candidates import box_iou
sys.path.insert(0,str(ROOT))
from src.datasets.road_pilot import RoadPilotDataset


class ArrowLocator(nn.Module):
    def __init__(self):
        super().__init__()
        self.net=nn.Sequential(nn.Conv2d(3,12,5,stride=2,padding=2),nn.ReLU(),
            nn.Conv2d(12,24,3,stride=2,padding=1),nn.ReLU(),
            nn.Conv2d(24,32,3,padding=1),nn.ReLU(),
            nn.Conv2d(32,32,3,padding=2,dilation=2),nn.ReLU(),
            nn.Conv2d(32,32,3,padding=4,dilation=4),nn.ReLU(),nn.Conv2d(32,9,1))

    def forward(self,image):return self.net(image)


def make_targets(sample,width=320,height=180):
    gh,gw=(height+3)//4,(width+3)//4
    label=torch.full((gh,gw),255,dtype=torch.long)
    # Each grid cell's original footprint must be entirely explicit background.
    original=sample['arrow']
    background=sample.get('reviewed_center_background',torch.zeros_like(original,dtype=torch.bool))
    if background.shape!=original.shape or background.dtype!=torch.bool:
        raise ValueError('Invalid reviewed center background mask')
    if len(sample['instance_masks']) and torch.any(background & sample['instance_masks'].any(0)):
        raise ValueError('Center background intersects known arrow instance')
    for y in range(gh):
        y1=int(y*original.shape[0]/gh);y2=int(np.ceil((y+1)*original.shape[0]/gh))
        for x in range(gw):
            x1=int(x*original.shape[1]/gw);x2=int(np.ceil((x+1)*original.shape[1]/gw))
            if torch.all((original[y1:y2,x1:x2]==0)|background[y1:y2,x1:x2]):label[y,x]=0
    objects=[]
    for mask,direction in zip(sample['instance_masks'],sample['directions']):
        ys,xs=torch.where(mask)
        box=[float(xs.min())/mask.shape[1]*width,float(ys.min())/mask.shape[0]*height,
             float(xs.max()+1)/mask.shape[1]*width,float(ys.max()+1)/mask.shape[0]*height]
        x=min(gw-1,int((box[0]+box[2])/2/width*gw));y=min(gh-1,int((box[1]+box[3])/2/height*gh))
        if any(o['cell']==[x,y] for o in objects):raise ValueError('Two arrows share a center cell')
        # Bounding-box interior is known to contain this instance; make it unknown
        # for center negatives. Only a single center cell is supervised positive.
        a=max(0,int(box[0]/width*gw));b=max(0,int(box[1]/height*gh))
        c=min(gw,int(np.ceil(box[2]/width*gw)));d=min(gh,int(np.ceil(box[3]/height*gh)))
        label[b:d,a:c]=255
        cx=(x+.5)*width/gw;cy=(y+.5)*height/gh
        distances=[(cx-box[0])/width,(cy-box[1])/height,(box[2]-cx)/width,(box[3]-cy)/height]
        if min(distances)<=0:raise ValueError('Center grid cell lies outside box; increase input resolution')
        objects.append({'cell':[x,y],'ltrb':distances,'direction':direction,'box':box})
    for obj in objects:
        x,y=obj['cell'];label[y,x]=1
    return label,objects


def locator_loss(outputs,labels,objects):
    if outputs.shape[0]!=len(objects) or outputs[:,0].shape!=labels.shape:
        raise ValueError('Target/logit shape mismatch')
    obj=outputs[:,0];pieces=[]
    for value in (0,1):
        chosen=labels==value
        if chosen.any():pieces.append(F.binary_cross_entropy_with_logits(obj[chosen],torch.full_like(obj[chosen],float(value))))
    if not pieces:raise ValueError('No observed center supervision')
    presence=torch.stack(pieces).mean();box_losses=[];direction_losses=[]
    for batch,entries in enumerate(objects):
        for entry in entries:
            x,y=entry['cell'];target=outputs.new_tensor(entry['ltrb'])
            # Compare log distances to balance small and large arrow boxes.
            predicted=F.softplus(outputs[batch,1:5,y,x])*.05+1e-5
            box_losses.append(F.smooth_l1_loss(predicted.log(),target.log()))
            direction_losses.append(F.binary_cross_entropy_with_logits(outputs[batch,5:,y,x],entry['direction'].to(outputs.device)))
    zero=outputs.sum()*0
    boxes=torch.stack(box_losses).mean() if box_losses else zero
    directions=torch.stack(direction_losses).mean() if direction_losses else zero
    return presence+boxes+directions,{'center':presence,'box':boxes,'direction':directions}


def decode(outputs,width,height,threshold=.5,topk=40):
    raw=outputs[0]
    p=raw.sigmoid()
    # Rank raw logits: large scores can all round to probability 1 in float32.
    peaks=(raw==F.max_pool2d(raw[None,None],3,1,1)[0,0])&(p>=threshold)
    ys,xs=torch.where(peaks)
    order=torch.argsort(raw[ys,xs],descending=True)[:topk]
    gh,gw=p.shape;result=[]
    for index in order:
        x=int(xs[index]);y=int(ys[index]);cx=(x+.5)/gw*width;cy=(y+.5)/gh*height
        l,t,r,b=(F.softplus(outputs[1:5,y,x])*.05+1e-5).tolist()
        box=[max(0,cx-l*width),max(0,cy-t*height),min(width,cx+r*width),min(height,cy+b*height)]
        if any(box_iou(box,c['box'])>.4 for c in result):continue
        result.append({'box':box,'center_score':float(p[y,x]),
                       'peak_cell':[x,y],'center_xy':[cx,cy],'center_logit':float(raw[y,x]),
                       'direction_probabilities':outputs[5:,y,x].sigmoid().tolist()})
    return result


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--dataset',type=Path,default=ROOT/'data/processed/company_lane_pilot_v6')
    parser.add_argument('--output',type=Path,default=ROOT/'outputs/road_training/arrow_locator_v1')
    parser.add_argument('--initialize-from',type=Path)
    parser.add_argument('--epochs',type=int,default=300)
    parser.add_argument('--lr',type=float,default=.001)
    parser.add_argument('--center-background-review',type=Path,help='Separate task-specific visually reviewed center negatives')
    args=parser.parse_args()
    if args.epochs<1 or args.lr<=0:parser.error('Invalid epochs/lr')
    torch.set_num_threads(2);torch.manual_seed(666)
    root=args.dataset.resolve();out=args.output.resolve()
    if (ROOT/'data/processed').resolve() not in root.parents or (ROOT/'outputs').resolve() not in out.parents or out.exists():
        parser.error('Use local dataset and new output inside Song')
    dataset=RoadPilotDataset(root)
    hashes={str(p.relative_to(root)):hashlib.sha256(p.read_bytes()).hexdigest() for p in root.rglob('*') if p.is_file()}
    samples=[dataset[i] for i in range(len(dataset))]
    review_digest=None
    if args.center_background_review:
        review_path=args.center_background_review.resolve()
        if (ROOT/'outputs').resolve() not in review_path.parents:parser.error('Use a Song review file')
        review_raw=review_path.read_bytes();review_digest=hashlib.sha256(review_raw).hexdigest()
        review=json.loads(review_raw)
        if review.get('schema')!='song_center_background_review_v1':parser.error('Unsupported center review')
        by_frame={r['frame']:r for r in review['records']}
        for sample,row in zip(samples,dataset.frames):
            if row['folder'] not in by_frame:continue
            record=by_frame[row['folder']]
            image_path=root/row['folder']/'image.jpg'
            if hashlib.sha256(image_path.read_bytes()).hexdigest()!=record['image_sha256']:parser.error('Review image hash mismatch')
            h,w=sample['arrow'].shape
            if record['image_size']!=[w,h]:parser.error('Review image dimensions differ')
            mask=torch.zeros((h,w),dtype=torch.bool)
            for x1,y1,x2,y2 in record['rectangles_half_open']:
                if not (0<=x1<x2<=w and 0<=y1<y2<=h):parser.error('Review rectangle outside image')
                mask[y1:y2,x1:x2]=True
            sample['reviewed_center_background']=mask
    prepared=[make_targets(s) for s in samples]
    labels=torch.stack([r[0] for r in prepared]);objects=[r[1] for r in prepared]
    images=torch.stack([F.interpolate(s['image'][None],size=(180,320),mode='bilinear',align_corners=False)[0] for s in samples])
    model=ArrowLocator()
    if args.initialize_from:
        state=torch.load(args.initialize_from,weights_only=True,map_location='cpu')
        if state.get('schema')!='song_sparse_arrow_locator_v1':parser.error('Unsupported checkpoint')
        model.load_state_dict(state['state_dict'],strict=True)
    optimizer=torch.optim.Adam(model.parameters(),lr=args.lr)
    out.mkdir(parents=True);history=[]
    for epoch in range(1,args.epochs+1):
        optimizer.zero_grad(set_to_none=True);loss,terms=locator_loss(model(images),labels,objects)
        if not torch.isfinite(loss):raise RuntimeError('Nonfinite locator loss')
        loss.backward();torch.nn.utils.clip_grad_norm_(model.parameters(),5,error_if_nonfinite=True);optimizer.step()
        history.append({'epoch':epoch,**{k:float(v.detach()) for k,v in terms.items()}})
        if epoch%50==0:print(f'[locator] {epoch}/{args.epochs} '+str(history[-1]),flush=True)
    model.eval()
    with torch.no_grad():outputs=model(images)
    rows=[];cards=[]
    for index,(sample,entries) in enumerate(zip(samples,objects)):
        # Image-only forward above, then label-based diagnostic below.
        candidates=decode(outputs[index],320,180)
        known=[]
        for entry in entries:
            best=max([box_iou(entry['box'],c['box']) for c in candidates],default=0.)
            x,y=entry['cell']
            known.append({'label_box_at_model_resolution':entry['box'],'highest_candidate_iou':best,
                          'localized_at_iou_0_5':best>=.5,'direction_target':entry['direction'].tolist(),
                          'oracle_center_direction_probabilities':outputs[index,5:,y,x].sigmoid().tolist()})
        rows.append({'frame':dataset.frames[index]['folder'],'candidates':candidates,'known_arrows':known})
        if not entries:continue
        im=cv2.imread(str(root/dataset.frames[index]['folder']/'image.jpg'))
        overlay=im.copy()
        for c in candidates:
            a,b,cx,d=[int(v*3) for v in c['box']]
            cv2.rectangle(overlay,(a,b),(cx,d),(0,165,255),1)
        name=f'frame{index}.jpg';assert cv2.imwrite(str(out/name),overlay)
        cards.append(f'<h2>{sample["frame"]}</h2><img src="{name}"><p>候选{len(candidates)}；已标箭头最佳框IoU：'+', '.join(f'{a["highest_candidate_iou"]:.3f}' for a in known)+'</p>')
    state={'schema':'song_sparse_arrow_locator_v1','state_dict':model.state_dict(),'input_size':[320,180],
           'direction_order':dataset.manifest['direction_order'],'input_hashes':hashes,'epochs':args.epochs,'training_only':True,
           'dataset':str(root),'lr':args.lr,'initialize_from':str(args.initialize_from) if args.initialize_from else None,
           'initialization_sha256':hashlib.sha256(args.initialize_from.read_bytes()).hexdigest() if args.initialize_from else None}
    state['center_background_review_sha256']=review_digest
    torch.save(state,out/'last.pt');check=ArrowLocator().eval();check.load_state_dict(torch.load(out/'last.pt',weights_only=True)['state_dict'])
    with torch.no_grad():assert torch.equal(model(images[:1]),check(images[:1]))
    for rel,digest in hashes.items():assert hashlib.sha256((root/rel).read_bytes()).hexdigest()==digest
    matched=sum(a['localized_at_iou_0_5'] for row in rows for a in row['known_arrows'])
    report={'schema':'song_sparse_locator_fit_report_v1','epochs':args.epochs,'optimizer_steps':args.epochs,'device':'cpu',
            'dataset':str(root),'lr':args.lr,'initialization_checkpoint':str(args.initialize_from) if args.initialize_from else None,
            'center_background_review_sha256':review_digest,
            'frames':rows,'known_training_arrow_instances':7,'known_localized_at_box_iou_0_5':matched,
            'explicit_negative_center_cells':int((labels==0).sum()),'positive_center_cells':int((labels==1).sum()),
            'ignored_center_cells':int((labels==255).sum()),'input_files_unchanged':True,'checkpoint_reload_exact':True,
            'independent_validation':False,'threshold_calibrated':False,'settings':{'center_threshold':.5,'nms_iou':.4,'topk':40},
            'limits':['All fifteen frames are training data; no independent detection accuracy.',
                      'Only explicit background footprints supply negative center labels; unknown cells ignored.',
                      'Boxes/directions supervised only at seven known centers; unknown-image false positives not audited.',
                      'Candidate cap and NMS are fixed uncalibrated engineering settings, not validated thresholds.']}
    (out/'report.json').write_text(json.dumps(report,ensure_ascii=False,indent=2)+'\n')
    (out/'history.json').write_text(json.dumps(history,indent=2)+'\n')
    (out/'index.html').write_text('''<!doctype html><html lang="zh-CN"><meta charset="utf-8"><title>箭头中心框定位试训</title>
<style>body{max-width:1100px;margin:30px auto;font:18px sans-serif;line-height:1.6}img{max-width:100%}</style>
<h1>直接学习箭头中心与边界框</h1><p>新增中心分支、边界框距离回归与四方向分支。仅已标中心正样本和全像素明确背景的网格参与存在性监督，未知区域忽略。</p>'''+f'<p>实际{args.epochs}次CPU更新。7个已标训练箭头中，{matched}个自动框达到IoU≥0.5。所有15帧参与训练，不是独立准确率；不能凭训练定位数宣称泛化提升。</p>'+''.join(cards)+'''
<p>橙框为模型候选，无人工框参与推理。全图未知区域仍可能误报，方向与候选阈值尚未经独立验收。固定门限0.5，NMS 0.4，最多40个局部峰候选。</p><a href="report.json">逐实例结果与限制</a></html>''')
    print(json.dumps({'known_localized':matched,'total_known':7,'input_files_unchanged':True},indent=2))
    print(out/'index.html')


if __name__=='__main__':main()
