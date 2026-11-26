#!/usr/bin/env python3
"""Fit arrow presence and direction on RGB crops and explicit background only."""
import argparse
import hashlib
import json
from pathlib import Path

import cv2
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from diagnose_arrow_crops import ArrowCropNet,crop_box,ROOT
import sys
sys.path.insert(0,str(ROOT))
from src.datasets.road_pilot import RoadPilotDataset


def rejection_net():
    model=ArrowCropNet()
    model.head[-1]=nn.Linear(64,5)
    return model


def tensor_crop(image,box):
    x1,y1,x2,y2=box
    crop=image[:,y1:y2,x1:x2]
    return F.interpolate(crop[None],size=(64,64),mode='bilinear',align_corners=False)[0]


def background_boxes(mask):
    """Only rectangles whose EVERY pixel is explicitly negative."""
    result=[]
    for size in (24,12):
        for y in range(0,mask.shape[0]-size+1,size):
            for x in range(0,mask.shape[1]-size+1,size):
                if bool(torch.all(mask[y:y+size,x:x+size]==0)):
                    result.append([x,y,x+size,y+size])
    return result


def varied_positive_boxes(mask):
    """Asymmetric context boxes, all containing the entire labelled instance.

    No flips/rotations: directional labels must retain their original semantics.
    """
    ys,xs=torch.where(mask)
    if not len(xs):raise ValueError('Empty positive mask')
    x1,x2=int(xs.min()),int(xs.max())+1;y1,y2=int(ys.min()),int(ys.max())+1
    w,h=x2-x1,y2-y1
    result=[]
    for left,top,right,bottom in [(0,0,0,0),(.15,.15,.15,.15),(.3,.3,.3,.3),
                                  (.3,.1,.05,.2),(.05,.2,.3,.1),(.1,.3,.2,.05),(.2,.05,.1,.3)]:
        box=[max(0,x1-round(w*left)),max(0,y1-round(h*top)),
             min(mask.shape[1],x2+round(w*right)),min(mask.shape[0],y2+round(h*bottom))]
        if box not in result:result.append(box)
    return result


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--augment-context',action='store_true')
    parser.add_argument('--output',type=Path,default=ROOT/'outputs/road_training/arrow_rejection_v1')
    args=parser.parse_args()
    torch.set_num_threads(2);torch.manual_seed(666)
    root=ROOT/'data/processed/company_lane_pilot_v6';dataset=RoadPilotDataset(root)
    out=args.output.resolve()
    if (ROOT/'outputs').resolve() not in out.parents or out.exists():raise SystemExit('Use new output inside Song/outputs')
    hashes={str(p.relative_to(root)):hashlib.sha256(p.read_bytes()).hexdigest() for p in root.rglob('*') if p.is_file()}
    positives=[];negative=[];directions=[];records=[]
    for i,row in enumerate(dataset.frames):
        sample=dataset[i]
        for mask,target in zip(sample['instance_masks'],sample['directions']):
            boxes=varied_positive_boxes(mask) if args.augment_context else [crop_box(mask)]
            for variant,box in enumerate(boxes):
                positives.append(tensor_crop(sample['image'],box));directions.append(target)
                records.append({'frame':row['folder'],'box':box,'kind':'arrow_positive','directions':target.tolist(),
                                'context_variant':variant,'independent_new_instance':False})
        boxes=background_boxes(sample['arrow'])
        # Deterministic, evenly spaced subset; no random unlabelled hard negatives.
        indices=np.linspace(0,len(boxes)-1,min(12,len(boxes)),dtype=int) if boxes else []
        for index in indices:
            box=boxes[index];negative.append(tensor_crop(sample['image'],box))
            records.append({'frame':row['folder'],'box':box,'kind':'explicit_background_negative'})
    # Border-clamped variants may coincide, so count augmented crops, not new objects.
    assert (7<=len(positives)<=49 if args.augment_context else len(positives)==7) and negative
    pos=torch.stack(positives);neg=torch.stack(negative);target=torch.stack(directions)
    model=rejection_net();optimizer=torch.optim.Adam(model.parameters(),lr=.001)
    out.mkdir(parents=True);history=[]
    for epoch in range(1,201):
        optimizer.zero_grad(set_to_none=True)
        p=model(pos);n=model(neg)
        presence=(F.binary_cross_entropy_with_logits(p[:,0],torch.ones(len(p)))+
                  F.binary_cross_entropy_with_logits(n[:,0],torch.zeros(len(n))))/2
        direction=F.binary_cross_entropy_with_logits(p[:,1:],target)
        loss=presence+direction
        loss.backward();torch.nn.utils.clip_grad_norm_(model.parameters(),5,error_if_nonfinite=True);optimizer.step()
        history.append({'epoch':epoch,'presence_loss':float(presence.detach()),'direction_loss':float(direction.detach())})
        if epoch%50==0:print(f'[rejection-fit] {epoch}/200 presence={presence.item():.5f} direction={direction.item():.5f}',flush=True)
    model.eval()
    with torch.no_grad():p=model(pos).sigmoid();n=model(neg).sigmoid()
    state={'schema':'song_arrow_rejection_crop_v1','state_dict':model.state_dict(),
           'output_order':['arrow_presence','straight','left','right','u_turn'],'epochs':200,
           'input_hashes':hashes,'training_only':True,'threshold_calibrated':False}
    state['context_augmentation']=args.augment_context
    torch.save(state,out/'last.pt')
    reload=rejection_net().eval();reload.load_state_dict(torch.load(out/'last.pt',weights_only=True)['state_dict'])
    with torch.no_grad():assert torch.equal(model(pos),reload(pos))
    # Candidate crops are not assigned ground truth; report gate responses without inventing negatives.
    audit=ROOT/'outputs/road_training/arrow_candidate_audit_v1'
    results=[];cards=[]
    for record in json.loads((audit/'report.json').read_text())['frames']:
        folder=record['frame'];raw=(root/folder/'image.jpg').read_bytes()
        im=cv2.imdecode(np.frombuffer(raw,np.uint8),1)
        rgb=torch.from_numpy(cv2.cvtColor(im,cv2.COLOR_BGR2RGB).transpose(2,0,1).copy()).float()/255
        proposals=json.loads((audit/folder/'report.json').read_text())
        assert hashlib.sha256(raw).hexdigest()==proposals['image_sha256']
        overlay=im.copy();evaluated=[]
        for candidate in proposals['candidates']:
            box=candidate['box_native_half_open']
            with torch.no_grad():scores=model(tensor_crop(rgb,box)[None]).sigmoid()[0].tolist()
            kept=scores[0]>=.5
            evaluated.append({'id':candidate['id'],'box':box,'presence_probability':scores[0],
                              'passed_uncalibrated_gate':kept,'direction_probabilities':scores[1:]})
            x1,y1,x2,y2=box
            cv2.rectangle(overlay,(x1,y1),(x2-1,y2-1),(0,165,255) if kept else (130,130,130),2)
            cv2.putText(overlay,f'C{candidate["id"]} {scores[0]:.2f}',(x1,max(20,y1-4)),0,.5,(0,165,255) if kept else (130,130,130),1)
        assert cv2.imwrite(str(out/f'{folder}.jpg'),overlay)
        results.append({'frame':folder,'candidates':evaluated,'kept':sum(c['passed_uncalibrated_gate'] for c in evaluated),
                        'total':len(evaluated)})
        cards.append(f'<h2>{folder}</h2><img src="{folder}.jpg"><p>候选{len(evaluated)}；通过0.5门限{results[-1]["kept"]}。灰框为拒绝，橙框为保留，均不代表已验证正确。</p>')
    for rel,digest in hashes.items():assert hashlib.sha256((root/rel).read_bytes()).hexdigest()==digest
    report={'schema':'song_arrow_rejection_report_v1','epochs':200,'device':'cpu',
            'training_positive_crops':len(pos),'training_explicit_negative_crops':len(neg),
            'positive_training_crops_passed':int((p[:,0]>=.5).sum()),
            'negative_training_crops_rejected':int((n[:,0]<.5).sum()),
            'positive_training_direction_vectors_matched':int(((p[:,1:]>=.5)==target.bool()).all(1).sum()),
            'candidate_results':results,'training_records':records,
            'physical_sample_increase':False,'base_annotated_instances':7,'context_augmentation':args.augment_context,
            'input_files_unchanged':True,'checkpoint_reload_exact':True,'independent_validation':False,
            'limits':['Explicit negatives only; every negative crop fully lies within label==0.',
                      'Presence and direction scores fitted on a tiny training set, not calibrated probabilities.',
                      'Candidate crops often differ greatly in scale/context from training crops.',
                      'No candidate-level negative ground truth inferred from unknown pixels.',
                      'Filtering cannot recover missed arrow proposals; formal detector remains incomplete.']}
    from check_arrow_candidates import box_iou
    localized=[]
    by_frame={r['frame']:r for r in results}
    for frame in json.loads((audit/'report.json').read_text())['frames']:
        kept_candidates=[c for c in by_frame[frame['frame']]['candidates'] if c['passed_uncalibrated_gate']]
        for known in frame['known_arrows']:
            best=max((box_iou(c['box'],known['label_box']) for c in kept_candidates),default=0.)
            localized.append({'frame':frame['frame'],'instance_id':known['instance_id'],
                              'localized_before_gate':known['localized_at_iou_0_5'],
                              'highest_kept_iou':best,'localized_after_gate':best>=.5})
    report['known_positive_localization_after_rejection']=localized
    report['known_localized_before']=sum(r['localized_before_gate'] for r in localized)
    report['known_localized_after']=sum(r['localized_after_gate'] for r in localized)
    (out/'report.json').write_text(json.dumps(report,ensure_ascii=False,indent=2)+'\n')
    (out/'history.json').write_text(json.dumps(history,indent=2)+'\n')
    total=sum(r['total'] for r in results);kept=sum(r['kept'] for r in results)
    (out/'index.html').write_text('''<!doctype html><html lang="zh-CN"><meta charset="utf-8"><title>箭头拒识诊断</title>
<style>body{max-width:1100px;margin:30px auto;font:18px sans-serif;line-height:1.6}img{max-width:100%}</style>
<h1>箭头存在性与非箭头拒识：训练诊断</h1>'''+f'<p>实际完成200次CPU参数更新。训练使用{len(pos)}个箭头裁剪（来自7个标注实例）和{len(neg)}个全像素明确标为背景的裁剪。没有将未知像素当背景；方向损失仅在正样本计算。上下文增强没有增加独立场景。</p><p>已有自动候选共{total}个，通过未校准0.5门限{kept}个。减少候选不等于提高准确率，可能误拒真箭头；尚无独立验证。</p>'+''.join(cards)+'''
<p>背景训练裁剪较小，整图候选常很大，存在明显分布差异。下一步需要检查已知正箭头是否被门限误拒，并补充真实尺度的已审负样本，不能仅靠保留框数量评价效果。</p><a href="report.json">训练范围、逐候选响应与限制</a></html>''')
    print(json.dumps({k:report[k] for k in ['training_positive_crops','training_explicit_negative_crops','positive_training_crops_passed','negative_training_crops_rejected','positive_training_direction_vectors_matched']},indent=2))
    print(f'[candidates] {kept}/{total} passed gate')
    print(out/'index.html')


if __name__=='__main__':main()
