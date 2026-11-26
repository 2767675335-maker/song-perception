#!/usr/bin/env python3
"""Oracle-box RGB crop fitting diagnostic; never a full-image detector."""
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

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from src.datasets.road_pilot import RoadPilotDataset


class ArrowCropNet(nn.Module):
    def __init__(self):
        super().__init__()
        self.features=nn.Sequential(nn.Conv2d(3,12,5,padding=2),nn.ReLU(),nn.MaxPool2d(2),
            nn.Conv2d(12,24,3,padding=1),nn.ReLU(),nn.MaxPool2d(2),
            nn.Conv2d(24,32,3,padding=1),nn.ReLU(),nn.AdaptiveAvgPool2d((4,4)))
        self.head=nn.Sequential(nn.Flatten(),nn.Linear(512,64),nn.ReLU(),nn.Linear(64,4))

    def forward(self,x):return self.head(self.features(x))


def crop_box(mask,padding=.15):
    ys,xs=torch.where(mask)
    if not len(xs):raise ValueError('Empty arrow mask')
    x1,x2=int(xs.min()),int(xs.max())+1;y1,y2=int(ys.min()),int(ys.max())+1
    dx,dy=max(3,round((x2-x1)*padding)),max(3,round((y2-y1)*padding))
    return [max(0,x1-dx),max(0,y1-dy),min(mask.shape[1],x2+dx),min(mask.shape[0],y2+dy)]


def main():
    torch.set_num_threads(2);torch.manual_seed(666)
    data_root=ROOT/'data/processed/company_lane_pilot_v6'
    out=ROOT/'outputs/road_training/arrow_crop_diagnosis_v1'
    if out.exists():raise SystemExit('Refusing overwrite')
    before={str(p.relative_to(data_root)):hashlib.sha256(p.read_bytes()).hexdigest() for p in data_root.rglob('*') if p.is_file()}
    dataset=RoadPilotDataset(data_root);inputs=[];targets=[];records=[];crops=[]
    for i,row in enumerate(dataset.frames):
        sample=dataset[i]
        meta=json.loads((data_root/row['folder']/'arrow_directions.json').read_text())['instances']
        for j,(mask,target) in enumerate(zip(sample['instance_masks'],sample['directions'])):
            x1,y1,x2,y2=crop_box(mask)
            crop=sample['image'][:,y1:y2,x1:x2]
            # RGB only; the ground-truth mask is used solely to choose the box.
            inputs.append(F.interpolate(crop[None],size=(64,64),mode='bilinear',align_corners=False)[0])
            targets.append(target)
            crops.append(cv2.cvtColor((crop.permute(1,2,0).numpy()*255).astype(np.uint8),cv2.COLOR_RGB2BGR))
            records.append({'frame':sample['frame'],'instance_id':meta[j]['instance_id'],
                            'element_id':meta[j]['element_id'],'box_at_960x540_half_open':[x1,y1,x2,y2],
                            'target':target.tolist(),'source_image_sha256':row['source_image_sha256']})
    x=torch.stack(inputs);y=torch.stack(targets)
    assert len(x)==7 and x.shape==(7,3,64,64)
    model=ArrowCropNet();optimizer=torch.optim.Adam(model.parameters(),lr=.001)
    out.mkdir(parents=True)
    history=[]
    for epoch in range(1,201):
        model.train();optimizer.zero_grad(set_to_none=True)
        logits=model(x);loss=F.binary_cross_entropy_with_logits(logits,y)
        if not torch.isfinite(loss):raise RuntimeError('Nonfinite crop loss')
        loss.backward();torch.nn.utils.clip_grad_norm_(model.parameters(),5,error_if_nonfinite=True);optimizer.step()
        history.append({'epoch':epoch,'training_loss':float(loss.detach())})
        if epoch%25==0:print(f'[crop-fit] {epoch}/200 loss={loss.item():.6f}',flush=True)
    model.eval()
    with torch.no_grad():
        probability=model(x).sigmoid();prediction=probability>=.5
        # No-crop content controls help reveal whether the classifier depends on pixels.
        constant_response=model(torch.full_like(x,.5)).sigmoid()
    for index,record in enumerate(records):
        record['probabilities']=probability[index].tolist()
        record['predicted_vector']=prediction[index].int().tolist()
        record['training_vector_matched']=bool(torch.equal(prediction[index],y[index].bool()))
        record['constant_gray_control_probabilities']=constant_response[index].tolist()
        assert cv2.imwrite(str(out/f'crop_{index}.jpg'),cv2.resize(crops[index],(256,256)))
    torch.save({'schema':'song_arrow_crop_diagnostic_v1','state_dict':model.state_dict(),
                'direction_order':dataset.manifest['direction_order'],'epochs':200,
                'input_shape':[3,64,64],'requires':'externally supplied arrow crop; no arrow detection',
                'input_hashes':before},out/'last.pt')
    reloaded=ArrowCropNet().eval();reloaded.load_state_dict(torch.load(out/'last.pt',weights_only=True)['state_dict'])
    with torch.no_grad():assert torch.equal(model(x),reloaded(x))
    for rel,digest in before.items():assert hashlib.sha256((data_root/rel).read_bytes()).hexdigest()==digest
    report={'schema':'song_arrow_crop_diagnostic_report_v1','status':'completed','device':'cpu','epochs':200,
            'optimizer_steps':200,'instances':len(x),'training_vectors_matched':sum(r['training_vector_matched'] for r in records),
            'initial_loss':history[0]['training_loss'],'final_loss':history[-1]['training_loss'],
            'direction_order':dataset.manifest['direction_order'],'records':records,
            'checkpoint_reload_exact':True,'inputs_unchanged':True,'validation_instances':0,
            'independent_accuracy':None,'formal_training_ready':False,
            'limits':['All seven annotated instances used for fitting; repeated physical objects present.',
                      'Boxes derived from ground truth, classifier receives only RGB crops.',
                      'Successful fit can reflect memorization/background cues, not learned generalizable shape.',
                      'Does not repair or replace the whole-image segmentation/dense direction branch.',
                      'No image-to-arrow detector or independent crop validation demonstrated.']}
    (out/'report.json').write_text(json.dumps(report,ensure_ascii=False,indent=2)+'\n')
    (out/'history.json').write_text(json.dumps(history,indent=2)+'\n')
    cards=''.join(f'<h2>{html.escape(r["frame"])} / {r["element_id"]}</h2><img src="crop_{i}.jpg"><p>目标{r["target"]}；输出{[round(v,3) for v in r["probabilities"]]}；训练向量匹配：{r["training_vector_matched"]}</p>' for i,r in enumerate(records))
    (out/'index.html').write_text('''<!doctype html><html lang="zh-CN"><meta charset="utf-8"><title>箭头裁剪方向诊断</title>
<style>body{max-width:1100px;margin:30px auto;font:18px sans-serif}img{width:256px}</style>
<h1>箭头裁剪图方向拟合诊断</h1><p>方向顺序：直行、左转、右转、掉头。使用真实标注框取得RGB裁剪图，网络不输入mask。全部7个实例都用于200轮训练，没有独立验证。</p>
<p>此实验检验“保留整体形状的裁剪分类器能否拟合当前标签”，不是整图检测。即使训练向量全部匹配，也可能记住背景，不能认定方向泛化问题已解决。</p>
<a href="report.json">概率、灰图控制、输入哈希检查与限制</a>'''+cards+'</html>')
    print(json.dumps({k:report[k] for k in ['training_vectors_matched','instances','initial_loss','final_loss','checkpoint_reload_exact']},indent=2))
    print(out/'index.html')


if __name__=='__main__':main()
