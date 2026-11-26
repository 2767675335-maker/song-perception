#!/usr/bin/env python3
"""Compare checkpoint responses on observed training pixels, never unknown labels."""
import argparse
import hashlib
import html
import io
import json
import sys
from pathlib import Path

import cv2
import numpy as np
import torch

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from src.datasets.road_pilot import RoadPilotDataset
from src.models.road_pilot_net import RoadPilotNet
from tools.train_road_pilot import resize_sample


def inspect(checkpoint_path,evaluation_dataset=None):
    checkpoint_bytes=checkpoint_path.read_bytes()
    state=torch.load(io.BytesIO(checkpoint_bytes),map_location='cpu',weights_only=True)
    if state.get('schema')!='song_road_pilot_checkpoint_v1':
        raise ValueError('Unsupported checkpoint')
    config=state['config']
    root=Path(config['dataset']).resolve()
    if (ROOT/'data/processed').resolve() not in root.parents:
        raise ValueError('Use Song local dataset')
    for rel,digest in config['input_hashes'].items():
        path=(root/rel).resolve()
        if root not in path.parents or hashlib.sha256(path.read_bytes()).hexdigest()!=digest:
            raise ValueError('Input dataset differs from checkpoint')
    analysis_root=Path(evaluation_dataset).resolve() if evaluation_dataset else root
    if (ROOT/'data/processed').resolve() not in analysis_root.parents:
        raise ValueError('Use a Song local evaluation dataset')
    dataset=RoadPilotDataset(analysis_root)
    model=RoadPilotNet().eval();model.load_state_dict(state['state_dict'],strict=True)
    semantic={name:{'positive':[],'background':[]} for name in ('lane','arrow')}
    direction=[];panels=[];per_frame=[]
    offroad_records={}
    region_path=ROOT/dataset.manifest.get('background_review','missing')
    if ROOT in region_path.resolve().parents and region_path.is_file():
        regions=json.loads(region_path.read_text())
        if regions.get('schema')=='song_offroad_background_v1':
            offroad_records={r['frame']:r for r in regions['records']}
    offroad={name:[] for name in ('lane','arrow')}
    with torch.no_grad():
        for i in range(len(dataset)):
            sample=resize_sample(dataset[i],config['width'])
            logits=model(sample['image'][None])[0]
            probabilities=logits.sigmoid()
            frame_responses={'frame':sample['frame'],'tasks':{}}
            for channel,name in enumerate(semantic):
                frame_responses['tasks'][name]={}
                for key,value in [('positive',1),('background',0)]:
                    observed=probabilities[channel][sample[name]==value]
                    semantic[name][key].extend(observed.tolist())
                    frame_responses['tasks'][name][key+'_mean_probability']=float(observed.mean()) if len(observed) else None
                    frame_responses['tasks'][name][key+'_pixels']=len(observed)
            per_frame.append(frame_responses)
            folder=dataset.frames[i]['folder']
            if folder in offroad_records:
                region=np.zeros((540,960),np.uint8)
                for x1,y1,x2,y2 in offroad_records[folder]['rectangles_half_open']:
                    region[y1:y2,x1:x2]=1
                region=cv2.resize(region,probabilities.shape[-2:][::-1],interpolation=cv2.INTER_NEAREST)>0
                for channel,name in enumerate(offroad):
                    assert torch.all(sample[name][region]==0)
                    offroad[name].extend(probabilities[channel][region].tolist())
            for index,(mask,target) in enumerate(zip(sample['instance_masks'],sample['directions'])):
                # Pool logits consistently with the training loss; masks are GT, not detections.
                scores=logits[2:,mask].mean(1).sigmoid().tolist()
                direction.append({'frame':sample['frame'],'instance_index':index,
                                  'ground_truth_direction_vector':target.tolist(),
                                  'probabilities_using_ground_truth_mask':scores})
            if len(sample['directions']):
                im=cv2.cvtColor((sample['image'].permute(1,2,0).numpy()*255).astype(np.uint8),cv2.COLOR_RGB2BGR)
                observed=im.copy()
                # Display only reviewed pixels; purple=arrow positive, cyan=lane positive, yellow=explicit background.
                lane=sample['lane'].numpy();arrow=sample['arrow'].numpy()
                observed[lane==1]=(255,255,0);observed[arrow==1]=(255,0,255)
                observed[(lane==0)|(arrow==0)]=(0,255,255)
                maps=[im,observed]
                for c in (0,1):
                    heat=cv2.applyColorMap((probabilities[c].numpy()*255).astype(np.uint8),cv2.COLORMAP_TURBO)
                    maps.append(cv2.addWeighted(im,.45,heat,.55,0))
                panels.append((sample['frame'],np.hstack(maps)))
    result={}
    for name,groups in semantic.items():
        result[name]={}
        for key,values in groups.items():
            v=np.array(values,dtype=np.float64)
            result[name][key]={'observed_pixels_at_model_resolution':len(v),
                              'mean_probability':float(v.mean()) if len(v) else None,
                              'probability_percentiles_10_50_90':np.quantile(v,[.1,.5,.9]).tolist() if len(v) else []}
        p=result[name]['positive']['mean_probability'];b=result[name]['background']['mean_probability']
        result[name]['mean_positive_minus_background']=p-b if p is not None and b is not None else None
    return {'epoch':state['epoch'],'checkpoint':str(checkpoint_path),'checkpoint_sha256':hashlib.sha256(checkpoint_bytes).hexdigest(),
            'resolution_width':config['width'],'semantic_responses':result,
            'oracle_mask_direction_diagnostics':direction,'dataset':str(analysis_root),'training_dataset':str(root),
            'per_frame_observed_responses':per_frame,
            'analysis_manifest_sha256':hashlib.sha256((analysis_root/'manifest.json').read_bytes()).hexdigest(),
            'new_offroad_patch_mean_response':{k:float(np.mean(v)) for k,v in offroad.items() if v},
            'independent_validation':False,'scope':'Observed training pixels only; unknown pixels excluded. Not independent accuracy.'},panels


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--checkpoints',nargs='+',required=True,type=Path)
    p.add_argument('--output',required=True,type=Path)
    p.add_argument('--evaluation-dataset',type=Path,help='Compare all checkpoints against the same local labels; not independent validation')
    a=p.parse_args();out=a.output.resolve()
    if (ROOT/'outputs').resolve() not in out.parents or out.exists():
        p.error('Use a new output under Song/outputs')
    torch.set_num_threads(2)
    reports=[];visuals=[]
    for checkpoint in a.checkpoints:
        report,panels=inspect(checkpoint.resolve(),a.evaluation_dataset);reports.append(report);visuals.append(panels)
    out.mkdir(parents=True)
    (out/'report.json').write_text(json.dumps({'schema':'song_training_response_diagnostic_v1','checkpoints':reports,
        'limits':['No independent validation, no AP/mIoU or generalization claims.',
                  'Sparse observed pixels are not representative of the full image.',
                  'Direction diagnostics use ground-truth instance masks, not predicted detections.']},ensure_ascii=False,indent=2)+'\n')
    rows=[];cards=[]
    for index,(report,panels) in enumerate(zip(reports,visuals)):
        for name,values in report['semantic_responses'].items():
            pos=values['positive']['mean_probability'];bg=values['background']['mean_probability'];gap=values['mean_positive_minus_background']
            run=html.escape(Path(report['checkpoint']).parent.name)
            rows.append(f'<tr><td>{run}</td><td>{report["epoch"]}</td><td>{name}</td><td>{pos:.5f}</td><td>{bg:.5f}</td><td>{gap:.5f}</td></tr>')
        for j,(frame,im) in enumerate(panels):
            name=f'checkpoint{index}_frame{j}.jpg';assert cv2.imwrite(str(out/name),im)
            cards.append(f'<h3>{report["epoch"]}轮：{html.escape(frame)}</h3><img src="{name}">')
    (out/'index.html').write_text('''<!doctype html><html lang="zh-CN"><meta charset="utf-8"><title>训练响应诊断</title>
<style>body{max-width:1500px;margin:30px auto;font:18px sans-serif}img{max-width:100%}td,th{padding:8px;border:1px solid #aaa}table{border-collapse:collapse}</style>
<h1>训练正标签与背景响应诊断</h1><p>只在已标注训练像素上统计。正标签概率应高于背景；差距接近0提示近似常数预测。此检查不能说明未知区域或新场景的检测效果。</p>
<table><tr><th>运行</th><th>本次轮次</th><th>任务</th><th>正标签平均概率</th><th>背景平均概率</th><th>差值</th></tr>'''+''.join(rows)+'''</table>
<p>下图依次为输入、已标区域、车道概率、箭头概率。已标区域中青色为车道正标签，紫色为箭头正标签，黄色为显式背景；其他像素未标注。热图蓝色低、红色高。</p>
<p>方向分支的诊断借助真实实例mask，不是独立箭头检测。没有独立验证精度。</p><a href="report.json">详细记录</a>'''+''.join(cards)+'</html>')
    print(json.dumps([{ 'epoch':r['epoch'],'separation':{k:v['mean_positive_minus_background'] for k,v in r['semantic_responses'].items()},'new_offroad_patch_mean_response':r['new_offroad_patch_mean_response']} for r in reports],indent=2))
    print(out/'index.html')


if __name__=='__main__':
    main()
