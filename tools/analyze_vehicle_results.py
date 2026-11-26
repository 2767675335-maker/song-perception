#!/usr/bin/env python3
"""CPU analysis of saved results: KITTI 3D matching at fixed score, not AP recomputation."""
import ast,csv,json,re
from pathlib import Path
import cv2
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import visualize_predictions as vis
ROOT=Path(__file__).resolve().parents[1]
OUT=ROOT/'outputs/vehicle_analysis'
RUN=ROOT/'external/OpenPCDet/output/custom_models/song_pointpillar_car/thesis_pp_car'


def functions():
    path=ROOT/'external/OpenPCDet/pcdet/datasets/kitti/kitti_object_eval_python/eval.py'
    tree=ast.parse(path.read_text());ctx={'np':np}
    for name in ['clean_data','image_box_overlap','compute_statistics_jit','get_thresholds','get_mAP_R40']:
        n=next(n for n in tree.body if isinstance(n,ast.FunctionDef) and n.name==name)
        n.decorator_list=[]
        exec(compile(ast.Module(body=[n],type_ignores=[]),str(path),'exec'),ctx)
    return ctx


def annotation(path,pred=False):
    lines=[line.split() for line in path.read_text().splitlines() if line.strip()]
    return {'name':np.array([p[0] for p in lines]),
      'bbox':np.array([[float(x) for x in p[4:8]] for p in lines]).reshape(-1,4),
      'occluded':np.array([int(p[2]) for p in lines]),'truncated':np.array([float(p[1]) for p in lines]),
      'alpha':np.array([float(p[3]) for p in lines]),
      'boxes':np.array([[float(x) for x in p[8:15]] for p in lines]).reshape(-1,7),
      'score':np.array([float(p[15]) if pred else 0 for p in lines])}


def overlaps(dt,gt,metric=2):
    result=np.zeros((len(dt['name']),len(gt['name'])))
    def polygon(b):
        h,w,l,x,y,z,ry=b
        if min(h,w,l)<=0:return None
        return vis.corners({'h':h,'w':w,'l':l,'center':np.array([x,y,z]),'ry':ry})[:4][:,[0,2]].astype(np.float32)
    gs=[polygon(b) for b in gt['boxes']]
    for i,d in enumerate(dt['boxes']):
        dp=polygon(d)
        if dp is None:continue
        for j,g in enumerate(gt['boxes']):
            if gs[j] is None:continue
            # Reject separated footprints before polygon intersection.
            if np.any(dp.max(0)<gs[j].min(0)) or np.any(gs[j].max(0)<dp.min(0)):continue
            area,_=cv2.intersectConvexConvex(dp,gs[j])
            intersection=max(0,float(area))
            if metric == 2:
                height=max(0,min(d[4],g[4])-max(d[4]-d[0],g[4]-g[0]))
                intersection*=height
                union=np.prod(d[:3])+np.prod(g[:3])-intersection
            else:
                union=d[1]*d[2]+g[1]*g[2]-intersection
            result[i,j]=intersection/union if union>0 else 0
    return result


def write_csv(path,rows):
    with path.open('w',encoding='utf-8-sig',newline='') as f:
        w=csv.DictWriter(f,fieldnames=rows[0].keys());w.writeheader();w.writerows(rows)


def main():
    OUT.mkdir(parents=True,exist_ok=True)
    log=(RUN/'train_20261113-175706.log').read_text()
    pattern=r'Train:\s+(\d+)/80.*?\[\s*(\d+)/5984.*?Loss:\s+([\d.eE+-]+)\s+\(([\d.eE+-]+)\)\s+LR:\s+([\d.eE+-]+).*?Acc_iter\s+(\d+)'
    records=[dict(epoch=int(a),batch=int(b),loss=float(c),running_loss=float(d),lr=float(e),iteration=int(f)) for a,b,c,d,e,f in re.findall(pattern,log)]
    assert records and max(r['epoch'] for r in records)==80
    write_csv(OUT/'training_samples.csv',records)
    epochs=[next(r for r in reversed(records) if r['epoch']==e) for e in range(1,81)]
    write_csv(OUT/'epoch_last_logged_loss.csv',epochs)
    fig,axs=plt.subplots(1,2,figsize=(12,4))
    axs[0].plot([r['epoch'] for r in epochs],[r['running_loss'] for r in epochs]);axs[0].set(xlabel='Epoch',ylabel='Last logged running-average loss',title='Training loss (not validation loss)');axs[0].grid(alpha=.25)
    axs[1].plot([r['iteration'] for r in records],[r['lr'] for r in records]);axs[1].set(xlabel='Iteration',ylabel='Learning rate',title='Adam OneCycle schedule');axs[1].grid(alpha=.25)
    fig.tight_layout();fig.savefig(OUT/'training_curves.png',dpi=180);plt.close(fig)
    ctx=functions();base=ROOT/'data/processed/kitti_format';pred=RUN/'eval/epoch_80/val/val/final_result/data'
    thresholds=[.1,.3,.5];names=['Easy','Moderate','Hard'];totals={(d,t):np.zeros(3,dtype=int) for d in range(3) for t in thresholds}
    per_sample=[]
    for sample in (base/'ImageSets/val.txt').read_text().split():
        gt=annotation(base/'training/label_2'/f'{sample}.txt');dt=annotation(pred/f'{sample}.txt',True)
        overlap=overlaps(dt,gt)
        gd=np.column_stack([gt['bbox'],gt['alpha']]);dd=np.column_stack([dt['bbox'],dt['alpha'],dt['score']])
        for difficulty in range(3):
            valid,ig,idt,dc=ctx['clean_data'](gt,dt,0,difficulty)
            for threshold in thresholds:
                tp,fp,fn,_,_=ctx['compute_statistics_jit'](overlap,gd,dd,np.array(ig),np.array(idt),np.array(dc).reshape(-1,4),2,.7,threshold,True,False)
                assert tp+fn<=valid  # Matches assigned to ignored small detections are excluded by KITTI.
                totals[difficulty,threshold]+=np.array([tp,fp,fn])
                if difficulty==1 and threshold==.3:per_sample.append(dict(sample=sample,tp=tp,fp=fp,fn=fn,eligible_gt=valid))
        if len(per_sample)%300==0:print('Analyzed',len(per_sample),flush=True)
    summary=[]
    for (d,t),(tp,fp,fn) in totals.items():
        summary.append(dict(difficulty=names[d],score_threshold=t,iou_3d_threshold=.7,tp=int(tp),fp=int(fp),fn=int(fn),precision=float(tp/(tp+fp)) if tp+fp else 0,recall=float(tp/(tp+fn)) if tp+fn else 0))
    write_csv(OUT/'fixed_threshold_metrics.csv',summary);write_csv(OUT/'per_sample_moderate_score03.csv',per_sample)
    selected={}
    good=[r for r in per_sample if r['tp']>=3 and r['fp']==0 and r['fn']==0]
    selected['matched_example']=sorted(good,key=lambda r:(-r['tp'],r['sample']))[0]
    selected['miss_example']=sorted(per_sample,key=lambda r:(-r['fn'],r['fp'],r['sample']))[0]
    selected['false_positive_example']=sorted(per_sample,key=lambda r:(-r['fp'],r['fn'],r['sample']))[0]
    for title,row in selected.items():
        sample=row['sample'];vis.render(sample,vis.labels(base/'training/label_2'/f'{sample}.txt'),vis.labels(pred/f'{sample}.txt',.3),base/'training',OUT,.3)
    data={'checkpoint':'checkpoint_epoch_80.pth','split':'1497 val frames, random 80/20 frame split',
          'matching':'Original KITTI clean_data and compute_statistics_jit (CPU), Car 3D IoU > 0.7. CPU footprint intersection via OpenCV. DontCare suppression is 2D-only in the original evaluator, not applied for 3D.',
          'limitations':'Fixed-threshold precision/recall are not AP_R40. Polygon overlaps near threshold may differ numerically from CUDA evaluator. GT Van and difficulty-excluded Car handled by original ignore rules. Case counts do not label individual colored boxes.',
          'last_logged_epoch1_loss':epochs[0]['running_loss'],'last_logged_epoch80_loss':epochs[-1]['running_loss'],'metrics':summary,'cases':selected}
    (OUT/'analysis.json').write_text(json.dumps(data,ensure_ascii=False,indent=2))
    print(json.dumps(data,ensure_ascii=False,indent=2))


if __name__=='__main__':main()
