#!/usr/bin/env python3
"""同帧展示GT、PointPillars投影与真实YOLO预测；不运行模型。"""
import argparse
import csv
import datetime
import hashlib
import html
import json
from pathlib import Path
import pickle
import sys
import cv2
import numpy as np

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from src.evaluation.benchmark import select_ids
from src.evaluation.kitti_2d import annotation,read_kitti,select_yolo_objects
import visualize_predictions as vis

DEFAULT=ROOT/'external/OpenPCDet/output/custom_models/song_pointpillar_car/thesis_pp_car/eval/epoch_80/val/val/result.pkl'


def choose_samples(ids, samples, count):
    if samples:
        if len(samples)!=len(set(samples)) or not set(samples)<=set(ids):
            raise ValueError('显式样本必须属于验证集且不能重复')
        return samples
    return select_ids(ids,count)


def yolo_objects(path, sample, threshold):
    data=json.loads(Path(path).read_text())
    if data['frame_id']!=sample:raise ValueError('YOLO JSON帧ID不符')
    objects=data['objects']
    return select_yolo_objects(objects,threshold)


def rectangle(image, box, color, text=None):
    h,w=image.shape[:2]
    x1,y1,x2,y2=np.rint(box).astype(int)
    x1,x2=np.clip([x1,x2],0,w-1);y1,y2=np.clip([y1,y2],0,h-1)
    if x2<=x1 or y2<=y1:return
    cv2.rectangle(image,(int(x1),int(y1)),(int(x2),int(y2)),color,2,cv2.LINE_AA)
    if text:cv2.putText(image,text,(int(x1),int(max(14,y1-3))),cv2.FONT_HERSHEY_SIMPLEX,.45,color,1,cv2.LINE_AA)


def render(sample,image,gt,pp,yolo,calib,threshold,cell_width=1000):
    green=(70,220,70);orange=(30,150,255);cyan=(240,210,50)
    panels=[]
    gt_image=image.copy()
    for box in gt['bbox'][gt['name']=='Car']:rectangle(gt_image,box,green)
    for box in gt['bbox'][gt['name']=='DontCare']:
        rectangle(gt_image,box,(180,180,180),'DontCare / ignore')
    panels.append(('GT: Car green / DontCare gray',gt_image))
    pp_image=image.copy();keep=np.flatnonzero((pp['name']=='Car')&(pp['score']>=threshold))
    for i in keep:
        l,h,w=pp['dimensions'][i]
        box={'h':h,'w':w,'l':l,'center':pp['location'][i],
             'ry':pp['rotation_y'][i],'score':float(pp['score'][i])}
        vis.projection(pp_image,box,calib,orange)
        rectangle(pp_image,pp['bbox'][i],cyan,f'Car {pp["score"][i]:.2f}')
    panels.append((f'PointPillars: 3D orange / saved 2D cyan | {len(keep)} boxes',pp_image))
    yolo_image=image.copy()
    if yolo is None:
        overlay=np.full_like(yolo_image,25)
        yolo_image=cv2.addWeighted(yolo_image,.25,overlay,.75,0)
        cv2.putText(yolo_image,'YOLO predictions not provided',(35,image.shape[0]//2),cv2.FONT_HERSHEY_SIMPLEX,.9,(230,230,230),2,cv2.LINE_AA)
        title='YOLOv8: NOT PROVIDED (not zero detections)'
    else:
        for obj in yolo:rectangle(yolo_image,obj['bbox_xyxy'],orange,f'Car {obj["score"]:.2f}')
        title=f'YOLOv8: Car 2D predictions | {len(yolo)} boxes'
    panels.append((title,yolo_image))
    cells=[]
    for title,panel in panels:
        height=round(panel.shape[0]*cell_width/panel.shape[1])
        panel=cv2.resize(panel,(cell_width,height))
        header=np.full((48,cell_width,3),25,np.uint8)
        cv2.putText(header,title,(12,30),cv2.FONT_HERSHEY_SIMPLEX,.55,(240,240,240),1,cv2.LINE_AA)
        cells.append(np.vstack([header,panel]))
    canvas=np.hstack(cells)
    header=np.full((50,canvas.shape[1],3),18,np.uint8)
    cv2.putText(header,f'KITTI val {sample} | same image | score >= {threshold:.2f} | colors indicate source, NOT TP/FP/FN',
                (15,32),cv2.FONT_HERSHEY_SIMPLEX,.7,(240,240,240),1,cv2.LINE_AA)
    return np.vstack([header,canvas]),int(len(keep))


def main():
    parser=argparse.ArgumentParser(description='同帧三栏对比；读取保存预测，无GPU任务')
    parser.add_argument('--pointpillars',type=Path,default=DEFAULT,help='本项目可信result.pkl')
    parser.add_argument('--pointpillars-name',default='PointPillars epoch80')
    parser.add_argument('--yolo-predictions',type=Path,help='eval_yolo.py生成的predictions目录')
    parser.add_argument('--yolo-name',default='YOLOv8')
    parser.add_argument('--dataset',type=Path,default=ROOT/'data/processed/kitti_format')
    parser.add_argument('--score-thresh',type=float,default=.3)
    parser.add_argument('--samples',nargs='+')
    parser.add_argument('--count',type=int,default=8)
    parser.add_argument('--output',type=Path)
    args=parser.parse_args()
    if not 0<=args.score_thresh<=1 or args.count<1:parser.error('阈值/count不合法')
    split=args.dataset/'ImageSets/val.txt';ids=split.read_text().split()
    selected=choose_samples(ids,args.samples,args.count)
    with args.pointpillars.open('rb') as handle:values=pickle.load(handle)
    indexed={str(row['frame_id']):row for row in values}
    if len(indexed)!=len(values) or set(indexed)!=set(ids):raise ValueError('PointPillars预测必须完整对应验证集')
    output=args.output or ROOT/'outputs/visual_comparison'/datetime.datetime.now().strftime('%Y%m%d-%H%M%S-%f')
    if output.exists():parser.error('不覆盖已有报告')
    data=args.dataset/'training';prepared=[]
    for sample in selected:
        image=cv2.imread(str(data/'image_2'/f'{sample}.png'))
        if image is None:raise ValueError(f'无法读取{sample}图像')
        gt=read_kitti(data/'label_2'/f'{sample}.txt')
        pp=indexed[sample];annotation(pp['name'],pp['bbox'],pp['score'])
        yolo=yolo_objects(args.yolo_predictions/f'{sample}.json',sample,args.score_thresh) if args.yolo_predictions else None
        prepared.append((sample,image,gt,pp,yolo))
    output.mkdir(parents=True)
    rows=[]
    manifest={'status':'writing','selection':'explicit validation IDs' if args.samples else 'evenly spaced validation IDs, not ranked by accuracy',
        'pointpillars':str(args.pointpillars.resolve()),'pointpillars_sha256':hashlib.sha256(args.pointpillars.read_bytes()).hexdigest(),
        'pointpillars_name':args.pointpillars_name,'yolo_name':args.yolo_name,
        'yolo_predictions':str(args.yolo_predictions.resolve()) if args.yolo_predictions else None,
        'yolo_provided':bool(args.yolo_predictions),'score_threshold':args.score_thresh,
        'split_sha256':hashlib.sha256(split.read_bytes()).hexdigest(),
        'notes':'GT panel shows DontCare regions in gray. Ignore regions are not model predictions or automatic TP/FP/FN decisions. Same images, saved real predictions. GT includes difficulty-ignored/out-of-range Car. Source colors are not matching labels. Missing YOLO differs from empty prediction. No inference, metrics or timing computed.'}
    def save():(output/'manifest.json').write_text(json.dumps({**manifest,'samples':rows},ensure_ascii=False,indent=2))
    save()
    for sample,image,gt,pp,yolo in prepared:
        calib=vis.module.Calibration(str(data/'calib'/f'{sample}.txt'))
        canvas,count=render(sample,image,gt,pp,yolo,calib,args.score_thresh)
        filename=f'{sample}_comparison.jpg'
        if not cv2.imwrite(str(output/filename),canvas,[cv2.IMWRITE_JPEG_QUALITY,92]):raise OSError(filename)
        rows.append({'sample':sample,'image':filename,'gt_car_count':int(sum(gt['name']=='Car')),
            'pointpillars_count':count,'yolo_count':len(yolo) if yolo is not None else None})
        print(sample,'PointPillars',count,'YOLO',len(yolo) if yolo is not None else '未提供',flush=True)
    with (output/'samples.csv').open('w',newline='',encoding='utf-8-sig') as handle:
        writer=csv.DictWriter(handle,fieldnames=rows[0]);writer.writeheader();writer.writerows(rows)
    cards=''.join(f'<section><h2>{r["sample"]}</h2><a href="{r["image"]}"><img loading="lazy" src="{r["image"]}"></a></section>' for r in rows)
    page=f'''<!doctype html><html lang="zh"><meta charset="utf-8"><title>同帧检测对比</title><style>body{{margin:25px;background:#171c22;color:#eee;font:16px/1.7 sans-serif}}img{{width:100%}}section{{margin:30px 0}}a{{color:#7cdaff}}</style><h1>同帧汽车检测对比</h1><p>左：绿色为真实Car二维框，灰色为KITTI标注的DontCare忽略区域；中：{html.escape(args.pointpillars_name)}三维框投影（橙）及保存的二维包围框（青）；右：{html.escape(args.yolo_name)}二维预测。</p><p>显示阈值{args.score_thresh:.2f}；颜色表示来源，不表示检测正确。灰色区域不作为普通Car漏检计数，预测是否被忽略仍由KITTI评价规则决定。真实Car标签还含难度忽略及检测范围外目标，框数不是TP/FP/FN。{'YOLO使用实际提供的JSON预测。' if args.yolo_predictions else 'YOLO尚未提供，右栏占位不代表零检出，也不是模型预测。'}</p><p>默认均匀选帧，未按准确率筛选；显式选帧情况记录在manifest.json。图片只读保存结果，不计算AP或测速。</p>{cards}</html>'''
    (output/'index.html').write_text(page)
    manifest['status']='complete';save();print('[output]',output)


if __name__=='__main__':main()
