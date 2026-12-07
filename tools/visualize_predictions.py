#!/usr/bin/env python3
"""Render saved KITTI predictions against GT with calibrated camera/BEV geometry."""
import argparse
import csv
import html
import importlib.util
import json
from pathlib import Path
import pickle
import sys
import cv2
import numpy as np
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from src.utils.detection_defaults import CLASSES, DATA, POINTPILLARS_VAL, POINTPILLARS_WEIGHTS
EDGES = [(0,1),(1,2),(2,3),(3,0),(4,5),(5,6),(6,7),(7,4),(0,4),(1,5),(2,6),(3,7)]
GT_COLOR = (70, 220, 70)
PRED_COLOR = (30, 150, 255)
spec = importlib.util.spec_from_file_location('kitti_calibration', ROOT/'external/OpenPCDet/pcdet/utils/calibration_kitti.py')
module = importlib.util.module_from_spec(spec)
spec.loader.exec_module(module)


def labels(path, threshold=None):
    result=[]
    for line in path.read_text().splitlines():
        p=line.split()
        if len(p)<15 or p[0] not in ('Car', 'Pedestrian', 'Cyclist'):continue
        score=float(p[15]) if len(p)>15 else None
        if threshold is not None and (score is None or score<threshold):continue
        h,w,l=map(float,p[8:11]);x,y,z,ry=map(float,p[11:15])
        if min(h,w,l)<=0:continue
        result.append({'name':p[0],'h':h,'w':w,'l':l,'center':np.array([x,y,z]),'ry':ry,'score':score})
    return result


def corners(box):
    l,w,h=box['l'],box['w'],box['h']
    points=np.array([[l/2,0,w/2],[l/2,0,-w/2],[-l/2,0,-w/2],[-l/2,0,w/2],
                     [l/2,-h,w/2],[l/2,-h,-w/2],[-l/2,-h,-w/2],[-l/2,-h,w/2]])
    c,s=np.cos(box['ry']),np.sin(box['ry'])
    rotation=np.array([[c,0,s],[0,1,0],[-s,0,c]])
    return points@rotation.T+box['center']


def projection(canvas, box, calib, color, prediction=False):
    xyz=corners(box)
    for start,end in EDGES:
        a,b=xyz[start].copy(),xyz[end].copy()
        if a[2]<=.1 and b[2]<=.1:continue
        if a[2]<=.1:a=a+(.1-a[2])/(b[2]-a[2])*(b-a)
        if b[2]<=.1:b=b+(.1-b[2])/(a[2]-b[2])*(a-b)
        uv,depth=calib.rect_to_img(np.array([a,b]))
        if not np.isfinite(uv).all():continue
        uv=np.clip(uv,-1e6,1e6).astype(int)
        visible,p1,p2=cv2.clipLine((0,0,canvas.shape[1],canvas.shape[0]),tuple(uv[0]),tuple(uv[1]))
        if visible:cv2.line(canvas,p1,p2,color,2,cv2.LINE_AA)
    if prediction:
        uv,_=calib.rect_to_img(np.array([box['center']]))
        x,y=np.rint(uv[0]).astype(int)
        if 0<=x<canvas.shape[1] and 0<=y<canvas.shape[0]:
            cv2.putText(canvas,f'{box["score"]:.2f}',(x,max(15,y)),cv2.FONT_HERSHEY_SIMPLEX,.45,color,1,cv2.LINE_AA)


def bev_coordinate(xyz,width,height):
    return np.column_stack(((39.68-xyz[:,1])/79.36*(width-1),(69.12-xyz[:,0])/69.12*(height-1)))


def render(sample,gt,pred,data,out,threshold):
    calib=module.Calibration(str(data/'calib'/f'{sample}.txt'))
    image=cv2.imread(str(data/'image_2'/f'{sample}.png'))
    if image is None:raise ValueError(f'Image unreadable: {sample}')
    panels=[]
    for title,items,color,is_pred in [('Ground truth: Car / Pedestrian / Cyclist',gt,GT_COLOR,False),
                                      (f'Prediction: epoch 80, score >= {threshold:.2f}',pred,PRED_COLOR,True)]:
        panel=image.copy()
        for b in items:projection(panel,b,calib,color,is_pred)
        banner=np.full((38,panel.shape[1],3),25,np.uint8)
        cv2.putText(banner,title,(12,26),cv2.FONT_HERSHEY_SIMPLEX,.65,color,1,cv2.LINE_AA)
        panels.extend([banner,panel])
    camera=np.vstack(panels)
    width=image.shape[1];height=800
    bev=np.full((height,width,3),18,np.uint8)
    pts=np.fromfile(data/'velodyne'/f'{sample}.bin',dtype=np.float32).reshape(-1,4)
    mask=(pts[:,0]>=0)&(pts[:,0]<=69.12)&(np.abs(pts[:,1])<=39.68)&(pts[:,2]>=-3)&(pts[:,2]<=1)
    pixel=bev_coordinate(pts[mask,:3],width,height).astype(int)
    bev[pixel[:,1],pixel[:,0]]=(140,140,140)
    for distance in [10,20,30,40,50,60]:
        y=int((69.12-distance)/69.12*(height-1))
        cv2.line(bev,(0,y),(width-1,y),(45,45,45),1)
        cv2.putText(bev,f'{distance}m',(5,y-3),cv2.FONT_HERSHEY_SIMPLEX,.4,(180,180,180),1)
    for items,color in [(gt,GT_COLOR),(pred,PRED_COLOR)]:
        for box in items:
            lidar=calib.rect_to_lidar(corners(box)[:4].astype(np.float32))
            xy=bev_coordinate(lidar,width,height)
            # Draw outside-range boxes with clipping rather than shifting them into the view.
            for a,b in [(0,1),(1,2),(2,3),(3,0)]:
                visible,p1,p2=cv2.clipLine((0,0,width,height),tuple(np.rint(xy[a]).astype(int)),tuple(np.rint(xy[b]).astype(int)))
                if visible:cv2.line(bev,p1,p2,color,2,cv2.LINE_AA)
    banner=np.full((70,width,3),25,np.uint8)
    cv2.putText(banner,f'KITTI val {sample} | GT green | Predictions orange | threshold {threshold:.2f}',(12,26),cv2.FONT_HERSHEY_SIMPLEX,.55,(240,240,240),1)
    cv2.putText(banner,'BEV: up = forward, left = LiDAR +y. Labels include ignored/out-of-range objects.',(12,52),cv2.FONT_HERSHEY_SIMPLEX,.48,(200,200,200),1)
    target=out/f'{sample}_comparison.jpg'
    if not cv2.imwrite(str(target),np.vstack([banner,camera,bev]),[cv2.IMWRITE_JPEG_QUALITY,94]):raise OSError(target)
    return target


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument('--score-thresh',type=float,default=.3)
    parser.add_argument('--samples',nargs='+')
    parser.add_argument('--count',type=int,default=8)
    parser.add_argument('--output',type=Path,default=ROOT/'outputs/three_class/visualization_epoch80')
    parser.add_argument('--predictions',type=Path,default=POINTPILLARS_VAL)
    parser.add_argument('--dataset',type=Path,default=DATA)
    args=parser.parse_args()
    if not 0<=args.score_thresh<=1 or args.count<1:parser.error('Invalid threshold/count')
    data=args.dataset/'training'
    ids=(args.dataset/'ImageSets/val.txt').read_text().split()
    with args.predictions.open('rb') as handle:
        values=pickle.load(handle)
    indexed={str(row['frame_id']):row for row in values}
    if len(indexed)!=len(values) or set(indexed)!=set(ids):
        parser.error('预测帧必须完整对应验证集')
    if args.samples:
        if set(args.samples)-set(ids):parser.error('All samples must belong to val split')
        selected=args.samples
    else:
        # Evenly spaced IDs, fixed independently of prediction accuracy.
        selected=[ids[i] for i in np.linspace(0,len(ids)-1,min(args.count,len(ids)),dtype=int)]
    if args.output.exists():
        parser.error('输出目录已存在，请指定新目录')
    args.output.mkdir(parents=True)
    rows=[]
    for sample in selected:
        gt=labels(data/'label_2'/f'{sample}.txt')
        row=indexed[sample]
        pred=[]
        for name,dimensions,location,yaw,score in zip(row['name'],row['dimensions'],row['location'],
                                                   row['rotation_y'],row['score'],strict=True):
            if name in CLASSES and score>=args.score_thresh:
                length,height,width=dimensions
                pred.append({'name':str(name),'h':height,'w':width,'l':length,
                             'center':location,'ry':yaw,'score':float(score)})
        target=render(sample,gt,pred,data,args.output,args.score_thresh)
        rows.append({'sample':sample,'ground_truth_count':len(gt),'prediction_count':len(pred),'score_threshold':args.score_thresh,'image':target.name})
        print(sample,'GT',len(gt),'pred',len(pred),target,flush=True)
    with (args.output/'samples.csv').open('w',newline='',encoding='utf-8-sig') as f:
        writer=csv.DictWriter(f,fieldnames=rows[0].keys());writer.writeheader();writer.writerows(rows)
    report={'checkpoint':str(POINTPILLARS_WEIGHTS) if args.predictions==POINTPILLARS_VAL else None,
            'classes':CLASSES,
            'prediction_source':str(args.predictions),'selection':'explicit IDs' if args.samples else 'evenly spaced validation IDs; not ranked by accuracy',
            'notes':'Saved real predictions. GT includes ignored/truncated/out-of-range labels; counts are not TP/FP/FN. Display threshold differs from evaluation threshold 0.1.', 'samples':rows}
    (args.output/'provenance.json').write_text(json.dumps(report,ensure_ascii=False,indent=2))
    cards=''.join(f'<section><h2>验证集 {r["sample"]}</h2><a href="{r["image"]}"><img loading="lazy" src="{r["image"]}"></a></section>' for r in rows)
    page=f'''<!doctype html><html lang="zh"><meta charset="utf-8"><title>PointPillars 检测可视化</title><style>body{{max-width:1250px;margin:30px auto;background:#14191f;color:#eee;font:16px sans-serif}}img{{width:100%}}section{{margin:35px 0}}a{{color:#ffa11e}}</style><h1>PointPillars 第80轮检测可视化</h1><p>验证集均匀抽取样本；绿色为真实框，橙色为模型预测。显示阈值 {args.score_thresh:.2f}。每张图依次为真实框相机投影、预测框相机投影、鸟瞰图对比。</p><p>本页使用实际保存的预测；图片不是重新推理或人工修框。真实标签含评估忽略目标及检测范围外目标，图中数量不能直接作为误检漏检统计。</p>{cards}</html>'''
    (args.output/'index.html').write_text(page,encoding='utf-8')


if __name__=='__main__':main()
