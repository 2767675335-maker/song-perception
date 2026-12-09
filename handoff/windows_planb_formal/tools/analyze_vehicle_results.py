#!/usr/bin/env python3
"""Shared CPU KITTI matching and overlap functions for three-class analyses."""
import ast
import csv
from pathlib import Path
import cv2
import numpy as np
import visualize_predictions as vis

ROOT = Path(__file__).resolve().parents[1]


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
