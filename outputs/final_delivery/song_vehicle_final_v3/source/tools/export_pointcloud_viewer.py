#!/usr/bin/env python3
"""导出完全离线的交互式点云HTML，仅读取已有预测，不调用CUDA。"""
import argparse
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
from src.utils.kitti_input import calibration,crop_camera_fov
from src.utils.pointcloud_io import load_points
import visualize_predictions as vis

DEFAULT=ROOT/'external/OpenPCDet/output/custom_models/song_pointpillar_car/thesis_pp_car/eval/epoch_80/val/val/result.pkl'


def lidar_corners(box):
    box=np.asarray(box,dtype=float)
    if box.shape!=(7,) or not np.isfinite(box).all() or min(box[3:6])<=0:
        raise ValueError('LiDAR框必须为有限的中心坐标、正尺寸和朝向')
    x,y,z,dx,dy,dz,yaw=box
    local=np.array([[dx/2,dy/2,-dz/2],[dx/2,-dy/2,-dz/2],[-dx/2,-dy/2,-dz/2],[-dx/2,dy/2,-dz/2],
                    [dx/2,dy/2,dz/2],[dx/2,-dy/2,dz/2],[-dx/2,-dy/2,dz/2],[-dx/2,dy/2,dz/2]])
    c,s=np.cos(yaw),np.sin(yaw)
    return local@np.array([[c,s,0],[-s,c,0],[0,0,1]])+np.array([x,y,z])


def sample_points(points, maximum, seed):
    if maximum<1:raise ValueError('点数上限必须为正数')
    if len(points)>maximum:
        indices=np.sort(np.random.default_rng(seed).choice(len(points),maximum,replace=False))
        return points[indices]
    return points


def export(dataset,predictions,output,count=8,samples=None,max_points=30000,scope='fov'):
    dataset,predictions,output=Path(dataset),Path(predictions),Path(output)
    if output.exists():raise FileExistsError('不覆盖已有查看器目录')
    if count<1 or max_points<1 or scope not in {'fov','range'}:raise ValueError('参数不合法')
    ids=(dataset/'ImageSets/val.txt').read_text().split()
    selected=samples or select_ids(ids,count)
    if len(selected)!=len(set(selected)) or not set(selected)<=set(ids):raise ValueError('所选帧须属于val且不重复')
    with predictions.open('rb') as handle:values=pickle.load(handle)
    indexed={str(r['frame_id']):r for r in values}
    if len(indexed)!=len(values) or set(indexed)!=set(ids):raise ValueError('预测覆盖必须与验证划分一致')
    frames=[];data=dataset/'training'
    for sample in selected:
        points=load_points(data/'velodyne'/f'{sample}.bin');original=len(points)
        calib=calibration(data/'calib'/f'{sample}.txt')
        image=cv2.imread(str(data/'image_2'/f'{sample}.png'))
        if image is None:raise ValueError(f'相机图像不可读取: {sample}')
        if scope=='fov':points=crop_camera_fov(points,calib,image.shape[:2])
        mask=(points[:,0]>=0)&(points[:,0]<=69.12)&(np.abs(points[:,1])<=39.68)&(points[:,2]>=-3)&(points[:,2]<=1)
        points=points[mask];eligible=len(points)
        if not eligible:raise ValueError(f'{sample}视野/范围内没有点')
        points=sample_points(points,max_points,int(sample)+666)
        # 毫米级显示精度，指标评价仍使用原完整精度数据。
        xyz=np.round(points[:,:3],3).astype(float).tolist()
        gt=[]
        for box in vis.labels(data/'label_2'/f'{sample}.txt'):
            corners=calib.rect_to_lidar(vis.corners(box).astype(np.float32))
            gt.append({'corners':np.round(corners,4).tolist()})
        row=indexed[sample];pred=[]
        if not(len(row['name'])==len(row['boxes_lidar'])==len(row['score'])):raise ValueError('预测数组长度不一致')
        for name,box,score in zip(row['name'],row['boxes_lidar'],row['score']):
            if name!='Car':continue
            if not np.isfinite(score) or not 0<=score<=1:raise ValueError('预测分数非法')
            pred.append({'corners':np.round(lidar_corners(box),4).tolist(),'score':float(score)})
        frames.append({'id':sample,'points':xyz,'gt':gt,'pred':pred,'original_points':original,'eligible_points':eligible,'display_points':len(points)})
        print('[frame]',sample,'points',len(points),'GT',len(gt),'pred',len(pred),flush=True)
    metadata={'status':'complete','scope':scope,'point_range':[0,-39.68,-3,69.12,39.68,1],
              'selection':'explicit validation IDs' if samples else 'uniform validation IDs, not ranked by accuracy',
              'predictions':str(predictions.resolve()),'predictions_sha256':hashlib.sha256(predictions.read_bytes()).hexdigest(),
              'split_sha256':hashlib.sha256((dataset/'ImageSets/val.txt').read_bytes()).hexdigest(),
              'max_points':max_points,'seed':'frame id + 666','coordinate_system':'LiDAR x前 y左 z上，米',
              'notes':'Saved real predictions, no inference. GT includes all Car, including difficulty-ignored/out-of-range. Colors show source, not TP/FP/FN. Points sampled/rounded only for display. Prediction floor comes from original evaluation (0.1).'}
    payload=json.dumps({'metadata':metadata,'frames':frames},ensure_ascii=False,separators=(',',':'),allow_nan=False).replace('<','\\u003c')
    template=(ROOT/'src/visualization/pointcloud_viewer.html').read_text()
    page=template.replace('__SONG_DATA__',payload)
    output.mkdir(parents=True)
    (output/'index.html').write_text(page)
    (output/'manifest.json').write_text(json.dumps({**metadata,'frames':[{k:v for k,v in r.items() if k not in {'points','gt','pred'}} for r in frames]},ensure_ascii=False,indent=2))
    print('[viewer]',output/'index.html')
    return metadata


if __name__=='__main__':
    parser=argparse.ArgumentParser(description='离线交互式LiDAR点云查看器，无外部JS/CDN')
    parser.add_argument('--dataset',type=Path,default=ROOT/'data/processed/kitti_format')
    parser.add_argument('--predictions',type=Path,default=DEFAULT,help='仅本项目生成的可信result.pkl')
    parser.add_argument('--output',type=Path,default=ROOT/'outputs/pointcloud_viewer/epoch80')
    parser.add_argument('--count',type=int,default=8)
    parser.add_argument('--samples',nargs='+')
    parser.add_argument('--max-points',type=int,default=30000)
    parser.add_argument('--point-scope',choices=['fov','range'],default='fov',help='默认相机视野内点云；range显示检测范围内全部点云')
    args=parser.parse_args()
    export(args.dataset,args.predictions,args.output,args.count,args.samples,args.max_points,args.point_scope)
