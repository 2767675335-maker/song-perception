#!/usr/bin/env python3
"""用同一KITTI二维协议评价PointPillars投影或YOLO JSON预测。"""
import argparse
import datetime
import hashlib
import json
import pickle
from pathlib import Path
import re
import sys
import numpy as np

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from src.evaluation.kitti_2d import annotation,read_kitti,evaluate,select_yolo_objects

DEFAULT_RUN=ROOT/'external/OpenPCDet/output/custom_models/song_pointpillar_car/thesis_pp_car/eval/epoch_80/val/val'


def load_predictions(folder, ids, format, score_floor):
    if format=='pcdet-pkl':
        # 仅读取本项目生成的可信pickle，禁止未知来源文件。
        with folder.open('rb') as f:values=pickle.load(f)
        indexed={str(row['frame_id']):row for row in values}
        if len(indexed)!=len(values) or set(indexed)!=set(ids):
            raise ValueError('pickle预测帧覆盖不一致或重复')
        results=[]
        for sample in ids:
            row=indexed[sample]
            annotation(row['name'],row['bbox'],row['score'])
            keep=row['score']>=score_floor
            # 保留原数组dtype，复现官方原始输入的浮点计算路径。
            results.append({k:row[k][keep] for k in ['name','bbox','score','alpha']})
        return results
    suffix='.txt' if format=='kitti' else '.json'
    actual={p.stem for p in folder.glob('*'+suffix)}
    if actual!=set(ids):
        raise ValueError(f'预测与验证集不一致，缺少{len(set(ids)-actual)}帧，多出{len(actual-set(ids))}帧；空预测也必须保留文件')
    results=[]
    for sample in ids:
        path=folder/(sample+suffix)
        if format=='kitti':result=read_kitti(path,True,score_floor)
        else:
            data=json.loads(path.read_text())
            if data['frame_id']!=sample:raise ValueError(f'JSON帧ID不匹配: {path}')
            objects=data['objects']
            selected=select_yolo_objects(objects,score_floor)
            result=annotation([o['class'] for o in selected],[o['bbox_xyxy'] for o in selected],[o['score'] for o in selected])
        results.append(result)
    return results


def main():
    parser=argparse.ArgumentParser(description='Car二维IoU=0.7 AP_R40，原KITTI难度与忽略规则，仅CPU')
    parser.add_argument('--predictions',type=Path,default=DEFAULT_RUN/'result.pkl')
    parser.add_argument('--format',choices=['kitti','yolo-json','pcdet-pkl'],default='pcdet-pkl')
    parser.add_argument('--name',default='PointPillars epoch80 projection')
    parser.add_argument('--dataset',type=Path,default=ROOT/'data/processed/kitti_format')
    parser.add_argument('--gt-infos',type=Path,default=ROOT/'external/OpenPCDet/data/kitti/kitti_infos_val.pkl',help='本项目可信GT索引，与原评估完全相同')
    parser.add_argument('--score-floor',type=float,default=.1,help='统一保存分数下限；默认与原PointPillars保存预测相同')
    parser.add_argument('--reference-log',type=Path,help='可选，与严格IoU0.7 AP_R40下的bbox AP核对，失败时退出非零')
    parser.add_argument('--output',type=Path)
    args=parser.parse_args()
    if not 0<=args.score_floor<=1:parser.error('score-floor必须在[0,1]')
    split=args.dataset/'ImageSets/val.txt';ids=split.read_text().split()
    if not ids or len(set(ids))!=len(ids):parser.error('验证划分为空或有重复帧')
    out=args.output or ROOT/'outputs/unified_2d'/datetime.datetime.now().strftime('%Y%m%d-%H%M%S-%f')
    if out.exists():parser.error('保留已有报告，拒绝覆盖')
    with args.gt_infos.open('rb') as f:infos=pickle.load(f)
    indexed={str(row['point_cloud']['lidar_idx']):row['annos'] for row in infos}
    if len(indexed)!=len(infos) or set(indexed)!=set(ids):raise ValueError('GT索引帧覆盖与val划分不同')
    gt=[indexed[sample] for sample in ids]
    dt=load_predictions(args.predictions,ids,args.format,args.score_floor)
    print(f'[evaluate] {len(ids)} frames, CPU only',flush=True)
    ap,curves=evaluate(gt,dt)
    report={'model':args.name,'metric':'KITTI Car bbox AP_R40 @ IoU 0.7','ap_percent':ap,
        'frames':len(ids),'score_floor':args.score_floor,'predictions':str(args.predictions.resolve()),
        'format':args.format,'split_sha256':hashlib.sha256(split.read_bytes()).hexdigest(),
        'gt_infos':str(args.gt_infos.resolve()),'gt_infos_sha256':hashlib.sha256(args.gt_infos.read_bytes()).hexdigest(),
        'evaluator_sha256':hashlib.sha256((ROOT/'external/OpenPCDet/pcdet/datasets/kitti/kitti_object_eval_python/eval.py').read_bytes()).hexdigest(),
        'rules':'Original KITTI clean_data, matching, DontCare suppression, thresholds and 40 recall interpolation. Camera pixel xyxy; no inclusive +1 area.',
        'limitations':'Same random-frame validation split, sequence independence not established. Projection rectangles and image annotations differ; training/pretraining and sensor differences remain. Not 3D AP; no AOS.'}
    passed=True
    if args.reference_log:
        text=args.reference_log.read_text()
        match=re.search(r'Car AP_R40@0\.70, 0\.70, 0\.70:\s*bbox\s+AP:([^\n]+)',text)
        if not match:raise ValueError('参考日志缺少严格IoU0.7 Car bbox AP_R40')
        expected=dict(zip(['Easy','Moderate','Hard'],map(float,match[1].split(','))))
        passed=all(abs(ap[d]-expected[d])<=.00011 for d in ap)
        report['reference_check']={'passed':passed,'expected':expected,'log':str(args.reference_log.resolve()),'tolerance_percentage_points':.00011}
    out.mkdir(parents=True)
    (out/'report.json').write_text(json.dumps(report,ensure_ascii=False,indent=2))
    np.savez_compressed(out/'curves.npz',**curves)
    md=[f'# {args.name} 二维评估','','Car / 二维IoU=0.7 / AP_R40 / 原KITTI忽略规则。',
        '', '| Easy | Moderate | Hard |','| --- | --- | --- |',f'| {ap["Easy"]:.4f}% | {ap["Moderate"]:.4f}% | {ap["Hard"]:.4f}% |',
        '',f'验证{len(ids)}帧，统一分数下限{args.score_floor}。不是三维AP，也不是逐帧准确率。',
        '', '模型训练初始化、传感器和框定义差异仍需单独说明；原分数下限以下的预测无法恢复。']
    if args.reference_log:md+=['',f'原日志对照：{"通过" if passed else "失败，请勿将报告视为已验收"}。']
    (out/'report.md').write_text('\n'.join(md))
    print(json.dumps(report,ensure_ascii=False,indent=2));print('[output]',out)
    raise SystemExit(0 if passed else 1)


if __name__=='__main__':main()
