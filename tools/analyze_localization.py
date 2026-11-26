#!/usr/bin/env python3
"""Diagnose strict-IoU misses via conservative pairing and GT oracle substitutions."""
from collections import Counter, defaultdict
import csv
import html
import json
from pathlib import Path
import numpy as np
import analyze_vehicle_results as analysis
import visualize_predictions as vis

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / 'outputs/localization_analysis'


def iou(pred, gt):
    return float(analysis.overlaps({'name':['Car'],'boxes':np.array([pred])},
                                   {'name':['Car'],'boxes':np.array([gt])})[0,0])


def center(box):
    return np.array([box[3],box[4]-box[0]/2,box[5]])


def substitute(pred, gt, component):
    result = pred.copy()
    c = center(pred)
    if component == 'center':
        c = center(gt)
    elif component == 'size':
        result[:3] = gt[:3]
    elif component == 'yaw':
        result[6] = gt[6]
    else:
        raise ValueError(component)
    result[3:6] = c + np.array([0,result[0]/2,0])
    return result


def point_count(rect, box):
    delta = rect - box[3:6]
    c,s = np.cos(box[6]),np.sin(box[6])
    x = delta[:,0]*c-delta[:,2]*s
    z = delta[:,0]*s+delta[:,2]*c
    return int(((np.abs(x)<=box[2]/2) & (np.abs(z)<=box[1]/2) &
                (delta[:,1]<=0) & (delta[:,1]>=-box[0])).sum())


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    source = ROOT/'outputs/vehicle_errors/gt_error_details.csv'
    if not source.is_file():
        raise SystemExit('请先运行 python tools/analyze_vehicle_errors.py')
    by_frame = defaultdict(list)
    with source.open(encoding='utf-8-sig') as f:
        for row in csv.DictReader(f):
            if row['status'] == 'FN' and row['diagnostic'] == 'localization_candidate':
                by_frame[row['sample']].append(int(row['gt_index']))
    data = ROOT/'data/processed/kitti_format/training'
    predictions = analysis.RUN/'eval/epoch_80/val/val/final_result/data'
    clean = analysis.functions()['clean_data']
    fp_by_frame = defaultdict(set)
    with (ROOT/'outputs/vehicle_errors/unmatched_prediction_details.csv').open(encoding='utf-8-sig') as f:
        for row in csv.DictReader(f):fp_by_frame[row['sample']].add(int(row['prediction_index']))
    rows=[]; excluded=Counter()
    for sample, misses in by_frame.items():
        gt=analysis.annotation(data/'label_2'/f'{sample}.txt');dt=analysis.annotation(predictions/f'{sample}.txt',True)
        overlap=analysis.overlaps(dt,gt)
        _,ig,idt,_=clean(gt,dt,0,1)
        valid_gt=np.flatnonzero(np.array(ig)==0)
        high=np.flatnonzero((np.array(idt)==0)&(dt['score']>=.3))
        calib=vis.module.Calibration(str(data/'calib'/f'{sample}.txt'))
        points=np.fromfile(data/'velodyne'/f'{sample}.bin',dtype=np.float32).reshape(-1,4)
        rect=calib.lidar_to_rect(points[:,:3])
        for i in misses:
            j=int(high[np.argmax(overlap[high,i])])
            if j not in fp_by_frame[sample]:
                excluded['candidate_already_assigned_or_ignored']+=1;continue
            if int(valid_gt[np.argmax(overlap[j,valid_gt])]) != i:
                excluded['not_mutual_best_overlap']+=1;continue
            p,g=dt['boxes'][j],gt['boxes'][i]
            delta=center(p)-center(g)
            if np.linalg.norm(delta)>2:
                excluded['center_distance_above_2m']+=1;continue
            fixes={kind:iou(substitute(p,g,kind),g) for kind in ['center','size','yaw']}
            yaw=abs((p[6]-g[6]+np.pi/2)%np.pi-np.pi/2)
            rows.append({'sample':sample,'gt_index':i,'prediction_index':j,'camera_depth_m':float(g[5]),
                'group':'far_40m_plus' if g[5]>=40 else 'below_40m',
                'gt_lidar_points':point_count(rect,g),'score':float(dt['score'][j]),'original_iou':float(overlap[j,i]),
                'center_error_m':float(np.linalg.norm(delta)),'lateral_error_m':float(abs(delta[0])),
                'vertical_error_m':float(abs(delta[1])),'depth_error_m':float(abs(delta[2])),
                'height_abs_error_m':float(abs(p[0]-g[0])),'width_abs_error_m':float(abs(p[1]-g[1])),
                'length_abs_error_m':float(abs(p[2]-g[2])),'yaw_axis_error_deg':float(np.degrees(yaw)),
                **{f'oracle_{kind}_iou':value for kind,value in fixes.items()}})
    assert len(rows)+sum(excluded.values())==sum(map(len,by_frame.values()))
    if not rows:raise SystemExit('没有通过保守配对的候选')
    analysis.write_csv(OUT/'paired_localization_errors.csv',rows)
    summary=[]
    for group in ['all','below_40m','far_40m_plus']:
        subset=[r for r in rows if group=='all' or r['group']==group]
        if not subset:continue
        values={'group':group,'pairs':len(subset)}
        for key in ['center_error_m','lateral_error_m','vertical_error_m','depth_error_m',
                    'height_abs_error_m','width_abs_error_m','length_abs_error_m','yaw_axis_error_deg','gt_lidar_points']:
            values['median_'+key]=float(np.median([r[key] for r in subset]))
        for kind in ['center','size','yaw']:
            values['oracle_'+kind+'_rescued']=sum(r[f'oracle_{kind}_iou']>.7 for r in subset)
            values['median_oracle_'+kind+'_iou']=float(np.median([r[f'oracle_{kind}_iou'] for r in subset]))
        summary.append(values)
    report={'candidate_fn_count':sum(map(len,by_frame.values())),'accepted_pairs':len(rows),'excluded':dict(excluded),
        'pairing':'FN best valid score>=0.3 prediction must be FP and reciprocally prefer this eligible GT by 3D IoU; geometric center separation <=2m.',
        'summary':summary,'limitations':'Pairing is heuristic, not identity ground truth. Oracle changes use GT, are not deployable corrections, do not recompute assignment/AP and cannot be added together. Only localization-candidate FNs are analyzed, not all targets. Axis yaw error is modulo pi.'}
    (OUT/'analysis.json').write_text(json.dumps(report,ensure_ascii=False,indent=2))
    text='<h1>车辆定位偏差排查</h1><p>对原226个有重叠候选的FN进一步筛选：预测必须是FP、与真实框互为最大IoU候选，且几何中心相距≤2米。该配对仍是启发式，不能保证是同一车辆。</p>'
    text+=f'<p>接受{len(rows)}对，排除{sum(excluded.values())}对。</p>'
    text+='<table><tr><th>分组</th><th>数量</th><th>中心误差中位数</th><th>尺寸误差中位数（高/宽/长）</th><th>朝向轴误差中位数</th><th>GT点数中位数</th></tr>'
    for r in summary:
        text+=f'<tr><td>{r["group"]}</td><td>{r["pairs"]}</td><td>{r["median_center_error_m"]:.3f}m</td><td>{r["median_height_abs_error_m"]:.3f}/{r["median_width_abs_error_m"]:.3f}/{r["median_length_abs_error_m"]:.3f}m</td><td>{r["median_yaw_axis_error_deg"]:.2f}°</td><td>{r["median_gt_lidar_points"]:.1f}</td></tr>'
    text+='</table><h2>使用真实标注替换单个框分量的诊断</h2><p>每次仅把中心、尺寸或朝向中的一项替换成GT，其余保留预测值。下面是替换后IoU&gt;0.7的候选数。替换使用了答案，不能部署，不是精度提升；未重做全局匹配，三项结果不能相加。</p><table><tr><th>分组</th><th>候选数</th><th>仅修正中心</th><th>仅修正尺寸</th><th>仅修正朝向</th></tr>'
    for r in summary:text+=f'<tr><td>{r["group"]}</td><td>{r["pairs"]}</td><td>{r["oracle_center_rescued"]}</td><td>{r["oracle_size_rescued"]}</td><td>{r["oracle_yaw_rescued"]}</td></tr>'
    text+='</table><p>相机z轴深度≥40米为远处分组；GT点数为原点云落在GT框内的点数，不含相机FOV裁剪、体素截断等后续处理。朝向轴误差按180°等价计算，不能说明车头朝向分类正确。逐对详情见paired_localization_errors.csv；当前权重与AP均未改变。</p>'
    (OUT/'index.html').write_text('<!doctype html><html lang="zh"><meta charset="utf-8"><title>定位误差排查</title><style>body{max-width:1150px;margin:30px auto;padding:15px;font:16px/1.7 sans-serif}table{border-collapse:collapse}td,th{padding:8px;border:1px solid #bbb}</style>'+text+'</html>')
    print(json.dumps(report,ensure_ascii=False,indent=2))


if __name__=='__main__':main()
