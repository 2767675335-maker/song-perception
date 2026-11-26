#!/usr/bin/env python3
"""Audit image-only candidates against sparse known arrows after prediction."""
import hashlib
import html
import json
from pathlib import Path

import cv2
import numpy as np

from arrow_candidate_pipeline import ROOT,run


def box_iou(a,b):
    w=max(0,min(a[2],b[2])-max(a[0],b[0]));h=max(0,min(a[3],b[3])-max(a[1],b[1]))
    overlap=w*h
    total=(a[2]-a[0])*(a[3]-a[1])+(b[2]-b[0])*(b[3]-b[1])-overlap
    return overlap/total if total else 0.


def main():
    out=ROOT/'outputs/road_training/arrow_candidate_audit_v1'
    if out.exists():raise SystemExit('Refusing overwrite')
    dataset=ROOT/'data/processed/company_lane_pilot_v6'
    seg=ROOT/'outputs/road_training/pilot_right_v6/last.pt'
    classifier=ROOT/'outputs/road_training/arrow_crop_diagnosis_v1/last.pt'
    manifest=json.loads((dataset/'manifest.json').read_text())
    out.mkdir(parents=True);rows=[];cards=[]
    for row in manifest['frames']:
        if not row['arrow_instances']:continue
        folder=dataset/row['folder'];image_path=folder/'image.jpg'
        # Only the image and checkpoints enter the pipeline; labels are loaded below.
        predicted=run(image_path,out/row['folder'],seg,classifier)
        instances=cv2.imread(str(folder/'arrow_instances.png'),cv2.IMREAD_UNCHANGED)
        targets=json.loads((folder/'arrow_directions.json').read_text())['instances']
        arrows=[]
        for target in targets:
            ys,xs=np.where(instances==target['instance_id'])
            actual=[int(xs.min()),int(ys.min()),int(xs.max())+1,int(ys.max())+1]
            comparisons=[(box_iou(c['box_native_half_open'],actual),c['id']) for c in predicted['candidates']]
            best=max(comparisons,default=(0.,None))
            arrows.append({'instance_id':target['instance_id'],'directions':target['directions'],
                           'label_box':actual,'highest_candidate_box_iou':best[0],
                           'candidate_id':best[1],'localized_at_iou_0_5':best[0]>=.5})
        record={'frame':row['folder'],'candidate_count':predicted['candidate_count'],'known_arrows':arrows,
                'predictions_generated_without_labels':True,'image_sha256':hashlib.sha256(image_path.read_bytes()).hexdigest()}
        rows.append(record)
        cards.append(f'<h2>{html.escape(row["folder"])}</h2><img src="{row["folder"]}/candidates.jpg"><p>候选{predicted["candidate_count"]}个；已标箭头最佳框IoU：'+', '.join(f'{a["highest_candidate_box_iou"]:.3f}' for a in arrows)+'</p>')
    known=sum(len(r['known_arrows']) for r in rows)
    matched=sum(a['localized_at_iou_0_5'] for r in rows for a in r['known_arrows'])
    report={'schema':'song_sparse_candidate_localization_audit_v1','frames':rows,
            'known_annotated_instances':known,'known_instances_localized_at_box_iou_0_5':matched,
            'threshold':.6,'min_component_area':12,'threshold_calibrated':False,
            'independent_validation':False,'precision':None,'AP':None,
            'scope':'Training-set known-arrow localization diagnostic; labels used only after image-only candidate generation.',
            'limits':['Unknown regions are not verified negatives; unmatched candidates are not automatically false positives.',
                      'Ground-truth boxes are tight mask bounds, candidates include padding.',
                      'This is one fixed candidate setting, not a proof that all proposal methods fail.',
                      'Crop classification fit does not establish image-only localization success.']}
    (out/'report.json').write_text(json.dumps(report,ensure_ascii=False,indent=2)+'\n')
    (out/'index.html').write_text('''<!doctype html><html lang="zh-CN"><meta charset="utf-8"><title>自动箭头候选框检查</title>
<style>body{max-width:1100px;margin:30px auto;font:18px sans-serif;line-height:1.6}img{max-width:100%}</style>
<h1>整图自动候选框＋方向分类：定位诊断</h1><p>推理只输入RGB图像，无真实框、无mask、无人工路面ROI。橙框仅为候选，不是确认的箭头检测。方向分类器没有背景类别，非箭头区域也可能被强制赋予方向。</p>
<p>固定概率阈值0.6、连通区域最小面积12像素。随后单独读取已标箭头核对，检查框IoU，不用真实框修正预测。</p>'''+f'<p><strong>7个已标训练实例中，{matched}个候选框达到IoU≥0.5。</strong>未标区域不当作背景，不能计算完整检测精度或AP。</p>'+''.join(cards)+'''
<p>当前候选常覆盖大块背景，裁剪分类器拟合成功未转化为可用整图检测。下一步应优先准备有完整局部背景的箭头检测训练样本，并训练可拒绝非箭头的定位/检测器；不能用真实框或裁掉误报区域伪装端到端成功。</p>
<a href="report.json">逐实例IoU与限制</a></html>''')
    print(json.dumps({'known_instances':known,'localized_at_iou_0_5':matched,'output':str(out/'index.html')},indent=2))


if __name__=='__main__':main()
