#!/usr/bin/env python3
"""Compare full-image locator predictions before/after hood supervision."""
import hashlib
import json

import torch
from torch.nn import functional as F

from train_arrow_locator import ROOT,ArrowLocator,RoadPilotDataset,decode,make_targets,box_iou


def main():
    torch.set_num_threads(2)
    root=ROOT/'data/processed/company_lane_pilot_v7';dataset=RoadPilotDataset(root)
    out=ROOT/'outputs/road_training/locator_hood_comparison_v3'
    if out.exists():raise SystemExit('Refusing overwrite')
    samples=[dataset[i] for i in range(len(dataset))]
    images=torch.stack([F.interpolate(s['image'][None],size=(180,320),mode='bilinear',align_corners=False)[0] for s in samples])
    review_path=ROOT/'outputs/company_lane_test/hood_center_review_v1/review.json'
    review=json.loads(review_path.read_text())
    by_frame={r['frame']:r for r in review['records']}
    runs=[]
    for name in ['arrow_locator_upper_v2','arrow_locator_hood_v3']:
        path=ROOT/'outputs/road_training'/name/'last.pt'
        state=torch.load(path,weights_only=True,map_location='cpu')
        for rel,digest in state['input_hashes'].items():
            assert hashlib.sha256((root/rel).read_bytes()).hexdigest()==digest
        model=ArrowLocator().eval();model.load_state_dict(state['state_dict']);total=0;matched=0;values=[]
        with torch.no_grad():
            outputs=model(images)
            for i,(sample,row) in enumerate(zip(samples,dataset.frames)):
                _,objects=make_targets(sample);candidates=decode(outputs[i],320,180);total+=len(candidates)
                matched+=sum(max([box_iou(o['box'],c['box']) for c in candidates],default=0.)>=.5 for o in objects)
                record=by_frame[row['folder']]
                assert hashlib.sha256((root/row['folder']/'image.jpg').read_bytes()).hexdigest()==record['image_sha256']
                # Grid rows 43..44 have source footprint y516..540, entirely inside reviewed y510..540.
                values.extend(outputs[i,0,43:45,:].sigmoid().flatten().tolist())
        runs.append({'run':name,'known_training_arrows_localized':matched,'known_training_arrow_instances':7,
                     'full_image_candidate_count':total,'reviewed_hood_center_cells':len(values),
                     'reviewed_hood_mean_probability':sum(values)/len(values),
                     'reviewed_hood_cells_ge_0_5':sum(v>=.5 for v in values)})
    report={'schema':'song_locator_hood_comparison_v1','runs':runs,'same_full_image_inference_settings':True,
            'hood_hidden_at_inference':False,'ground_truth_used_in_forward':False,'independent_validation':False,
            'review_sha256':hashlib.sha256(review_path.read_bytes()).hexdigest(),
            'limits':['Seven instances used during training; not independent accuracy.',
                      'Counts of unverified full-image candidates are not false-positive counts.',
                      'Center supervision is separate from semantic masks; existing semantic ignore is preserved.',
                      'Hood review covers only bottom30 rows, not the entire visible hood.']}
    out.mkdir(parents=True);(out/'report.json').write_text(json.dumps(report,ensure_ascii=False,indent=2)+'\n')
    rows=''.join(f'<tr><td>{r["run"]}</td><td>{r["known_training_arrows_localized"]}/7</td><td>{r["full_image_candidate_count"]}</td><td>{r["reviewed_hood_mean_probability"]:.5f}</td><td>{r["reviewed_hood_cells_ge_0_5"]}</td></tr>' for r in runs)
    frames=[(7,'frame_002549'),(13,'直行＋掉头'),(14,'纯右转')]
    cards=''.join(f'<h2>{label}</h2><p>车头背景训练前</p><img src="../arrow_locator_upper_v2/frame{i}.jpg"><p>训练后</p><img src="../arrow_locator_hood_v3/frame{i}.jpg">' for i,label in frames)
    (out/'index.html').write_text('''<!doctype html><html lang="zh-CN"><meta charset="utf-8"><title>车头背景监督对比</title>
<style>body{max-width:1100px;margin:30px auto;font:18px sans-serif;line-height:1.6}img{max-width:100%}td,th{padding:8px;border:1px solid #aaa}table{border-collapse:collapse}</style>
<h1>车头负样本：单独中心监督后的定位变化</h1><p>逐帧审核底部510至540行的本车车头、玻璃和雨刷。为中心定位器单独标负，不更改原车道/箭头语义ignore。旧数据与正样本保留，推理仍看整图，不裁车头、不用人工框。</p>
<p>在上一版定位器基础上，以0.0001学习率实际完成150次CPU更新。下表用相同图像、相同选峰/NMS设置对照。</p>
<table><tr><th>模型</th><th>训练箭头定位</th><th>15帧候选总数</th><th>已审车头中心平均响应</th><th>响应≥0.5中心数</th></tr>'''+rows+'''</table>
<p><strong>训练7个箭头均保留定位，候选从269降到206；额外框仍然很多。</strong>候选减少不等于独立准确率提高，尚无独立验证，不报告AP或精度。车头审核只覆盖底部30行，其上方车头及其他未标区域仍有误报。</p>'''+cards+'''
<p><a href="report.json">数值与限制</a> · <a href="../../company_lane_test/hood_center_review_v1/index.html">车头审核范围</a> · <a href="../arrow_locator_hood_v3/report.json">150轮训练记录</a> · <a href="../arrow_locator_hood_v3/last.pt">实验权重</a></p>
<p>下一步优先补完整路面箭头标注、困难背景及独立验证，避免仅对这15帧持续拟合。</p></html>''')
    print(json.dumps(runs,indent=2));print(out/'index.html')


if __name__=='__main__':main()
