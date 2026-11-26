#!/usr/bin/env python3
"""Compare rejection gates on the same cached image-only proposals."""
import html
import json
from pathlib import Path

from diagnose_arrow_crops import ROOT
from check_arrow_candidates import box_iou


def main():
    out=ROOT/'outputs/road_training/arrow_rejection_comparison_v2'
    if out.exists():raise SystemExit('Refusing overwrite')
    base=ROOT/'outputs/road_training'
    audit=json.loads((base/'arrow_candidate_audit_v1/report.json').read_text())
    names=['arrow_rejection_v1','arrow_rejection_context_v2'];reports=[]
    for name in names:
        source=json.loads((base/name/'report.json').read_text())
        by_frame={r['frame']:r for r in source['candidate_results']}
        annotations=[]
        for frame in audit['frames']:
            predicted=by_frame[frame['frame']]['candidates']
            cached=json.loads((base/'arrow_candidate_audit_v1'/frame['frame']/'report.json').read_text())
            assert [(c['id'],c['box']) for c in predicted]==[(c['id'],c['box_native_half_open']) for c in cached['candidates']]
            for target in frame['known_arrows']:
                kept=[c for c in predicted if c['passed_uncalibrated_gate']]
                best=max([box_iou(c['box'],target['label_box']) for c in kept],default=0.)
                annotations.append({'frame':frame['frame'],'instance_id':target['instance_id'],
                                    'localized_after_gate':best>=.5,'highest_kept_box_iou':best})
        reports.append({'run':name,'positive_crop_count':source['training_positive_crops'],
                        'base_labelled_instances':7,'negative_crop_count':source['training_explicit_negative_crops'],
                        'candidate_count':sum(r['total'] for r in source['candidate_results']),
                        'candidates_kept':sum(r['kept'] for r in source['candidate_results']),
                        'known_instances_localized_after_gate':sum(r['localized_after_gate'] for r in annotations),
                        'known_instances':annotations})
    # Input data and candidate settings are unchanged between these two runs.
    import torch
    a=torch.load(base/names[0]/'last.pt',weights_only=True,map_location='cpu')
    b=torch.load(base/names[1]/'last.pt',weights_only=True,map_location='cpu')
    assert a['input_hashes']==b['input_hashes']
    report={'schema':'song_rejection_comparison_v1','same_inputs':True,'same_cached_candidate_boxes':True,
            'presence_gate_threshold':.5,'threshold_calibrated':False,'known_annotated_arrows':7,
            'candidate_localized_before_any_gate':2,'runs':reports,'independent_validation':False,
            'conclusion':'Context augmentation restores both existing localized proposals, while keeping more unverified candidates. No new arrow localization demonstrated.',
            'limits':['49 augmented positives still come from the same seven annotated instances.',
                      'Cannot compute precision or AP with unknown unlabelled regions.',
                      'Does not establish rejection quality on new scenes; not promoted as a final detector.']}
    out.mkdir(parents=True)
    (out/'report.json').write_text(json.dumps(report,ensure_ascii=False,indent=2)+'\n')
    rows=''.join(f'<tr><td>{html.escape(r["run"])}</td><td>{r["positive_crop_count"]}</td><td>{r["candidates_kept"]}/{r["candidate_count"]}</td><td>{r["known_instances_localized_after_gate"]}/7</td></tr>' for r in reports)
    cards=[]
    for frame in audit['frames']:
        folder=frame['frame']
        cards.append(f'<h2>{folder}</h2><p>旧拒识</p><img src="../{names[0]}/{folder}.jpg"><p>裁剪上下文增强后</p><img src="../{names[1]}/{folder}.jpg">')
    (out/'index.html').write_text('''<!doctype html><html lang="zh-CN"><meta charset="utf-8"><title>裁剪上下文增强对照</title>
<style>body{max-width:1100px;margin:30px auto;font:18px sans-serif;line-height:1.6}img{max-width:100%}td,th{border:1px solid #aaa;padding:8px}table{border-collapse:collapse}</style>
<h1>修复真实候选被误拒：上下文增强检查</h1><p>已有7个箭头扩出49个不同范围的RGB训练裁剪；改变周围留白、轻微偏心，完整箭头始终在框内。不翻转、不旋转，不改变方向标签。背景仍只有72个全像素显式负样本。实际完成200次CPU更新。</p>
<p>两版使用相同数据和相同29个整图自动候选，门限固定0.5，不通过调低阈值恢复真箭头。</p>
<table><tr><th>实验</th><th>正裁剪数</th><th>候选保留</th><th>已标箭头框IoU≥0.5</th></tr>'''+rows+'''</table>
<p><strong>已恢复保留原来两个定位到的箭头，但没有增加定位到的新箭头。</strong>候选保留更多，意味着有可能增加误报，未标区域不能直接判负，因此不能计算完整精度。49个增强裁剪并不是49个独立箭头或场景。</p>
<p>以下灰框拒绝、橙框保留；保留不等于确认正确检测。这些是参与开发的训练画面，没有独立验证。</p>'''+''.join(cards)+'''
<p>下一步应优先扩充完整局部检测标注、匹配实际候选的已审背景，并改进定位器。当前拒识实验作为诊断保留，不宣布为最终模型。</p><a href="report.json">逐箭头对照与限制</a></html>''')
    print(json.dumps(reports,ensure_ascii=False,indent=2))
    print(out/'index.html')


if __name__=='__main__':main()
