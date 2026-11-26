#!/usr/bin/env python3
"""Trace original KITTI assignments and stratify saved validation errors on CPU."""
import ast
from collections import Counter, defaultdict
import csv
import html
import json
from pathlib import Path
import cv2
import numpy as np
import analyze_vehicle_results as analysis
import visualize_predictions as vis

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / 'outputs/vehicle_errors'
SCORE = .3


def traced_matcher():
    """Add observational hooks to the original TP/FP/FN increments only."""
    path = ROOT / 'external/OpenPCDet/pcdet/datasets/kitti/kitti_object_eval_python/eval.py'
    tree = ast.parse(path.read_text())
    node = next(n for n in tree.body if isinstance(n, ast.FunctionDef) and n.name == 'compute_statistics_jit')
    node.decorator_list = []
    class Trace(ast.NodeTransformer):
        def visit_AugAssign(self, n):
            if isinstance(n.target, ast.Name) and n.target.id in {'tp', 'fp', 'fn'} and isinstance(n.op, ast.Add):
                kind = n.target.id
                pair = {'tp': "('TP', i, det_idx)", 'fn': "('FN', i, -1)", 'fp': "('FP', -1, i)"}[kind]
                return [n, ast.parse(f'trace.append({pair})').body[0]]
            return n
    node = Trace().visit(node)
    ast.fix_missing_locations(node)
    ctx = {'np': np, 'trace': []}
    exec(compile(ast.Module(body=[node], type_ignores=[]), str(path), 'exec'), ctx)
    return ctx


def reason(i, overlap, dt, ignored_det):
    candidates = np.array(ignored_det) == 0
    high = candidates & (dt['score'] >= SCORE)
    low = candidates & (dt['score'] < SCORE)
    best = float(overlap[high, i].max()) if high.any() else 0.
    if best > .7:
        category = 'assignment_contention'
    elif best > .1:
        category = 'localization_candidate'
    elif low.any() and overlap[low, i].max() > .7:
        category = 'below_display_threshold'
    else:
        category = 'no_close_valid_prediction'
    return category, best


def write_csv(path, rows):
    with path.open('w', newline='', encoding='utf-8-sig') as f:
        w = csv.DictWriter(f, fieldnames=rows[0].keys()); w.writeheader(); w.writerows(rows)


def draw_case(sample, gt, dt, trace, data):
    image = cv2.imread(str(data / 'image_2' / f'{sample}.png'))
    calib = vis.module.Calibration(str(data / 'calib' / f'{sample}.txt'))
    gt_status = {i: status for status, i, j in trace if i >= 0}
    dt_status = {j: status for status, i, j in trace if j >= 0}
    colors = {'TP': (70,220,70), 'FN': (70,70,255), 'FP': (30,150,255), 'ignored': (150,150,150)}
    panels = []
    for annotation, statuses, is_pred in [(gt, gt_status, False), (dt, dt_status, True)]:
        panel = image.copy()
        for index, box in enumerate(annotation['boxes']):
            if annotation['name'][index] != 'Car': continue
            if is_pred and annotation['score'][index] < SCORE: continue
            h,w,l,x,y,z,ry = box
            if min(h,w,l) <= 0: continue
            status = statuses.get(index, 'ignored')
            b = {'h':h,'w':w,'l':l,'center':np.array([x,y,z]),'ry':ry,'score':float(annotation['score'][index])}
            vis.projection(panel, b, calib, colors[status])
            uv, _ = calib.rect_to_img(np.array([[x,y,z]]))
            if np.isfinite(uv).all() and z > 0:
                px,py = np.rint(uv[0]).astype(int)
                if 0 <= px < panel.shape[1] and 0 <= py < panel.shape[0]:
                    text = f'{status} #{index}' + (f' {b["score"]:.2f}' if is_pred else '')
                    cv2.putText(panel,text,(px,max(py,16)),cv2.FONT_HERSHEY_SIMPLEX,.48,colors[status],1,cv2.LINE_AA)
        banner = np.full((40,image.shape[1],3),25,np.uint8)
        title = f'{sample} | '+('Predictions' if is_pred else 'Ground truth')+' | TP green, FN red, FP orange, ignored gray'
        cv2.putText(banner,title,(10,26),cv2.FONT_HERSHEY_SIMPLEX,.5,(240,240,240),1,cv2.LINE_AA)
        panels.extend([banner,panel])
    path = OUT / f'{sample}_errors.jpg'
    if not cv2.imwrite(str(path), np.vstack(panels)):
        raise OSError(path)
    return path.name


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    base = ROOT / 'data/processed/kitti_format'
    data = base / 'training'
    pred = analysis.RUN / 'eval/epoch_80/val/val/final_result/data'
    matcher = traced_matcher(); clean = analysis.functions()['clean_data']
    groups = defaultdict(Counter); objects = []; predictions = []; frames = []; totals = Counter(); reasons = Counter(); fp_reasons = Counter()
    for sample in (base / 'ImageSets/val.txt').read_text().split():
        gt = analysis.annotation(data / 'label_2' / f'{sample}.txt')
        dt = analysis.annotation(pred / f'{sample}.txt', True)
        overlap = analysis.overlaps(dt, gt)
        valid, ig, idt, dc = clean(gt, dt, 0, 1)
        matcher['trace'].clear()
        result = matcher['compute_statistics_jit'](overlap, np.column_stack([gt['bbox'],gt['alpha']]),
                  np.column_stack([dt['bbox'],dt['alpha'],dt['score']]), np.array(ig), np.array(idt),
                  np.array(dc).reshape(-1,4), 2, .7, SCORE, True, False)
        trace = list(matcher['trace']); counts = Counter(s for s,i,j in trace)
        assert (counts['TP'],counts['FP'],counts['FN']) == result[:3]
        totals.update(counts)
        frames.append({'sample':sample, **{s: counts[s] for s in ['TP','FP','FN']}})
        for status,i,j in trace:
            if status == 'FP':
                car_indices = np.flatnonzero(gt['name'] == 'Car')
                if len(car_indices):
                    nearest = int(car_indices[np.argmax(overlap[j,car_indices])])
                    best_gt = float(overlap[j,nearest])
                else:
                    nearest, best_gt = -1, 0.
                category = ('high_overlap_unmatched' if best_gt > .7 else
                            'overlapping_car_candidate' if best_gt > .1 else 'no_close_car_label')
                fp_reasons.update([category])
                predictions.append({'sample':sample,'prediction_index':j,'score':float(dt['score'][j]),
                    'best_car_gt_index':nearest,'best_car_gt_iou':best_gt,'diagnostic':category})
            if i >= 0:
                depth = float(gt['boxes'][i,5])
                distance = '<20m' if depth < 20 else ('20-40m' if depth < 40 else '>=40m')
                occ = f'occlusion={int(gt["occluded"][i])}'
                groups[('camera_depth',distance)].update([status]);groups[('occlusion',occ)].update([status])
                category,best = reason(i,overlap,dt,idt) if status == 'FN' else ('matched',float(overlap[j,i]))
                if status == 'FN': reasons.update([category])
                objects.append({'sample':sample,'status':status,'gt_index':i,'prediction_index':j,
                    'camera_depth_m':depth,'occlusion':int(gt['occluded'][i]),'truncation':float(gt['truncated'][i]),
                    'best_valid_high_score_iou':best,'diagnostic':category})
        if len(frames)%300 == 0: print('Analyzed',len(frames),flush=True)
    # Match the earlier independently generated aggregate diagnostic results.
    old = ROOT / 'outputs/vehicle_analysis/fixed_threshold_metrics.csv'
    if old.is_file():
        with old.open(encoding='utf-8-sig') as f:
            row = next(r for r in csv.DictReader(f) if r['difficulty']=='Moderate' and float(r['score_threshold'])==SCORE)
        assert [totals[s] for s in ['TP','FP','FN']] == [int(row[s.lower()]) for s in ['TP','FP','FN']]
    summary = []
    for (kind,label),counts in groups.items():
        tp,fn = counts['TP'],counts['FN']
        summary.append({'group':kind,'bin':label,'tp':tp,'fn':fn,'recall':tp/(tp+fn) if tp+fn else 0})
    write_csv(OUT/'gt_error_details.csv', objects);write_csv(OUT/'grouped_recall.csv',summary);write_csv(OUT/'frame_errors.csv',frames)
    write_csv(OUT/'unmatched_prediction_details.csv', predictions)
    selected = sorted(frames,key=lambda r:(-r['FN'],r['sample']))[:3]
    cases = []
    for row in selected:
        sample = row['sample'];gt=analysis.annotation(data/'label_2'/f'{sample}.txt');dt=analysis.annotation(pred/f'{sample}.txt',True)
        overlap=analysis.overlaps(dt,gt);_,ig,idt,dc=clean(gt,dt,0,1);matcher['trace'].clear()
        matcher['compute_statistics_jit'](overlap,np.column_stack([gt['bbox'],gt['alpha']]),np.column_stack([dt['bbox'],dt['alpha'],dt['score']]),np.array(ig),np.array(idt),np.array(dc).reshape(-1,4),2,.7,SCORE,True,False)
        cases.append({**row,'image':draw_case(sample,gt,dt,list(matcher['trace']),data)})
    report={'score_threshold':SCORE,'difficulty':'Moderate','iou_threshold':.7,'totals':dict(totals),'fn_diagnostics':dict(reasons),'fp_diagnostics':dict(fp_reasons),'groups':summary,'cases':cases,
        'limitations':'Diagnostic categories are geometric hints, not proven causes. FP/FN at strict IoU may reflect localization errors. Recall denominator excludes KITTI-ignored assignments. Depth is camera z, not radial range. CPU overlap may differ near threshold.'}
    (OUT/'analysis.json').write_text(json.dumps(report,ensure_ascii=False,indent=2))
    titles={'assignment_contention':'有高重叠候选，但匹配分配冲突','localization_candidate':'有重叠候选，可能存在定位偏差','below_display_threshold':'有合格重叠低分框，但未达到显示阈值','no_close_valid_prediction':'没有IoU>0.1的有效高分候选'}
    body='<h1>汽车检测逐目标误差分析</h1><p>Moderate；score≥0.3；3D IoU&gt;0.7。使用原KITTI匹配函数插入记录钩子，不改变匹配逻辑；计数与已有统计一致。</p>'
    body+=f'<p>TP={totals["TP"]}，FP={totals["FP"]}，FN={totals["FN"]}。</p><h2>漏检诊断线索</h2><ul>'
    for key,count in reasons.items(): body+=f'<li>{titles[key]}：{count}</li>'
    body+='</ul><p>这些类别是排查线索，不能直接认定为误差原因。定位偏差也可能同时计为FP和FN。</p><h2>未匹配预测</h2><ul>'
    fp_titles={'high_overlap_unmatched':'与Car标签IoU>0.7，仍未被计为TP（需核查分配/忽略规则）','overlapping_car_candidate':'与某Car标签有0.1以上重叠，但未达到0.7','no_close_car_label':'与所有Car标签的IoU均不超过0.1'}
    for key,count in fp_reasons.items():body+=f'<li>{html.escape(fp_titles[key])}：{count}</li>'
    body+='</ul><p>最近Car标签包含难度忽略目标。无接近Car标签不等于“不是车辆”，可能涉及其他车型、标注范围或较大定位误差。</p><h2>真实目标分组召回</h2><table><tr><th>分组</th><th>区间</th><th>TP</th><th>FN</th><th>召回率</th></tr>'
    for r in summary: body+=f'<tr><td>{r["group"]}</td><td>{html.escape(r["bin"])}</td><td>{r["tp"]}</td><td>{r["fn"]}</td><td>{r["recall"]:.2%}</td></tr>'
    body+='</table><p>camera_depth为相机z轴深度，非径向距离；occlusion=0无遮挡、1部分遮挡。仅针对符合Moderate条件并计入TP/FN的目标，不是各距离AP，也不反映场景频率之外的独立因果作用。</p><h2>漏检较多的案例</h2><p>按FN排序筛选，非随机样本。红色FN、绿色TP、橙色FP、灰色为未计入上述类别的目标或预测；FP不一定代表非车辆。</p>'
    for r in cases:body+=f'<h3>{r["sample"]}：TP={r["TP"]} FP={r["FP"]} FN={r["FN"]}</h3><img src="{r["image"]}">'
    body+='<p>逐目标详情见gt_error_details.csv，分组统计见grouped_recall.csv。本分析读取已保存预测，未修改模型、未重新训练，不构成新的AP成绩。</p>'
    (OUT/'index.html').write_text('<!doctype html><html lang="zh"><meta charset="utf-8"><title>车辆误差分析</title><style>body{max-width:1250px;margin:30px auto;padding:0 15px;font:16px/1.7 sans-serif}table{border-collapse:collapse}td,th{padding:8px;border:1px solid #ccc}img{width:100%}</style>'+body+'</html>')
    print(json.dumps(report,ensure_ascii=False,indent=2))


if __name__ == '__main__':main()
