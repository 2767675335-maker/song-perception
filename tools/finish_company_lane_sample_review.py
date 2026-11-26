#!/usr/bin/env python3
"""Record visually inspected sparse sample annotations, using Song copies only."""
import copy
import hashlib
import importlib.util
import json
from pathlib import Path

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
BUNDLE = ROOT/'outputs/company_lane_test/manual_review'
OUT = ROOT/'outputs/company_lane_test/sample_review_v3'

# Human-readable visual picks in a 960x540 view; scale exactly 2 to native pixels.
# Every separate line is a visible fragment; gaps are not filled as paint.
LANES = {
 '000000': [[[307,473],[320,458]],[[389,373],[403,356]],[[426,333],[433,326]],[[442,315],[448,311]],[[713,437],[745,455]],[[590,352],[610,366]],[[549,325],[557,329]],[[530,312],[534,314]],[[737,338],[778,349]],[[869,372],[912,382]]],
 '000428': [[[289,477],[340,418],[383,368],[412,334]],[[559,335],[601,365],[661,410],[726,457]]],
 '000856': [[[289,477],[340,418],[383,368],[412,334]],[[559,335],[601,365],[661,410],[726,457]]],
 '001284': [[[289,477],[340,418],[383,368],[412,334]],[[559,335],[601,365],[661,410],[726,457]]],
 '001713': [[[289,477],[340,418],[383,368],[412,334]],[[559,335],[601,365],[661,410],[726,457]]],
 '001779': [[[289,477],[340,418],[383,368],[412,334]],[[559,335],[601,365],[661,410],[726,457]]],
 '002141': [[[405,340],[416,321]],[[432,304],[437,298]],[[268,339],[316,320]],[[367,306],[379,301]],[[1,431],[17,426]]],
 '002549': [[[61,450],[165,393],[269,337]],[[324,414],[364,382],[413,345]],[[505,401],[492,363]],[[483,346],[477,327]],[[473,313],[468,301]]],
 '002550': [[[125,450],[211,401],[298,357]],[[531,440],[503,383]],[[490,349],[478,333]],[[471,320],[464,311]]],
 '002569': [[[100,425],[185,390],[265,355]],[[205,328],[227,320]],[[336,311],[356,305]],[[430,429],[439,381]],[[443,346],[449,337]],[[447,321],[452,315]]],
 '002689': [[[298,477],[343,423],[389,367],[427,320],[446,292]]],
 '002998': [[[446,404],[453,392]],[[472,361],[476,355]],[[488,337],[492,330]],[[498,319],[501,313]]],
}
HOOD = [[0,499],[95,484],[192,490],[270,494],[305,469],[346,454],[430,447],[535,442],[627,444],[702,459],[746,465],[804,447],[869,433],[959,423],[959,539],[0,539]]
# Foreground vehicle occlusion candidates, conservative silhouettes, per view.
CARS = {
 '000000': [[[528,278],[538,274],[556,274],[565,287],[565,301],[534,301]]],
 '000428': [[[432,304],[445,286],[462,278],[520,277],[541,290],[555,320],[554,359],[439,370]]],
 '000856': [[[432,304],[445,286],[462,278],[520,277],[541,290],[555,320],[554,359],[439,370]]],
 '001284': [[[432,304],[445,286],[462,278],[520,277],[541,290],[555,320],[554,359],[439,370]]],
 '001713': [[[432,304],[445,286],[462,278],[520,277],[541,290],[555,320],[554,359],[439,370]]],
 '001779': [[[451,291],[467,277],[496,276],[511,292],[518,322],[451,330]]],
 '002549': [[[228,299],[241,280],[268,279],[294,295],[313,310],[311,333],[230,336]]],
 '002550': [[[225,297],[241,280],[268,280],[294,295],[311,310],[311,331],[231,334]]],
 '002569': [[[150,302],[170,286],[207,285],[239,299],[261,317],[259,341],[155,348]]],
 '002689': [[[113,323],[151,301],[189,305],[216,320],[239,341],[230,365],[150,380],[108,361]]],
}


def native(points):
    return [[x*2,y*2] for x,y in points]


def main():
    if OUT.exists():
        raise SystemExit('Refusing overwrite')
    seed = json.loads((BUNDLE/'seed.json').read_text())
    # Restore the user's actual earlier edited arrows rather than the unedited seed.
    previous = ROOT/'outputs/company_lane_test/review_imports/77fd33db8219/song_lane_review.json'
    user = json.loads(previous.read_text())
    user_car = next(f for f in user['frames'] if f['frame']=='frame_002549.json')
    finished = json.loads((ROOT/'outputs/company_lane_test/assistant_review_frame002907/song_lane_review.json').read_text())
    finished_car = next(f for f in finished['frames'] if f['frame']=='frame_002907.json')
    rows, excluded_records = [], []
    for source in seed['frames']:
        row = {k:copy.deepcopy(source[k]) for k in ('frame','image','image_size','source_frame_sha256','camera_sha256')}
        number = Path(row['frame']).stem.removeprefix('frame_')
        row.update(arrows=[], pending_arrow_count=0, excluded_arrow_count=len(source['arrows']),
                   manual_added_arrow_count=0, manual=[], review_scope='sparse assistant visual draft; not exhaustive labels')
        if number == '002907':
            row = copy.deepcopy(finished_car)
            row['pending_arrow_count'] = 0
            row['excluded_arrow_count'] = 0
            row['manual_added_arrow_count'] = 0
            # The arrow is cut off by the hood: keep it in a separate visible-only record,
            # not a complete directional-arrow training instance.
            row['partial_arrow_observations'] = copy.deepcopy(row['arrows'])
            row['arrows'] = []
            row['excluded_arrow_count'] = len(source['arrows'])
        else:
            row['manual'].append({'kind':'ignore','points':native(HOOD),'annotation_source':'assistant_visual_draft','reason':'conservative hood region; geometry varies across samples'})
            for points in CARS.get(number, []):
                row['manual'].append({'kind':'ignore','points':native(points),'annotation_source':'assistant_visual_draft','reason':'foreground vehicle occlusion candidate'})
            for points in LANES[number]:
                row['manual'].append({'kind':'lane','points':native(points),'annotation_source':'assistant_visual_draft','reason':'clear visible white divider fragment'})
        if number == '002549':
            row['arrows'] = copy.deepcopy(user_car['arrows'])
            row['excluded_arrow_count'] = 0
            for a in row['arrows']:
                a['annotation_source']='user_review_preserved'
        # A clearly visible extra arrow is allowed a new manual ID; never forge map IDs.
        extras = {
            '002550': ('left', [[52,428],[70,433],[180,384],[206,376],[193,357],[158,365],[132,382],[155,374],[164,384]]),
            '002689': ('left', [[76,467],[93,474],[257,393],[292,364],[215,387],[236,390]]),
        }
        if number in extras:
            direction, points = extras[number]
            row['arrows'].append({'element_id':f'manual_assistant_{number}_left','global_element_id':None,
                'source_symbol_type':None,'source_field':'manual_image_review','polygon_uv':native(points),
                'directions':[direction],'direction_targets':[0,1,0,0],'review_status':'accepted',
                'annotation_source':'assistant_visual_draft'})
            row['manual_added_arrow_count']=1
        for a in source['arrows']:
            if not any(b['element_id']==a['element_id'] for b in row['arrows']):
                excluded_records.append({'frame':row['frame'],'element_id':a['element_id'],
                    'reason':'source projection not accepted; incomplete/hood-cut polygon, visual review required',
                    'source_symbol_type':a['source_symbol_type']})
        rows.append(row)
    # Clip hand-picked divider fragments against ignore candidates at native resolution.
    clipped_count = 0
    for row in rows:
        width,height=row['image_size'];mask=np.zeros((height,width),np.uint8)
        for obj in row['manual']:
            if obj['kind']=='ignore':cv2.fillPoly(mask,[np.rint(obj['points']).astype(np.int32)],1)
        safe=[]
        for obj in row['manual']:
            if obj['kind']!='lane':safe.append(obj);continue
            points=np.asarray(obj['points'],float);run=[];runs=[]
            for start,end in zip(points[:-1],points[1:]):
                samples=np.linspace(start,end,max(2,int(np.linalg.norm(end-start))+1))
                for pt in samples:
                    x,y=np.rint(pt).astype(int)
                    if mask[y,x]:
                        if len(run)>=2:runs.append(run)
                        run=[]
                    elif not run or np.linalg.norm(np.asarray(run[-1])-pt)>0.2:run.append(pt.tolist())
            if len(run)>=2:runs.append(run)
            if sum(len(run) for run in runs)==0:clipped_count+=1
            for run in runs:
                if np.linalg.norm(np.asarray(run[-1])-run[0])<4:continue
                safe.append(dict(obj,points=run,ignore_clipped=True))
        row['manual']=safe
    review = {'schema':'song_company_lane_review_v1','purpose':'13-frame sparse annotation workflow pilot; no benchmark or full dataset',
              'direction_order':seed['direction_order'],'background_policy':'unreviewed_pixels_ignore','frames':rows,
              'excluded_source_arrows':excluded_records}
    spec=importlib.util.spec_from_file_location('validator',ROOT/'tools/validate_company_lane_review.py')
    validator=importlib.util.module_from_spec(spec);spec.loader.exec_module(validator)
    report=validator.validate(review,seed,BUNDLE)
    OUT.mkdir(parents=True)
    (OUT/'song_lane_review.json').write_text(json.dumps(review,ensure_ascii=False,indent=2)+'\n')
    report.update(annotation_status='assistant_visual_draft_with_3_user_arrows_preserved',
                  source_access='Song copies only; no company directory reads or writes',
                  split_ready=False,training_started=False,
                  limitation='Sample frames share one trip and many static objects. Native tail truncation excluded. Background and annotation completeness not verified.')
    cards=[]
    for row in rows:
        raw=(BUNDLE/row['image']).read_bytes()
        assert hashlib.sha256(raw).hexdigest()==row['camera_sha256']
        image=cv2.imdecode(np.frombuffer(raw,np.uint8),cv2.IMREAD_COLOR)
        overlay=image.copy()
        for obj in row['manual']:
            if obj['kind']=='ignore':cv2.fillPoly(overlay,[np.array(obj['points'],np.int32)],(30,30,220))
        cv2.addWeighted(overlay,.22,image,.78,0,image)
        for obj in row['manual']:
            cv2.polylines(image,[np.array(obj['points'],np.int32)],obj['kind']=='ignore',
                          (50,50,255) if obj['kind']=='ignore' else (255,220,0),3,cv2.LINE_AA)
        for a in row['arrows']:
            pts=np.rint(a['polygon_uv']).astype(np.int32)
            cv2.polylines(image,[pts],True,(50,240,60),3,cv2.LINE_AA)
        filename=Path(row['frame']).stem+'.jpg'
        assert cv2.imwrite(str(OUT/filename),image)
        card=cv2.resize(image,(640,360));head=np.full((32,640,3),20,np.uint8)
        cv2.putText(head,Path(filename).stem+' | SPARSE ANNOTATION DRAFT',(8,23),cv2.FONT_HERSHEY_SIMPLEX,.48,(255,255,255),1)
        cards.append(np.vstack([head,card]))
    canvas=np.zeros((((len(cards)+2)//3)*392,1920,3),np.uint8)
    for i,card in enumerate(cards):canvas[i//3*392:(i//3+1)*392,i%3*640:(i%3+1)*640]=card
    assert cv2.imwrite(str(OUT/'overview.jpg'),canvas)
    (OUT/'validation.json').write_text(json.dumps(report,ensure_ascii=False,indent=2)+'\n')
    body=''.join(f'<h2>{r["frame"]}</h2><a href="{Path(r["frame"]).stem}.jpg"><img width="960" src="{Path(r["frame"]).stem}.jpg"></a>' for r in rows)
    (OUT/'index.html').write_text('<!doctype html><meta charset="utf-8"><title>13帧标注草案</title><h1>车道线与箭头：13帧稀疏标注草案</h1>'
        '<p>青色：可见白色车道分隔线片段；红色：忽略区域；绿色：方向箭头。保留用户调整的3个箭头，其他是助手视觉草案。'
        '未画区域不代表背景，未画完所有道路元素。车头截断箭头不作为完整箭头标签。</p>'
        '<p><a href="song_lane_review.json" download>下载可导入的JSON</a></p>'+body)
    (OUT/'README.md').write_text('''# 13帧稀疏标注草案

本次只操作Song内图像副本，保留用户早期修改的frame_002549三个箭头，并补画各预览帧清楚可见的白色分隔线片段、车头与部分车辆忽略区域。新画箭头使用独立manual ID，不改写公司标注编号。

这不是完整标注集：只选清楚可见的片段，远处不确定标记、虚线空隙、未审核像素都保持未知/ignore。部分被车头截断的箭头已排除完整箭头监督；frame_002907可见部分另存partial_arrow_observations，不进入arrows。部分遮挡的箭头和车辆区域尚未全部勾画。图像轮廓为视觉草案，不能宣称经过独立人工验收。

格式、方向向量、来源哈希与坐标范围已核验，未训练。不能用这13帧分别随机分成训练验证后声称泛化结果；多个片段包含同一静态箭头或停车场景。全量实验需要更多独立行程、掉头样本，以及可靠负样本区域。公开数据补充方案见docs/road_markings/next_training_plan.md。
''')
    print(json.dumps(report,ensure_ascii=False,indent=2))
    print(OUT/'index.html')


if __name__=='__main__':main()
