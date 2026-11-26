#!/usr/bin/env python3
"""Read-only symbol coverage audit with small image previews outside company data."""
import argparse
import collections
import hashlib
import json
from pathlib import Path

import cv2
import numpy as np

from preview_company_arrow_directions import ROOT, visible_polygon


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--source',required=True,type=Path)
    p.add_argument('--output',required=True,type=Path)
    p.add_argument('--execute',action='store_true')
    a=p.parse_args();source=a.source.resolve();out=a.output.resolve()
    allowed=(ROOT/'outputs/company_lane_test').resolve()
    if allowed not in out.parents or source==out or source in out.parents or out.exists():
        p.error('Use a new output under Song/outputs/company_lane_test, outside source')
    labelroot=source/'result/bev/labeler_output'
    files=sorted((labelroot/'frame_labels').glob('frame_*.json'))
    if not files:p.error('No frame labels')
    print(f'[plan] {len(files)} frames; detect u-turn only for IDs 1..15 with bit 8',flush=True)
    if not a.execute:return
    out.mkdir(parents=True)
    map_file=labelroot/'road_structure_label_output_3d_refined_divider_merged.json'
    map_raw=map_file.read_bytes();mapped=json.loads(map_raw)
    map_counts=collections.Counter(str(e.get('sub_type')) for e in mapped['road_elements'].values() if e.get('class_name')=='surface_symbol')
    per_frame=collections.Counter();unique=collections.defaultdict(set);visible=collections.Counter();complete=collections.Counter()
    best={};aggregate=hashlib.sha256();uturn_frames=[];before={}
    for i,path in enumerate(files):
        stat=path.stat();raw=path.read_bytes();after=path.stat()
        if (stat.st_size,stat.st_mtime_ns)!=(after.st_size,after.st_mtime_ns):raise ValueError('Source frame changed during read')
        aggregate.update(path.name.encode()+b'\0'+hashlib.sha256(raw).digest())
        frame=json.loads(raw);found=False
        for e in frame['road_elements'].values():
            if e.get('class_name')!='surface_symbol':continue
            subtype=str(e.get('sub_type'));per_frame[subtype]+=1
            unique[subtype].add(str(e.get('global_element_id',e.get('element_id'))))
            st=e.get('sub_type');directional=isinstance(st,int) and 1<=st<=15
            found|=bool(directional and st&8)
            v=e.get('visibility',{}).get('vertex',{}).get('per_camera',{}).get('CAM_FRONT',{})
            if any(m and j for m,j in zip(v.get('mask',[]),v.get('in_image_mask',[]))):visible[subtype]+=1
            poly=visible_polygon(e)
            if poly is None:continue
            complete[subtype]+=1
            area=abs(cv2.contourArea(poly.astype(np.float32)))
            if directional and (subtype not in best or area>best[subtype][0]):
                best[subtype]=(area,path,e['element_id'],hashlib.sha256(raw).hexdigest())
        if found:uturn_frames.append(path.name)
        if (i+1)%250==0:print(f'[scan] {i+1}/{len(files)}',flush=True)
    uturn_ids=[str(i) for i in range(8,16)]
    examples=[]
    for st,(_,path,element_id,digest) in sorted(best.items(),key=lambda p:int(p[0])):
        raw=path.read_bytes()
        if hashlib.sha256(raw).hexdigest()!=digest:raise ValueError('Source label changed since scan')
        frame=json.loads(raw);e=next(e for e in frame['road_elements'].values() if e.get('element_id')==element_id)
        camera=next(c for c in frame['visibility_meta']['cameras'] if c['channel']=='CAM_FRONT')
        image_path=(source/camera['data_path']).resolve()
        if source not in image_path.parents:raise ValueError('Image path outside source')
        image_raw=image_path.read_bytes();im=cv2.imdecode(np.frombuffer(image_raw,np.uint8),cv2.IMREAD_COLOR)
        if im is None:raise ValueError('Image decode failed')
        pts=np.rint(visible_polygon(e)).astype(np.int32)
        cv2.polylines(im,[pts],True,(60,240,60),3,cv2.LINE_AA)
        text='+'.join(k for k,b in [('straight',1),('left',2),('right',4),('u_turn',8)] if int(st)&b)
        cv2.putText(im,text+f' id={st}',(20,40),cv2.FONT_HERSHEY_SIMPLEX,.85,(60,255,60),2)
        filename=f'{path.stem}_id{st}.jpg'
        assert cv2.imwrite(str(out/filename),im)
        examples.append({'frame':path.name,'subtype':int(st),'directions':text,'element_id':element_id,'image':filename,
                         'source_frame_sha256':digest,'source_image_sha256':hashlib.sha256(image_raw).hexdigest()})
        if hashlib.sha256(image_path.read_bytes()).hexdigest()!=hashlib.sha256(image_raw).hexdigest():raise ValueError('Source image changed')
    report={'status':'complete_read_only_symbol_audit','source':str(source),'frames':len(files),
            'map_symbol_counts':dict(map_counts),'per_frame_symbol_counts':dict(per_frame),
            'unique_map_element_counts_in_frames':{k:len(v) for k,v in unique.items()},
            'visible_vertex_instance_counts':dict(visible),'complete_visible_polygon_instance_counts':dict(complete),
            'uturn_subtypes':uturn_ids,'uturn_frame_instances':sum(per_frame[k] for k in uturn_ids),
            'uturn_unique_elements':sum(len(unique[k]) for k in uturn_ids),'uturn_frames':uturn_frames,
            'source_annotation_aggregate_sha256':aggregate.hexdigest(),'map_annotation_sha256':hashlib.sha256(map_raw).hexdigest(),
            'examples':examples,'training_started':False,
            'limits':'Source IDs 1..15 are direction bit codes; 16 and 19 are special symbols, not u-turn. Repeated frames are not independent objects. Preview polygons are source projections, not corrected training labels.'}
    (out/'report.json').write_text(json.dumps(report,ensure_ascii=False,indent=2)+'\n')
    body=''.join(f'<h2>{e["frame"]} — {e["directions"]} (id {e["subtype"]})</h2><img width="960" src="{e["image"]}">' for e in examples)
    (out/'index.html').write_text('<!doctype html><meta charset="utf-8"><title>新片段方向标注检查</title>'
        f'<h1>新片段方向检查</h1><p>共{len(files)}帧；掉头相关标注跨帧实例{report["uturn_frame_instances"]}，地图元素{report["uturn_unique_elements"]}。以下是源标签投影，不是模型预测或修正标签。</p>'+body)
    print(json.dumps({k:report[k] for k in ['frames','map_symbol_counts','uturn_frame_instances','uturn_unique_elements']},ensure_ascii=False,indent=2))
    print('[output]',out/'index.html')


if __name__=='__main__':main()
