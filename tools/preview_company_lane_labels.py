#!/usr/bin/env python3
"""Read-only preview of time-aligned company lane polylines projected to front images."""
import argparse
import json
from pathlib import Path

import cv2
import numpy as np

ROOT=Path(__file__).resolve().parents[1]
DEFAULT_SOURCE=Path('/media/robosense/geely_data_0/0826_EM4_EMX/2026-08-26-17-24-44')


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--source',type=Path,default=DEFAULT_SOURCE)
    parser.add_argument('--output',type=Path,default=ROOT/'outputs/company_lane_test/preview')
    parser.add_argument('--count',type=int,default=12)
    parser.add_argument('--execute',action='store_true')
    args=parser.parse_args();source=args.source.resolve();out=args.output.resolve()
    frames=sorted((source/'result/bev/labeler_output/frame_labels').glob('frame_*.json'))
    if not frames or args.count<1:parser.error('无标注帧或count无效')
    if source==out or source in out.parents:parser.error('输出必须位于源数据目录外')
    if out.exists():parser.error('输出已存在，不覆盖')
    if not args.execute:
        print(f'[check] source frames={len(frames)}, preview count={min(args.count,len(frames))}; writes nothing')
        return
    out.mkdir(parents=True)
    indexes=np.linspace(0,len(frames)-1,min(args.count,len(frames)),dtype=int)
    cards=[];records=[]
    for idx in indexes:
        path=frames[int(idx)];label=json.loads(path.read_text())
        cameras=label.get('visibility_meta',{}).get('cameras',[])
        camera=next((x for x in cameras if x.get('channel')=='CAM_FRONT'),None)
        if camera is None:raise ValueError(f'no front-camera record: {path.name}')
        image_path=source/camera['data_path']
        image=cv2.imread(str(image_path))
        if image is None:raise ValueError(f'cannot decode image: {image_path}')
        divider_count=boundary_count=segments=arrow_count=visible_arrows=0
        for element in label['road_elements'].values():
            cls=element.get('class_name')
            if cls=='surface_symbol' and str(element.get('sub_type','')).isdigit() and 1<=int(element['sub_type'])<=16:
                arrow_count+=1
                vertex=element.get('visibility',{}).get('vertex',{}).get('per_camera',{}).get('CAM_FRONT',{})
                uv=vertex.get('uv',[]);mask=vertex.get('mask',[]);inside=vertex.get('in_image_mask',[])
                if (element.get('is_polygon') and len(uv)>=3 and len(uv)==len(mask)==len(inside)
                        and all(mask) and all(inside) and all(pt is not None and len(pt)==2 and np.isfinite(pt).all() for pt in uv)):
                    polygon=np.rint(np.asarray(uv)).astype(np.int32)
                    overlay=image.copy();cv2.fillPoly(overlay,[polygon],(30,220,80));cv2.addWeighted(overlay,.28,image,.72,0,image)
                    cv2.polylines(image,[polygon],True,(30,220,80),3,cv2.LINE_AA)
                    visible_arrows+=1
                continue
            if cls not in ('divider','boundary'):continue
            vis=element.get('visibility',{}).get('support',{}).get('per_camera',{}).get('CAM_FRONT',{})
            points=vis.get('uv',[]);mask=vis.get('mask',[]);inside=vis.get('in_image_mask',[])
            if len(points)!=len(mask):continue
            if cls=='divider':divider_count+=1;color=(30,60,255)
            else:boundary_count+=1;color=(255,120,20)
            for i in range(len(points)-1):
                if not (mask[i] and mask[i+1]):continue
                if inside and not (inside[i] and inside[i+1]):continue
                a,b=points[i],points[i+1]
                if a is None or b is None or len(a)!=2 or len(b)!=2:continue
                arr=np.asarray([a,b],dtype=float)
                if not np.isfinite(arr).all():continue
                cv2.line(image,tuple(np.rint(arr[0]).astype(int)),tuple(np.rint(arr[1]).astype(int)),color,4,cv2.LINE_AA)
                segments+=1
        small=cv2.resize(image,(640,360),interpolation=cv2.INTER_AREA)
        header=np.full((38,640,3),22,dtype=np.uint8)
        text=f"{path.stem} | lane candidates {divider_count} | boundaries {boundary_count} | arrows {visible_arrows}/{arrow_count} | visible line segments {segments}"
        cv2.putText(header,text,(8,25),cv2.FONT_HERSHEY_SIMPLEX,.48,(240,240,240),1,cv2.LINE_AA)
        cards.append(np.vstack([header,small]))
        records.append({'frame':path.name,'timestamp_ns':label['timestamp_ns'],'camera_timestamp_ns':camera.get('camera_timestamp_ns'),
            'camera_image':camera['data_path'],'image_size':camera.get('camera_image_size'),
            'divider_elements':divider_count,'boundary_elements':boundary_count,'arrow_elements':arrow_count,'fully_visible_arrow_polygons':visible_arrows,'projected_visible_segments':segments,
            'divider_line_types':sorted({str(e.get('line_type_name',e.get('line_type'))) for e in label['road_elements'].values() if e.get('class_name')=='divider'})})
    cols=3;rows=(len(cards)+cols-1)//cols;canvas=np.full((rows*398,cols*640,3),16,dtype=np.uint8)
    for i,card in enumerate(cards):canvas[(i//cols)*398:(i//cols+1)*398,(i%cols)*640:(i%cols+1)*640]=card
    preview=out/'lane_label_preview.jpg'
    if not cv2.imwrite(str(preview),canvas):raise RuntimeError('failed to save preview')
    (out/'samples.json').write_text(json.dumps({'status':'read_only_visualization','source':str(source),'frames':records,
        'colors':{'red':'divider candidate','orange':'road boundary'},'projection':'uses already synchronized per-frame label uv and visible mask; no custom calibration estimate'},ensure_ascii=False,indent=2)+'\n')
    (out/'README.md').write_text('# 公司车道标注投影预览\n\n从原始只读目录均匀抽取并读取标注与同步前视相机图像。红色是 divider 候选、橙色是 boundary。只连接相邻且可见的投影支撑点。预览用于检查坐标对齐，不表示类别语义已确认，也不是模型预测或模型精度。\n')
    print('[preview]',preview)


if __name__=='__main__':main()
