#!/usr/bin/env python3
"""Read-only audit company lane labels; outputs must remain outside source tree."""
import argparse, hashlib, json, os
from collections import Counter
from pathlib import Path
from PIL import Image

DEFAULT_SOURCE=Path('/media/robosense/geely_data_0/0826_EM4_EMX/2026-08-26-17-24-44')
PROJECT=Path(__file__).resolve().parents[1]


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--source',type=Path,default=DEFAULT_SOURCE)
    parser.add_argument('--output',type=Path,default=PROJECT/'outputs/company_lane_test/audit')
    parser.add_argument('--execute',action='store_true')
    args=parser.parse_args();source=args.source.resolve();output=args.output.resolve()
    labels=source/'result/bev/labeler_output/frame_labels'
    frames=sorted(labels.glob('frame_*.json'))
    if not frames:parser.error(f'无逐帧道路元素标注: {labels}')
    if source==output or source in output.parents:parser.error('输出不能写在原始标注目录内')
    if output.exists():parser.error('输出已存在，不覆盖')
    print(f'[check] source={source}; labeled_frames={len(frames)}; output={output}; original remains read-only')
    if not args.execute:return
    class_counts=Counter();line_types=Counter();colors=Counter();valid=Counter();occluded=Counter()
    timestamps=[];frame_stats=[];camera_files=set();sample_rows=[];aggregate=hashlib.sha256();nbytes=0;nonmonotonic=[]
    image_size=None
    for index,path in enumerate(frames):
        before=path.stat();raw=path.read_bytes();after=path.stat()
        if (before.st_size,before.st_mtime_ns)!=(after.st_size,after.st_mtime_ns):raise RuntimeError('源标注文件读取期间变化: '+path.name)
        nbytes+=len(raw);aggregate.update(path.name.encode()+b'\0'+hashlib.sha256(raw).digest())
        frame=json.loads(raw)
        ts=int(frame['timestamp_ns']);timestamps.append(ts)
        if index and ts<=timestamps[-2]:nonmonotonic.append(path.name)
        stats=frame.get('stats',{});frame_stats.append(stats)
        for camera in frame.get('visibility_meta',{}).get('cameras',[]):
            rel=camera.get('data_path')
            if rel:camera_files.add(rel)
        for element in frame['road_elements'].values():
            name=element.get('class_name','unknown');class_counts[name]+=1
            valid[name]+=int(bool(element.get('valid_3d')))
            occluded[name]+=int(bool(element.get('instance_fully_occluded')))
            if name=='divider':
                line_types[str(element.get('line_type_name',element.get('line_type','unknown')))]+=1
                colors[str(element.get('color_name',element.get('color','unknown')))]+=1
            if index in (0,len(frames)//2,len(frames)-1):
                sample_rows.append({'frame':path.name,'timestamp_ns':ts,'class':name,'element_id':element.get('element_id'),
                    'line_type':element.get('line_type'),'line_type_name':element.get('line_type_name'),
                    'color':element.get('color'),'color_name':element.get('color_name'),'valid_3d':element.get('valid_3d'),
                    'fully_occluded':element.get('instance_fully_occluded'),'support_visible_ratio':element.get('support_visible_ratio'),
                    'point_count':len(element.get('ordered_points_3d',[]))})
        if index%250==0 or index+1==len(frames):print(f'[audit] {index+1}/{len(frames)}; annotation bytes {nbytes/1024**3:.2f} GiB',flush=True)
    if nonmonotonic:raise RuntimeError(f'帧时间戳非严格递增: {nonmonotonic[:5]}')
    missing=[rel for rel in camera_files if not (source/rel).is_file()]
    if missing:raise RuntimeError(f'标注引用相机图像缺失: {missing[:5]}')
    for rel in sorted(camera_files)[:min(3,len(camera_files))]:
        with Image.open(source/rel) as image:image.verify();image_size=image.size
    output.mkdir(parents=True)
    report={'status':'complete_read_only_audit','source':str(source),'source_modified':False,
        'frames':len(frames),'frame_id_range':[frames[0].stem,frames[-1].stem],
        'timestamp_ns_range':[timestamps[0],timestamps[-1]],'timestamps_strictly_increasing':True,
        'annotation_files_bytes':nbytes,'annotation_files_aggregate_sha256':aggregate.hexdigest(),
        'frame_schema':'frame_bev_label_visibility_v3_multicam_time_aligned',
        'coordinate_frame':'road-element geometry is per-frame ego; global labels separately use global_3d',
        'road_label_schema':'road_structure_label_3d_refined_divider_merged_v1',
        'classes':dict(class_counts),'valid_3d_by_class':dict(valid),'fully_occluded_by_class':dict(occluded),
        'divider_line_types':dict(line_types),'divider_colors':dict(colors),
        'frame_stats':{'mean_kept_elements':sum(s.get('kept_element_count',0) for s in frame_stats)/len(frame_stats),
            'mean_visible_support':sum(s.get('visible_support_count',0) for s in frame_stats)/len(frame_stats),
            'frames_with_fully_occluded_elements':sum(s.get('fully_occluded_count',0)>0 for s in frame_stats)},
        'camera_images_referenced':len(camera_files),'checked_camera_paths':len(camera_files),
        'sample_camera_image_size':image_size,'sample_label_elements':sample_rows,
        'schema_decision':'Polyline/3D road-element annotations with per-vertex visibility and synchronized camera references; not YOLO bounding boxes. Suitable for a separate lane/polyline or raster-segmentation experiment after class scope and mask-generation policy are fixed.',
        'training_policy':'Keep isolated from vehicle detector classes and splits. Company clip was supplied for testing; do not train/select on it without explicit decision.',
        'limitations':['No broad camera image copy was made.','Source company directory was only read; report is outside source.','Class meaning/color/line-type semantics should be confirmed with annotation owner before model training.']}
    (output/'audit.json').write_text(json.dumps(report,ensure_ascii=False,indent=2)+'\n')
    with (output/'class_summary.csv').open('w') as f:
        f.write('class,elements,valid_3d,fully_occluded\n')
        for c in sorted(class_counts):f.write(f'{c},{class_counts[c]},{valid[c]},{occluded[c]}\n')
    (output/'README.md').write_text('# 公司车道线数据只读审计\n\n原始公司目录仅被读取，未写入或修改。逐帧标签是带时间同步与可见性信息的3D道路元素折线，不是车辆检测框。审计不复制原始影像/点云，未训练模型。类别业务含义与颜色/线型编码需向标注规范负责人确认。\n')
    print(json.dumps({'output':str(output),'frames':len(frames),'annotation_gib':round(nbytes/1024**3,2),'classes':dict(class_counts),'divider_line_types':dict(line_types),'camera_images':len(camera_files)},ensure_ascii=False,indent=2))

if __name__=='__main__':main()
