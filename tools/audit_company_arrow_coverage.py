#!/usr/bin/env python3
"""Count unique and image-visible source arrow candidates; read-only."""
import argparse,collections,json
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1]
def main():
 p=argparse.ArgumentParser();p.add_argument('--source',type=Path,default=Path('/media/robosense/geely_data_0/0826_EM4_EMX/2026-08-26-17-24-44'));p.add_argument('--output',type=Path,default=ROOT/'outputs/company_lane_test/audit/arrow_coverage.json');p.add_argument('--execute',action='store_true');a=p.parse_args();src=a.source.resolve();out=a.output.resolve();files=sorted((src/'result/bev/labeler_output/frame_labels').glob('frame_*.json'))
 if not files:raise SystemExit('no frame labels')
 if src==out or src in out.parents:raise SystemExit('write outside source only')
 if out.exists():raise SystemExit('refuse overwrite')
 print('[check]',len(files),'frames; source read-only')
 if not a.execute:return
 per_frame=collections.Counter();visible_inst=collections.Counter();complete_poly=collections.Counter();unique=collections.defaultdict(set);scene_counts=collections.Counter()
 for i,f in enumerate(files):
  o=json.loads(f.read_bytes())
  for e in o['road_elements'].values():
   if e.get('class_name')!='surface_symbol':continue
   st=str(e.get('sub_type','unknown'))
   if st not in {str(x) for x in range(1,17)}:continue
   per_frame[st]+=1;unique[st].add(str(e.get('global_element_id',e.get('element_id'))))
   v=e.get('visibility',{}).get('vertex',{}).get('per_camera',{}).get('CAM_FRONT',{});mask=v.get('mask',[]);inside=v.get('in_image_mask',[]);uv=v.get('uv',[])
   if any(m and x for m,x in zip(mask,inside)):visible_inst[st]+=1
   if e.get('is_polygon') and len(uv)>=3 and len(uv)==len(mask)==len(inside) and all(mask) and all(inside) and all(point is not None for point in uv):complete_poly[st]+=1
  if (i+1)%500==0:print('[scan]',i+1,'/',len(files),flush=True)
 out.write_text(json.dumps({'status':'read_only_count_complete','frames':len(files),'per_frame_instances_by_subtype':dict(per_frame),'unique_map_elements_by_subtype':{k:len(v) for k,v in unique.items()},'instances_with_any_visible_camera_vertex':dict(visible_inst),'fully_visible_arrow_polygons_for_image_masks':dict(complete_poly),'source_note':'Frame instances repeat the same mapped object; unique count uses global_element_id and is the better scene diversity indicator. Visibility values are available but full polygon rasterization must define ignore masks.','limit':'Mapping subtype 1-16 to directional arrow requires company schema confirmation.'},ensure_ascii=False,indent=2)+'\n')
 print(out.read_text())
if __name__=='__main__':main()
