#!/usr/bin/env python3
"""Count annotated road-symbol subtype instances without writing into source."""
import argparse,collections,json
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1]
SRC=Path('/media/robosense/geely_data_0/0826_EM4_EMX/2026-08-26-17-24-44')
OUT=ROOT/'outputs/company_lane_test/audit/road_symbol_subtypes.json'
def main():
 p=argparse.ArgumentParser();p.add_argument('--source',type=Path,default=SRC);p.add_argument('--output',type=Path,default=OUT);p.add_argument('--execute',action='store_true');a=p.parse_args();src=a.source.resolve();out=a.output.resolve();files=sorted((src/'result/bev/labeler_output/frame_labels').glob('frame_*.json'))
 if src==out or src in out.parents:raise SystemExit('output must be outside source tree')
 if out.exists():raise SystemExit('refuse overwrite')
 print('[check]',len(files),'frames; read-only source')
 if not a.execute:return
 counts=collections.Counter();visible=collections.Counter();frames=collections.Counter()
 for i,f in enumerate(files):
  o=json.loads(f.read_bytes())
  for e in o['road_elements'].values():
   if e.get('class_name')!='surface_symbol':continue
   subtype=str(e.get('sub_type','unknown'));counts[subtype]+=1;frames[subtype]+=1
   v=e.get('visibility',{}).get('vertex',{}).get('per_camera',{}).get('CAM_FRONT',{})
   if any(m and inn for m,inn in zip(v.get('mask',[]),v.get('in_image_mask',[]))):visible[subtype]+=1
  if (i+1)%500==0:print(f'[count] {i+1}/{len(files)}',flush=True)
 result={'status':'complete_read_only','source':str(src),'frames':len(files),'per_frame_instances_by_subtype':dict(counts),'elements_with_visible_vertex_by_subtype':dict(visible),
 'project_mapping_reference':'Song/docs/road_markings/dataset_candidates.md: surface symbol IDs 1-16 directional-arrow combinations, 17-20 other markings. Confirm against company annotation schema before final training-label conversion.',
 'candidate_turn_arrow_subtypes':['1','2','3','4','5','6','7','8','9','10','11','12','13','14','15','16'],
 'single_class_mapping_candidate':{'turn_arrow':'sub_type 1-16','ignore_other_surface_symbol_subtypes':'17-20'},
 'limitation':'Counts are per-frame projected instances, not unique physical arrows; one mapped arrow repeats across adjacent frames.'}
 out.write_text(json.dumps(result,ensure_ascii=False,indent=2)+'\n');print(json.dumps(result,ensure_ascii=False,indent=2))
if __name__=='__main__':main()
