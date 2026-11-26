#!/usr/bin/env python3
"""Copy fixed-index front frames read-only, freezing the tested model first."""
import hashlib
import json
from pathlib import Path

import cv2
import numpy as np

ROOT=Path(__file__).resolve().parents[1]
SOURCE=Path('/media/robosense/geely_data_0/0826_EM4_EMX/2026-08-26-16-13-35')


def main():
    out=ROOT/'outputs/road_training/untrained_clip_check_v1'
    if out.exists():raise SystemExit('Refusing overwrite')
    checkpoint=ROOT/'outputs/road_training/arrow_locator_hood_v3/last.pt'
    frozen=checkpoint.read_bytes()
    labels=SOURCE/'result/bev/labeler_output/frame_labels'
    if not labels.is_dir():raise SystemExit('Source labels unavailable')
    out.mkdir(parents=True);(out/'images').mkdir();(out/'frozen_locator.pt').write_bytes(frozen)
    rows=[];tiles=[]
    # Fixed frame indices chosen before inspecting images or model outputs.
    for number in [400,900,1400,1900,2400,2800]:
        frame_path=labels/f'frame_{number:06}.json'
        frame_raw=frame_path.read_bytes();frame=json.loads(frame_raw)
        camera=next(c for c in frame['visibility_meta']['cameras'] if c['channel']=='CAM_FRONT')
        image_path=(SOURCE/camera['data_path']).resolve()
        if SOURCE not in image_path.parents:raise ValueError('Image path escapes clip')
        raw=image_path.read_bytes();im=cv2.imdecode(np.frombuffer(raw,np.uint8),cv2.IMREAD_COLOR)
        if im is None:raise ValueError('Image decoding failed')
        name=f'frame_{number:06}'
        (out/'images'/f'{name}.jpeg').write_bytes(raw)
        assert cv2.imwrite(str(out/'images'/f'{name}_960.jpg'),cv2.resize(im,(960,540),interpolation=cv2.INTER_AREA))
        tile=cv2.resize(im,(640,360));cv2.putText(tile,str(number),(10,25),0,.8,(0,255,0),2);tiles.append(tile)
        if frame_path.read_bytes()!=frame_raw or image_path.read_bytes()!=raw:
            raise ValueError('Source changed while copying')
        rows.append({'frame':name,'clip':SOURCE.name,'camera':'CAM_FRONT',
                     'raw_image':f'images/{name}.jpeg','view_image':f'images/{name}_960.jpg',
                     'source_label_path':str(frame_path),'source_image_path':str(image_path),
                     'source_label_sha256':hashlib.sha256(frame_raw).hexdigest(),
                     'source_image_sha256':hashlib.sha256(raw).hexdigest(),
                     'view_image_sha256':hashlib.sha256((out/'images'/f'{name}_960.jpg').read_bytes()).hexdigest()})
    manifest={'schema':'song_untrained_clip_check_v1','checkpoint':'frozen_locator.pt',
              'checkpoint_sha256':hashlib.sha256(frozen).hexdigest(),
              'training_run':'arrow_locator_hood_v3; all ancestors used the same 15-frame pilot',
              'selection':'Fixed frame indices 400,900,1400,1900,2400,2800; before viewing predictions.',
              'clip_in_training_dataset':False,'frames_used_for_parameter_updates':False,
              'independent_geographic_sites_confirmed':False,
              'purpose':'Untrained-clip diagnostic, not an independent final benchmark.',
              'source_access':'Read-only bytes; before/after source content equality checked.',
              'frames':rows}
    (out/'manifest.json').write_text(json.dumps(manifest,ensure_ascii=False,indent=2)+'\n')
    assert cv2.imwrite(str(out/'contact.jpg'),np.vstack([np.hstack(tiles[i:i+2]) for i in range(0,6,2)]))
    print(out/'manifest.json')


if __name__=='__main__':main()
