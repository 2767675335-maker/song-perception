#!/usr/bin/env python3
"""Read-only source-label guided sampling for new training-arrow review."""
import hashlib
import json
from pathlib import Path

import cv2
import numpy as np

from prepare_arrow_crossclip_review import ROOT, SOURCE


def main():
    out = ROOT/'outputs/road_training/crossclip_annotation_v1/additional_train_candidates'
    if out.exists() and any(out.iterdir()):
        raise SystemExit('Refusing overwrite')
    out.mkdir(parents=True, exist_ok=True)
    rows = []
    for clip in ['2026-08-26-16-23-35', '2026-08-26-16-54-44']:
        source = SOURCE/clip
        best = {}
        paths = sorted((source/'result/bev/labeler_output/frame_labels').glob('frame_*.json'))[::10]
        for path in paths:
            raw = path.read_bytes()
            frame = json.loads(raw)
            for element in frame['road_elements'].values():
                subtype = element.get('sub_type')
                if element.get('class_name') != 'surface_symbol' or type(subtype) is not int or not 1 <= subtype <= 15:
                    continue
                visibility = element.get('visibility', {}).get('vertex', {}).get('per_camera', {}).get('CAM_FRONT', {})
                uv = visibility.get('uv', [])
                if not uv or not all(visibility.get('mask', [])) or any(p is None for p in uv):
                    continue
                xy = np.array(uv, dtype=np.float64)
                if not np.isfinite(xy).all():
                    continue
                x1, y1 = xy.min(axis=0); x2, y2 = xy.max(axis=0)
                if not (30 < x1 < x2 < 1890 and 560 < y1 < y2 < 820):
                    continue
                area = (x2-x1)*(y2-y1)
                if area < 900:
                    continue
                key = str(element.get('global_element_id', element.get('element_id')))
                if key not in best or area > best[key]['area']:
                    best[key] = {'frame': path.stem, 'path': str(path), 'area': area,
                                 'candidate_element_id': key, 'source_sub_type': subtype,
                                 'projection_box': [x1, y1, x2, y2],
                                 'source_label_sha256': hashlib.sha256(raw).hexdigest()}
        # Distinct source IDs are only a selection hint, not distinct physical sites.
        selected = []
        for item in sorted(best.values(), key=lambda r: r['area'], reverse=True):
            number = int(item['frame'].split('_')[-1])
            if any(abs(number-int(s['frame'].split('_')[-1])) < 35 for s in selected):
                continue
            selected.append(item)
            if len(selected) == 6:
                break
        tiles = []
        for item in selected:
            path = Path(item['path']); raw = path.read_bytes()
            if hashlib.sha256(raw).hexdigest() != item['source_label_sha256']:
                raise ValueError('Source label changed since selection')
            frame = json.loads(raw)
            camera = next(c for c in frame['visibility_meta']['cameras'] if c['channel'] == 'CAM_FRONT')
            image_path = (source/camera['data_path']).resolve()
            if source not in image_path.parents:
                raise ValueError('Image outside source')
            image_raw = image_path.read_bytes()
            image = cv2.imdecode(np.frombuffer(image_raw, np.uint8), 1)
            name = clip+'_'+item['frame']
            (out/(name+'.jpeg')).write_bytes(image_raw)
            view = cv2.resize(image, (960, 540), interpolation=cv2.INTER_AREA)
            assert cv2.imwrite(str(out/(name+'.jpg')), view)
            if raw != path.read_bytes() or image_raw != image_path.read_bytes():
                raise ValueError('Source changed during copying')
            record = {'frame': name, 'clip': clip, 'image': name+'.jpg', 'raw_image': name+'.jpeg',
                      'source_image_sha256': hashlib.sha256(image_raw).hexdigest(),
                      'image_sha256': hashlib.sha256((out/(name+'.jpg')).read_bytes()).hexdigest(),
                      'camera': 'CAM_FRONT', 'assignment': 'train_candidate',
                      'selection_source_label': item,
                      'note': 'Projection only guides sampling; image boxes must be visually reviewed.'}
            rows.append(record)
            tile = cv2.resize(view, (640, 360))
            cv2.putText(tile, item['frame']+' type'+str(item['source_sub_type']), (5, 25), 0, .7, (0, 255, 0), 2)
            tiles.append(tile)
        if tiles:
            while len(tiles) % 2:
                tiles.append(np.zeros_like(tiles[0]))
            assert cv2.imwrite(str(out/(clip+'_contact.jpg')), np.vstack([np.hstack(tiles[i:i+2]) for i in range(0, len(tiles), 2)]))
        print('[selected]', clip, len(selected), flush=True)
    (out/'images.json').write_text(json.dumps({'frames': rows, 'source_access': 'read-only'}, ensure_ascii=False, indent=2)+'\n')
    print(out)


if __name__ == '__main__':
    main()
