#!/usr/bin/env python3
"""Copy fixed front-camera review frames without writing to company sources."""
import hashlib
import json
from pathlib import Path

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
SOURCE = Path('/media/robosense/geely_data_0/0826_EM4_EMX')
SELECTION = {
    '2026-08-26-16-23-35': [300, 600, 1200, 1600, 1900, 2800],
    '2026-08-26-16-54-44': [200, 400, 800, 1500, 2300, 2600],
    '2026-08-26-16-33-35': [100, 300, 500, 700, 900, 1100],
}
HELD_OUT_CLIP = '2026-08-26-16-33-35'


def sha(raw):
    return hashlib.sha256(raw).hexdigest()


def main():
    out = ROOT/'outputs/road_training/crossclip_annotation_v1'
    if out.exists():
        raise SystemExit('Refusing overwrite')
    (out/'images').mkdir(parents=True)
    # Freeze model and planned clip assignment before opening any selected image.
    model = ROOT/'outputs/road_training/yolov8n_arrow_sparse_v2/train/weights/last.pt'
    frozen = model.read_bytes()
    (out/'frozen_before_expansion.pt').write_bytes(frozen)
    plan = {'schema': 'song_arrow_crossclip_selection_v1', 'selection': SELECTION,
            'held_out_clip': HELD_OUT_CLIP,
            'split_rationale': 'Clip fixed before image review or predictions; physical-site independence not established.',
            'checkpoint_sha256': sha(frozen), 'checkpoint': 'frozen_before_expansion.pt',
            'training_clips': [c for c in SELECTION if c != HELD_OUT_CLIP]}
    (out/'selection.json').write_text(json.dumps(plan, ensure_ascii=False, indent=2)+'\n')
    rows = []
    for clip, indices in SELECTION.items():
        tiles = []
        source = SOURCE/clip
        for number in indices:
            frame_path = source/f'result/bev/labeler_output/frame_labels/frame_{number:06}.json'
            label_raw = frame_path.read_bytes()
            label = json.loads(label_raw)
            camera = next(c for c in label['visibility_meta']['cameras'] if c['channel'] == 'CAM_FRONT')
            source_image = (source/camera['data_path']).resolve()
            if source not in source_image.parents:
                raise ValueError('Image outside source clip')
            raw = source_image.read_bytes()
            image = cv2.imdecode(np.frombuffer(raw, np.uint8), cv2.IMREAD_COLOR)
            if image is None:
                raise ValueError('Cannot decode source image')
            name = f'{clip}_frame_{number:06}'
            (out/'images'/f'{name}.jpeg').write_bytes(raw)
            view = cv2.resize(image, (960, 540), interpolation=cv2.INTER_AREA)
            view_path = out/'images'/f'{name}.jpg'
            assert cv2.imwrite(str(view_path), view)
            tile = cv2.resize(view, (640, 360))
            cv2.putText(tile, f'{clip[-8:]} {number}', (8, 25), 0, .8, (0, 255, 0), 2)
            tiles.append(tile)
            if frame_path.read_bytes() != label_raw or source_image.read_bytes() != raw:
                raise ValueError('Source file changed during read')
            rows.append({'frame': name, 'clip': clip, 'frame_number': number,
                         'assignment': 'held_out_diagnostic' if clip == HELD_OUT_CLIP else 'train_candidate',
                         'camera': 'CAM_FRONT', 'image': str(view_path.relative_to(out)), 'image_size': [960, 540],
                         'raw_image': f'images/{name}.jpeg', 'source_label_sha256': sha(label_raw),
                         'source_image_sha256': sha(raw), 'image_sha256': sha(view_path.read_bytes()),
                         'source_image_path': str(source_image), 'source_label_path': str(frame_path)})
        sheet = np.vstack([np.hstack(tiles[i:i+2]) for i in range(0, len(tiles), 2)])
        assert cv2.imwrite(str(out/f'{clip}_contact.jpg'), sheet)
    (out/'images.json').write_text(json.dumps({'frames': rows, 'source_access': 'read-only; bytes checked before/after'}, ensure_ascii=False, indent=2)+'\n')
    print(out)


if __name__ == '__main__':
    main()
