#!/usr/bin/env python3
"""Export a small, read-only source-label preview, never training masks."""
import argparse
import hashlib
import html
import json
from pathlib import Path

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
SOURCE = Path('/media/robosense/geely_data_0/0826_EM4_EMX/2026-08-26-17-24-44')


def visible_polygon(element):
    v = element.get('visibility', {}).get('vertex', {}).get('per_camera', {}).get('CAM_FRONT', {})
    uv, mask, inside = (v.get(k, []) for k in ('uv', 'mask', 'in_image_mask'))
    if not element.get('is_polygon') or len(uv) < 3 or not len(uv) == len(mask) == len(inside):
        return None
    if not all(mask) or not all(inside):
        return None
    if any(p is None or len(p) != 2 for p in uv):
        return None
    points = np.asarray(uv, dtype=float)
    return points if np.isfinite(points).all() else None


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--source', type=Path, default=SOURCE)
    p.add_argument('--output', type=Path, default=ROOT/'outputs/company_lane_test/direction_preview')
    p.add_argument('--execute', action='store_true')
    a = p.parse_args()
    source, out = a.source.resolve(), a.output.resolve()
    allowed = (ROOT/'outputs/company_lane_test').resolve()
    if source == out or source in out.parents or allowed not in out.parents:
        p.error('Output must be a new child of Song/outputs/company_lane_test, outside source')
    if out.exists():
        p.error('Refusing to overwrite existing output')
    files = sorted((source/'result/bev/labeler_output/frame_labels').glob('frame_*.json'))
    if not files:
        p.error('No source frame labels')
    config_path = ROOT/'configs/dataset/company_arrow_directions.json'
    mapping = json.loads(config_path.read_text())['directional_arrows']
    print(f'[plan] {len(files)} frame labels; select overview and large visible direction examples', flush=True)
    if not a.execute:
        return
    # Choose large complete polygons for visual checking, not a representative evaluation split.
    selected = {files[int(i)] for i in np.linspace(0, len(files)-1, 8)}
    best = {}
    for i, path in enumerate(files):
        label = json.loads(path.read_bytes())
        for e in label['road_elements'].values():
            st = str(e.get('sub_type'))
            if e.get('class_name') != 'surface_symbol' or st not in mapping:
                continue
            poly = visible_polygon(e)
            if poly is None:
                continue
            area = abs(cv2.contourArea(poly.astype(np.float32)))
            if st not in best or area > best[st][0]:
                best[st] = (area, path)
        if (i+1) % 500 == 0:
            print(f'[scan] {i+1}/{len(files)}', flush=True)
    selected.update(path for _, path in best.values())
    out.mkdir(parents=True)
    records, cards = [], []
    for path in sorted(selected):
        raw = path.read_bytes()
        label = json.loads(raw)
        camera = next(c for c in label['visibility_meta']['cameras'] if c['channel'] == 'CAM_FRONT')
        image_path = (source/camera['data_path']).resolve()
        if source not in image_path.parents:
            raise ValueError('Camera path escapes source')
        image_raw = image_path.read_bytes()
        image = cv2.imdecode(np.frombuffer(image_raw, np.uint8), cv2.IMREAD_COLOR)
        if image is None:
            raise ValueError(f'Cannot decode {image_path}')
        h, w = image.shape[:2]
        objects, lane_segments = [], []
        excluded = {}
        for e in label['road_elements'].values():
            cls, st = e.get('class_name'), str(e.get('sub_type'))
            if cls == 'surface_symbol':
                if st not in mapping:
                    excluded[st] = excluded.get(st, 0)+1
                    continue
                poly = visible_polygon(e)
                if poly is None or not ((poly[:, 0] >= 0).all() and (poly[:, 0] < w).all()
                                        and (poly[:, 1] >= 0).all() and (poly[:, 1] < h).all()):
                    continue
                item = dict(mapping[st], element_id=e.get('element_id'),
                            global_element_id=e.get('global_element_id'), source_field='sub_type',
                            polygon_uv=poly.tolist())
                objects.append(item)
                points = np.rint(poly).astype(np.int32)
                overlay = image.copy()
                cv2.fillPoly(overlay, [points], (40, 210, 70))
                cv2.addWeighted(overlay, .25, image, .75, 0, image)
                cv2.polylines(image, [points], True, (40, 210, 70), 2, cv2.LINE_AA)
                x, y = points.min(axis=0)
                text = '+'.join(item['directions']) + f' (id={st})'
                cv2.putText(image, text, (max(0, int(x)), max(22, int(y)-8)),
                            cv2.FONT_HERSHEY_SIMPLEX, .65, (0, 0, 0), 4, cv2.LINE_AA)
                cv2.putText(image, text, (max(0, int(x)), max(22, int(y)-8)),
                            cv2.FONT_HERSHEY_SIMPLEX, .65, (40, 255, 90), 1, cv2.LINE_AA)
            if cls != 'divider' or e.get('line_type') == 100 or e.get('line_type_name') == 'virtual_line':
                continue
            v = e.get('visibility', {}).get('support', {}).get('per_camera', {}).get('CAM_FRONT', {})
            uv, mask, inside = (v.get(k, []) for k in ('uv', 'mask', 'in_image_mask'))
            if not len(uv) == len(mask) == len(inside):
                continue
            for j in range(len(uv)-1):
                if not (mask[j] and mask[j+1] and inside[j] and inside[j+1]):
                    continue
                if any(pt is None or len(pt) != 2 for pt in uv[j:j+2]):
                    continue
                pts = np.asarray(uv[j:j+2], dtype=float)
                if not np.isfinite(pts).all():
                    continue
                if not ((pts[:, 0] >= 0).all() and (pts[:, 0] < w).all()
                        and (pts[:, 1] >= 0).all() and (pts[:, 1] < h).all()):
                    continue
                lane_segments.append({'element_id': e.get('element_id'), 'uv': pts.tolist()})
                cv2.line(image, tuple(np.rint(pts[0]).astype(int)), tuple(np.rint(pts[1]).astype(int)),
                         (255, 220, 0), 3, cv2.LINE_AA)
        record = {'frame': path.name, 'timestamp_ns': label['timestamp_ns'],
                  'source_frame_sha256': hashlib.sha256(raw).hexdigest(),
                  'camera_path': camera['data_path'], 'camera_sha256': hashlib.sha256(image_raw).hexdigest(),
                  'image_size': [w, h], 'arrow_instances': objects, 'lane_segments': lane_segments,
                  'excluded_symbol_instances': excluded, 'purpose': 'source label preview; not model predictions or training masks'}
        (out/f'{path.stem}.json').write_text(json.dumps(record, ensure_ascii=False, indent=2)+'\n')
        if not cv2.imwrite(str(out/f'{path.stem}.jpg'), image):
            raise RuntimeError('Image write failed')
        card = cv2.resize(image, (640, 360))
        header = np.full((36, 640, 3), 20, np.uint8)
        cv2.putText(header, f'{path.stem} | complete arrows {len(objects)} | LABEL PREVIEW',
                    (8, 23), cv2.FONT_HERSHEY_SIMPLEX, .48, (240, 240, 240), 1)
        cards.append(np.vstack([header, card]))
        records.append({'frame': path.stem, 'arrows': len(objects), 'lane_segments': len(lane_segments)})
        print(f'[preview] {path.stem}: {len(objects)} complete arrows', flush=True)
    canvas = np.zeros((((len(cards)+2)//3)*396, 1920, 3), np.uint8)
    for i, card in enumerate(cards):
        canvas[i//3*396:(i//3+1)*396, i%3*640:(i%3+1)*640] = card
    if not cv2.imwrite(str(out/'overview.jpg'), canvas):
        raise RuntimeError('Overview write failed')
    report = {'status': 'source_label_preview_complete', 'frames': records,
              'selection': '8 evenly spaced frames plus largest fully visible polygon per observed direction subtype',
              'mapping_sha256': hashlib.sha256(config_path.read_bytes()).hexdigest(),
              'fully_visible_subtypes_found': sorted(best), 'training_started': False,
              'limitations': ['Not a representative evaluation sample.', 'Partial arrows omitted, not negative labels.',
                              'No background or ignore training masks generated.', 'No source writes performed.']}
    (out/'manifest.json').write_text(json.dumps(report, ensure_ascii=False, indent=2)+'\n')
    body = ''.join(f'<p>{r["frame"]}</p><a href="{r["frame"]}.jpg"><img width="960" src="{r["frame"]}.jpg"></a>' for r in records)
    (out/'index.html').write_text('<!doctype html><meta charset="utf-8"><title>方向标注预览</title>'
        '<h1>车道线与方向箭头：原始标签投影预览</h1><p>不是模型预测。青色为非虚拟divider候选；绿色为完整可见方向箭头。'
        '不显示导流箭头16和其他特殊符号，省略不完整箭头；省略区域不表示背景。'
        'straight直行 / left左转 / right右转 / u_turn掉头。点击图片查看原尺寸。</p>'+body)
    print('[output]', out/'index.html')


if __name__ == '__main__':
    main()
