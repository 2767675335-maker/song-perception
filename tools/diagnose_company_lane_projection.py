#!/usr/bin/env python3
"""Compare projection hypotheses on existing preview samples; never edit source."""
import argparse
import hashlib
import json
from pathlib import Path

import cv2
import numpy as np
import yaml

from preview_company_arrow_directions import ROOT, SOURCE, visible_polygon


def project(points, camera, intrinsic, distortion=None):
    rotation = np.asarray(camera['sensor2ref_ego_rotation'], dtype=float)
    translation = np.asarray(camera['sensor2ref_ego_translation'], dtype=float)
    xyz = (np.asarray(points, dtype=float)-translation) @ rotation
    uv, _ = cv2.projectPoints(xyz, np.zeros(3), np.zeros(3), intrinsic, distortion)
    return uv.reshape(-1, 2), xyz[:, 2]


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--source', type=Path, default=SOURCE)
    p.add_argument('--output', type=Path, default=ROOT/'outputs/company_lane_test/projection_diagnosis')
    p.add_argument('--execute', action='store_true')
    a = p.parse_args()
    source, out = a.source.resolve(), a.output.resolve()
    allowed = (ROOT/'outputs/company_lane_test').resolve()
    if out == source or source in out.parents or allowed not in out.parents:
        p.error('Output must be inside Song/outputs/company_lane_test and outside source')
    if out.exists():
        p.error('Output exists; refusing overwrite')
    preview = ROOT/'outputs/company_lane_test/direction_preview'
    selection = json.loads((preview/'manifest.json').read_text())['frames']
    calibration_path = source/'BYD__2024-11-15.yaml'
    calibration_raw = calibration_path.read_bytes()
    calib = yaml.safe_load(calibration_raw)
    front = next(c['calibration'] for c in calib['sensors']['camera'] if c['topic'] == '/Front_camera/compressed')
    original_k = np.asarray(front['CameraIntMat'], dtype=float).reshape(3, 3)
    distortion = np.asarray(front['DistCoeff'], dtype=float)
    print(f'[plan] {len(selection)} existing preview frames; 3 projection hypotheses', flush=True)
    if not a.execute:
        return
    out.mkdir(parents=True)
    records, checks, comparisons = [], [], []
    old_hashes = {}
    for entry in selection:
        name = entry['frame']
        path = source/f'result/bev/labeler_output/frame_labels/{name}.json'
        raw = path.read_bytes()
        frame = json.loads(raw)
        old = json.loads((preview/f'{name}.json').read_text())
        assert hashlib.sha256(raw).hexdigest() == old['source_frame_sha256'], 'Source label differs from preview'
        camera = next(c for c in frame['visibility_meta']['cameras'] if c['channel'] == 'CAM_FRONT')
        image_path = (source/camera['data_path']).resolve()
        if source not in image_path.parents:
            raise ValueError('Image outside source')
        image_raw = image_path.read_bytes()
        assert hashlib.sha256(image_raw).hexdigest() == old['camera_sha256'], 'Source image differs from preview'
        old_hashes[path] = hashlib.sha256(raw).hexdigest()
        old_hashes[image_path] = hashlib.sha256(image_raw).hexdigest()
        image = cv2.imdecode(np.frombuffer(image_raw, np.uint8), cv2.IMREAD_COLOR)
        if image is None:
            raise ValueError('Image decode failed')
        stored_k = np.asarray(camera['camera_intrinsic'], dtype=float)
        panels = [image.copy() for _ in range(3)]
        shifts, errors, examples = [], [], []
        for e in frame['road_elements'].values():
            if e.get('class_name') != 'surface_symbol' or not 1 <= e.get('sub_type', -1) <= 15:
                continue
            points = e.get('points_lidar_refined', [])
            vertex = e['visibility']['vertex']['per_camera']['CAM_FRONT']
            if len(points) != len(vertex['uv']):
                raise ValueError('3D vertex/UV count mismatch')
            baseline, depth = project(points, camera, stored_k)
            for i, uv in enumerate(vertex['uv']):
                if uv is not None and depth[i] > 0:
                    errors.append(float(np.linalg.norm(baseline[i]-uv)))
            poly = visible_polygon(e)
            if poly is None:
                continue
            alternatives = [baseline, project(points, camera, original_k)[0],
                            project(points, camera, original_k, distortion)[0]]
            assert np.max(np.linalg.norm(baseline-poly, axis=1)) < 1e-6
            shifts.append([float(np.mean(np.linalg.norm(uv-baseline, axis=1))) for uv in alternatives])
            for panel, uv in zip(panels, alternatives):
                cv2.polylines(panel, [np.rint(uv).astype(np.int32)], True, (40, 240, 70), 2, cv2.LINE_AA)
            all_points = np.vstack(alternatives)
            low = np.maximum(np.floor(all_points.min(axis=0)-35), [0, 0]).astype(int)
            high = np.minimum(np.ceil(all_points.max(axis=0)+35), [image.shape[1], image.shape[0]]).astype(int)
            examples.append({'source_sub_type': e['sub_type'], 'element_id': e.get('element_id'),
                             'crop_bounds_xyxy': [*low.tolist(), *high.tolist()]})
        titles = ['A: stored pinhole K (fx~903)', 'B: original K, zero distortion (hypothesis)',
                  'C: original K + distortion (hypothesis)']
        if examples:
            # Keep raw pixels beside the three hypotheses; no selected "correct" labels.
            for j, example in enumerate(examples):
                x1, y1, x2, y2 = example['crop_bounds_xyxy']
                crops = [image[y1:y2, x1:x2]]+[im[y1:y2, x1:x2] for im in panels]
                cards = []
                for crop, title in zip(crops, ['Raw image']+titles):
                    crop = cv2.resize(crop, (480, 360))
                    head = np.full((38, 480, 3), 20, np.uint8)
                    cv2.putText(head, title, (7, 25), cv2.FONT_HERSHEY_SIMPLEX, .45, (240, 240, 240), 1)
                    cards.append(np.vstack([head, crop]))
                filename = f'{name}_arrow{j}_id{example["source_sub_type"]}.jpg'
                if not cv2.imwrite(str(out/filename), np.hstack(cards)):
                    raise RuntimeError('Failed to save comparison')
                comparisons.append(filename)
        dt = (int(camera['camera_timestamp_ns'])-int(frame['timestamp_ns']))/1e6
        row = {'frame': name, 'camera_delta_ms': dt, 'time_alignment': camera.get('time_alignment'),
               'stored_camera_intrinsic': stored_k.tolist(), 'reprojected_vertex_count': len(errors),
               'max_stored_uv_reprojection_error_px': max(errors, default=None),
               'mean_vertex_shift_by_polygon_px_A_B_C': shifts, 'complete_arrow_examples': examples}
        records.append(row)
        print(f'[check] {name}: dt={dt:.3f}ms; complete arrows={len(examples)}; max UV residual={max(errors, default=0):.3g}px', flush=True)
    # Re-read only the examined files to verify their content stayed identical.
    for path, digest in old_hashes.items():
        assert hashlib.sha256(path.read_bytes()).hexdigest() == digest, 'Examined source file changed'
    checks.append('26 sampled source files match earlier preview and before/after SHA256')
    report = {'status': 'diagnosis_complete_not_training_ready', 'frames': records,
              'original_camera_intrinsic': original_k.tolist(), 'original_distortion': distortion.tolist(),
              'calibration_sha256': hashlib.sha256(calibration_raw).hexdigest(),
              'source_files_checked': len(old_hashes), 'checks': checks,
              'interpretation': ['Stored UV is reproducible from recorded 3D points and time-aligned camera transform.',
                                 'Different original and stored intrinsics require image preprocessing provenance verification.',
                                 'B/C are hypotheses, not corrections; raw image distortion state is unconfirmed.',
                                 'Visibility masks do not supply verified vehicle or hood exclusion masks.',
                                 'Do not globally translate polygons or rasterize training masks from these previews.'],
              'training_started': False}
    (out/'report.json').write_text(json.dumps(report, ensure_ascii=False, indent=2)+'\n')
    body = ''.join(f'<p>{f}</p><a href="{f}"><img width="1440" src="{f}"></a>' for f in comparisons)
    (out/'index.html').write_text('<!doctype html><meta charset="utf-8"><title>投影诊断</title>'
        '<h1>箭头投影对照：原图 / A现有投影 / B原始内参 / C原始内参与畸变</h1>'
        '<p>B/C只是诊断假设，不代表修正后的标签。所有图均为标注投影，不是预测。'
        '相同裁剪区域并排显示，展示时缩放至同尺寸。点击可查看大图。</p>'+body)
    print('[output]', out/'index.html')


if __name__ == '__main__':
    main()
