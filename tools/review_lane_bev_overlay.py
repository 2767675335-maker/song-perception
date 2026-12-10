"""Compare BEV boundary projections and visible paint on the local Song samples."""
import argparse
from hashlib import sha256
import json
from pathlib import Path

import cv2
import numpy as np
from scipy.spatial.transform import Rotation
import yaml

from evaluate_clrernet_paint_trim import CHECK, DEVELOPMENT, SOURCE, supported_fragments
from evaluate_clrernet_sample import REPORTS, SIZE, evaluate_lines, load_groups
from evaluate_lane_drafts import ROOT


SAMPLE = ROOT / 'data/processed/lane_bev_sample_1126'
MASKS = REPORTS / 'lane_clrernet_vehicle_mask'
GAPS = (14, 8, 5, 3)


def sample_boundary(coords):
    distance = np.r_[0., np.linalg.norm(np.diff(coords, axis=0), axis=1).cumsum()]
    offsets = np.linspace(0, distance[-1], int(np.ceil(distance[-1] / .25)) + 1)
    return np.column_stack([np.interp(offsets, distance, axis) for axis in coords.T])


def split_valid(points, valid):
    indices = np.flatnonzero(valid)
    return [points[part] for part in np.split(indices, np.flatnonzero(np.diff(indices) > 1) + 1)
            if len(part) >= 2]


def road_boundaries(topology, grid):
    lines = {}
    for key, boundary in topology['boundaries'].items():
        nodes = [topology['nodes'][node] for node in boundary['nodes']]
        pixel_x, pixel_y, z = np.array([[point[axis] for axis in ('x', 'y', 'z')]
                                       for point in nodes]).T
        x = grid['offset_x'] - pixel_y * grid['resolution']
        y = grid['offset_y'] - pixel_x * grid['resolution']
        lines[key] = sample_boundary(np.column_stack((x, y, z)))
    return lines


def project(lines, pose, calibration, distortion):
    translation = np.array(pose[:3])
    rotation = Rotation.from_quat(pose[3:]).as_matrix()
    extrinsic = calibration['CameraExt']
    camera_position = np.array([extrinsic[axis] for axis in ('x', 'y', 'z')])
    camera_rotation = Rotation.from_euler(
        'xyz', [extrinsic[axis] for axis in ('roll', 'pitch', 'yaw')]).as_matrix()
    intrinsics = np.array(calibration['CameraIntMat']).reshape(3, 3)
    image_size = np.array(calibration['ImageSize'])
    projected = []
    for boundary, points in lines.items():
        camera = ((points - translation) @ rotation - camera_position) @ camera_rotation
        for part in split_valid(camera, (camera[:, 2] >= 3) & (camera[:, 2] <= 85)):
            pixels, _ = cv2.projectPoints(part, np.zeros(3), np.zeros(3), intrinsics, distortion)
            pixels = pixels[:, 0] * (np.array(SIZE) / image_size)
            visible = ((pixels >= 0) & (pixels < SIZE)).all(axis=1) & np.isfinite(pixels).all(axis=1)
            projected.extend({'boundary': boundary, 'points': run.tolist()}
                             for run in split_valid(pixels, visible))
    return projected


def fragments(lines, image, mask, gap):
    lightness = cv2.cvtColor(image, cv2.COLOR_BGR2HLS)[:, :, 1].astype(np.float32)
    output = []
    for line in lines:
        for part in supported_fragments(line, lightness, 8, gap):
            points = np.array(part['points'])
            xs, ys = np.rint(points).astype(np.int32).T
            output.extend({'points': run.tolist()} for run in split_valid(points, mask[ys, xs] == 0)
                          if len(run) >= 9)
    return output


def draw(image, lines, color):
    result = image.copy()
    for line in lines:
        points = np.rint(line['points']).astype(np.int32)
        cv2.polylines(result, [points], False, color, 2, cv2.LINE_AA)
    return result


def panel(image, title):
    view = cv2.resize(image, (480, 270), interpolation=cv2.INTER_AREA)
    view = cv2.copyMakeBorder(view, 30, 0, 0, 0, cv2.BORDER_CONSTANT, value=(27, 27, 27))
    cv2.putText(view, title, (12, 20), cv2.FONT_HERSHEY_SIMPLEX, .52,
                (235, 235, 235), 1, cv2.LINE_AA)
    return view


def draw_birdseye(boundaries, pose):
    """Draw the saved boundaries in a local top-down view around the car."""
    canvas = np.full((270, 480, 3), (37, 33, 28), np.uint8)
    rotation = Rotation.from_quat(pose[3:]).as_matrix()
    for offset in range(-20, 21, 10):
        x = round(240 + offset * 9)
        cv2.line(canvas, (x, 10), (x, 249), (59, 54, 48), 1)
    for distance in range(0, 61, 10):
        y = round(249 - distance * 3.8)
        cv2.line(canvas, (20, y), (460, y), (59, 54, 48), 1)
        cv2.putText(canvas, f'{distance} m', (11, y - 3), cv2.FONT_HERSHEY_SIMPLEX,
                    .34, (175, 177, 181), 1, cv2.LINE_AA)
    for points in boundaries.values():
        forward, left = ((points - np.array(pose[:3])) @ rotation)[:, :2].T
        pixels = np.column_stack((240 - 9 * left, 249 - 3.8 * forward))
        for part in split_valid(pixels, (forward >= 0) & (forward <= 60) & (np.abs(left) <= 24)):
            cv2.polylines(canvas, [np.rint(part).astype(np.int32)], False,
                          (215, 140, 220), 2, cv2.LINE_AA)
    cv2.fillConvexPoly(canvas, np.array([[240, 238], [234, 254], [246, 254]]), (145, 230, 179))
    return canvas


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', required=True, type=Path)
    args = parser.parse_args()
    output = args.output.resolve()
    if output.exists() or output.parent != REPORTS:
        parser.error('Use a new directory under outputs/road_training')
    cv2.setNumThreads(2)
    manifest = json.loads((SAMPLE / 'manifest.json').read_bytes())
    for item in manifest['files']:
        if sha256((SAMPLE / item['path']).read_bytes()).hexdigest() != item['sha256']:
            raise ValueError(f"Sample fingerprint mismatch: {item['path']}")
    source_rows = json.loads(SOURCE.read_bytes())['groups']
    recorded_masks = json.loads((MASKS / 'report.json').read_bytes())['groups']
    bev = SAMPLE / 'result/bev'
    annotation = json.loads((bev / 'labeler_output/label_output.json').read_bytes())
    grid = json.loads((bev / 'BEV_label.json').read_bytes())['global2bev']
    poses = json.loads((bev / 'BEV_pose.json').read_bytes())['pose']
    keyframes = json.loads((bev / 'labeler_input/keyframe.json').read_bytes())['keyframe']
    pose_errors = []
    for keyframe in keyframes:
        if keyframe['pose'] in poses:
            x = grid['offset_x'] - keyframe['y'] * grid['resolution']
            y = grid['offset_y'] - keyframe['x'] * grid['resolution']
            pose_errors.append(float(np.linalg.norm(
                np.array([x, y]) - np.array(poses[keyframe['pose']][:2]))))
    calibration = next(camera['calibration'] for camera in yaml.safe_load(
        (SAMPLE / 'BYD__2024-11-15.yaml').read_bytes())['sensors']['camera']
        if camera['topic'] == '/Front_camera/compressed')
    topology = annotation['road_topology']
    boundaries = road_boundaries(topology, grid)
    frame_lookup = {str(row['keyframe_index']): row for row in manifest['frames']}
    reports, contact = {}, []
    for group, samples in load_groups().items():
        rows = []
        for entry, mask_entry, (frame, image, paint, negatives, digest) in zip(
                source_rows[group]['frames'], recorded_masks[group]['frames'], samples, strict=True):
            if (entry['frame'], entry['source_sha256']) != (frame, digest) or (
                    mask_entry['frame'], mask_entry['source_sha256']) != (frame, digest):
                raise ValueError(f'Image fingerprint mismatch: {frame}')
            mask = cv2.imread(str(MASKS / group / f'{frame}_mask.png'), cv2.IMREAD_GRAYSCALE)
            if mask is None or mask.shape != image.shape[:2] or np.count_nonzero(mask) != mask_entry['vehicle_pixels']:
                raise ValueError(f'Vehicle mask mismatch: {frame}')
            results = {str(gap): fragments(entry['model_lines'], image, mask, gap) for gap in GAPS}
            offset = len(mask_entry['predictions']['geometry'])
            if results['14'] != mask_entry['predictions']['mask_0'][offset:]:
                raise ValueError(f'Existing lane output changed: {frame}')
            scores = {gap: evaluate_lines(lines, paint, negatives) for gap, lines in results.items()}
            row = {'frame': frame, 'source_sha256': digest, 'predictions': results, 'scores': scores}
            if group == CHECK:
                pose = poses[frame_lookup[frame]['pose_timestamp']]
                timestamp = frame_lookup[frame]['front_camera_timestamp']
                keyframe = keyframes[int(frame)]
                if keyframe['Front_camera'] != timestamp or keyframe['pose'] != frame_lookup[frame]['pose_timestamp']:
                    raise ValueError(f'Image or pose timestamp mismatch: {frame}')
                distortion_modes = {'with_distortion': np.array(calibration['DistCoeff']),
                                    'without_distortion': None}
                projections = {mode: project(boundaries, pose, calibration, dist)
                               for mode, dist in distortion_modes.items()}
                row['projection_scores'] = {mode: evaluate_lines(lines, paint, negatives)
                                            for mode, lines in projections.items()}
                row['projections'] = projections
            rows.append(row)
        totals = {str(gap): {key: sum(row['scores'][str(gap)][key] for row in rows)
                             for key in rows[0]['scores'][str(gap)]} for gap in GAPS}
        reports[group] = {'frames': rows, 'totals': totals}
        if group == DEVELOPMENT:
            baseline = totals['14']
            selected = next(str(gap) for gap in sorted(GAPS)
                            if totals[str(gap)]['paint_covered'] >= .95 * baseline['paint_covered']
                            and totals[str(gap)]['interference_covered'] <= baseline['interference_covered'])
        if group == CHECK:
            for row, (_, image, *_) in zip(rows, samples, strict=True):
                pose = poses[frame_lookup[row['frame']]['pose_timestamp']]
                bev_view = draw_birdseye(boundaries, pose)
                reference = draw(image, row['projections']['with_distortion'], (215, 140, 220))
                before = draw(image, row['predictions']['14'], (220, 250, 250))
                after = draw(image, row['predictions'][selected], (220, 250, 250))
                contact.append(np.hstack([panel(bev_view, f"{row['frame']} | BEV topology boundaries"),
                                          panel(reference, 'Front camera | projected boundaries'),
                                          panel(before, 'Current visible paint'),
                                          panel(after, 'Shorter gap for visible paint')]))
    projection_totals = {
        mode: {key: sum(row['projection_scores'][mode][key] for row in reports[CHECK]['frames'])
               for key in reports[CHECK]['frames'][0]['projection_scores'][mode]}
        for mode in ('with_distortion', 'without_distortion')}
    output.mkdir()
    if not cv2.imwrite(str(output / 'comparison.jpg'), np.vstack(contact)):
        raise OSError('Could not write comparison')
    report = {'projection_scope': 'Unclassified BEV boundaries projected from saved heights and poses. Camera distortion state unverified.',
              'bev_pose_pair_count': len(pose_errors), 'maximum_bev_pose_xy_error_metres': max(pose_errors),
              'boundary_count': len(boundaries), 'selected_gap_samples_on_august': int(selected),
              'nominal_sample_spacing_pixels': 2, 'minimum_paint_retention': .95,
              'projected_boundary_totals': projection_totals, 'groups': reports}
    (output / 'report.json').write_text(json.dumps(report, indent=2) + '\n')
    print(json.dumps({'selected': selected, 'projection': projection_totals,
                      **{group: result['totals'] for group, result in reports.items()}}, indent=2))


if __name__ == '__main__':
    main()
