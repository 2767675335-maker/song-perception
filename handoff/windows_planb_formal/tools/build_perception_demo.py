#!/usr/bin/env python3
"""Build a browser demo from paired KITTI predictions and the lane report."""
import argparse
import hashlib
import json
from pathlib import Path
import pickle
import shutil
import sys
from tempfile import TemporaryDirectory

import cv2
import numpy as np

from visualize_predictions import EDGES, ROOT, bev_coordinate, corners, module

sys.path.insert(0, str(ROOT))
from src.tracking.tracker import Tracker


DATA = ROOT/'data/processed/kitti_three_class_seed666'
PREDICTED = ROOT/'outputs/three_class/holdout_epoch80/result.pkl'
WEIGHTS = ROOT/'outputs/three_class/yolo/yolov8n_3class_drive_seed666/weights/best.pt'
AUDIT = ROOT/'outputs/three_class/camera_corroboration/audit_final.json'
BALANCE = AUDIT.with_name('balance_v2.json')
CYCLIST_RECALL = AUDIT.with_name('cyclist_recall.json')
REPORTS = ROOT/'outputs/road_training'
TEMPLATE = Path(__file__).with_name('perception_demo.html')
MAPPING = Path('/home/sti/下载/kitti/training/devkit_object/mapping')
CLASSES = ('Car', 'Pedestrian', 'Cyclist')
TRACKER_PARAMETERS = {'scan_period': .1, 'min_iou': .05, 'max_age': 2, 'min_hits': 2}


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def select_frames(infos):
    focused = [i for i, info in enumerate(infos) if set(CLASSES) <= set(info['annos']['name'])]
    if len(focused) < 4 or len(infos) < 8:
        raise ValueError('Demo requires at least four frames with all three annotated classes')
    scene = [focused[i] for i in np.linspace(0, len(focused)-1, 4, dtype=int)]
    pool = [i for i in range(len(infos)) if i not in scene]
    return scene + [pool[i] for i in np.linspace(0, len(pool)-1, 4, dtype=int)]


def projection(box, calib, width, height):
    points = corners(box)
    segments = []
    for i, j in EDGES:
        a, b = points[i].copy(), points[j].copy()
        if a[2] <= .1 and b[2] <= .1:
            continue
        if a[2] <= .1:
            a += (.1-a[2])/(b[2]-a[2])*(b-a)
        if b[2] <= .1:
            b += (.1-b[2])/(a[2]-b[2])*(a-b)
        uv, _ = calib.rect_to_img(np.stack((a, b)))
        if not np.isfinite(uv).all():
            continue
        endpoints = np.rint(np.clip(uv, -1e6, 1e6)).astype(int)
        visible, first, second = cv2.clipLine((0, 0, width, height), tuple(endpoints[0]), tuple(endpoints[1]))
        if visible:
            segments.append((first, second))
    return segments


def background_bev(path):
    points = np.fromfile(path, dtype=np.float32).reshape(-1, 4)
    mask = ((points[:, 0] >= 0) & (points[:, 0] <= 69.12)
            & (np.abs(points[:, 1]) <= 39.68) & (points[:, 2] >= -3) & (points[:, 2] <= 1))
    canvas = np.full((380, 440, 3), (20, 17, 14), np.uint8)
    px = bev_coordinate(points[mask], 440, 380).astype(int)
    canvas[px[:, 1], px[:, 0]] = (115, 105, 89)
    for distance in (10, 20, 30, 40, 50, 60):
        row = int((69.12-distance)/69.12*379)
        cv2.line(canvas, (0, row), (439, row), (51, 46, 40), 1)
        cv2.putText(canvas, f'{distance} m', (8, row-5), cv2.FONT_HERSHEY_SIMPLEX, .35, (192, 180, 156), 1, cv2.LINE_AA)
    return canvas


def points_in_box(points, box):
    """Mask of points inside a lidar_box [x, y, z, l, w, h, heading]; z is the box bottom."""
    x, y, z, length, width, height, heading = box
    shifted = points[:, :3] - np.array([x, y, z], dtype=np.float32)
    c, s = np.cos(-heading), np.sin(-heading)
    local_x = shifted[:, 0] * c - shifted[:, 1] * s
    local_y = shifted[:, 0] * s + shifted[:, 1] * c
    return ((np.abs(local_x) <= length / 2) & (np.abs(local_y) <= width / 2)
            & (shifted[:, 2] >= -.1) & (shifted[:, 2] <= height + .1))


def box_cloud(points, box):
    """Unique BEV pixels (440x380 canvas) of the points inside one box."""
    inside = points[points_in_box(points, box)]
    inside = inside[(inside[:, 0] >= 0) & (inside[:, 0] <= 69.12) & (np.abs(inside[:, 1]) <= 39.68)]
    if not len(inside):
        return []
    pixels = bev_coordinate(inside, 440, 380).astype(int)
    return np.unique(pixels, axis=0).tolist()


def read_detections(prediction, calib, width, height):
    rows = []
    for index, category in enumerate(prediction['name']):
        length, h, w = prediction['dimensions'][index]
        box = {'l': length, 'h': h, 'w': w, 'center': prediction['location'][index], 'ry': prediction['rotation_y'][index]}
        bev = bev_coordinate(calib.rect_to_lidar(corners(box)[:4].astype(np.float32)), 440, 380)
        centre = calib.rect_to_lidar(np.asarray(prediction['location'][index], dtype=np.float32).reshape(1, 3))[0]
        lidar_box = [float(centre[0]), float(centre[1]), float(centre[2]),
                     float(length), float(w), float(h), -(float(prediction['rotation_y'][index]) + np.pi / 2)]
        rows.append({'category': CLASSES.index(category), 'score': float(prediction['score'][index]),
                     'edges': projection(box, calib, width, height), 'bev': np.round(bev, 2).tolist(),
                     'lidar_box': lidar_box})
    return rows


def save_image(path, image):
    if image is None or not cv2.imwrite(str(path), image):
        raise OSError(f'Image cannot be written {path}')


def add_camera_filters(rows, prediction, yolo, policies):
    from audit_perception_precision import camera_overlap, keep_detections

    support = camera_overlap(prediction['bbox'], prediction['name'], yolo)
    for category in CLASSES:
        selected = np.flatnonzero(prediction['name'] == category)
        match_iou = policies[category]['camera_required']['camera_iou']
        for index in selected:
            rows[index]['camera_match'] = bool(support[index] >= match_iou)
        for mode in ('camera_supported', 'camera_required'):
            policy = policies[category][mode]
            keep = keep_detections(prediction['score'][selected], support[selected],
                                   (policy['confirmed_threshold'], policy['standalone_threshold'], policy['camera_iou']))
            for index, visible in zip(selected, keep, strict=True):
                rows[index][mode] = bool(visible)


def balanced_detections(prediction, info, yolo, calib, width, height, dimensions, policies):
    from audit_perception_precision import camera_overlap
    from evaluate_camera_lidar_balance import policy_mask
    from evaluate_three_class_holdout import resize_pedestrians

    blend = policies['Pedestrian']['length_blend']
    adjusted = resize_pedestrians(prediction, info, dimensions, (0., 0., blend)) if blend else prediction
    original = read_detections(adjusted, calib, width, height)
    evidence = camera_overlap(prediction['bbox'], prediction['name'], yolo, score_weighted=True)
    rows = []
    for index, row in enumerate(original):
        policy = policies[CLASSES[row['category']]]
        if policy_mask(prediction['score'][index], evidence[index], policy):
            rows.append({**row, 'camera_match': bool(evidence[index] > 0.)})
    return rows


def load_pedestrian_ranker(ids):
    from evaluate_pedestrian_refinement import SOURCE, restore, restore_box_fit
    from evaluate_three_class_holdout import load_split

    folder = ROOT/'outputs/three_class/pedestrian_refinement_v1/fit_camera_adjusted'
    prior_report = folder/'report.json'
    ranking_path = folder/'depth_ranking.json'
    report = json.loads(ranking_path.read_text())
    if digest(prior_report) != report['prior_report_sha256']:
        raise ValueError('Pedestrian depth calibration baseline differs from the evaluated report')
    weights = folder/'refiner.pt'
    inputs = report['holdout']['inputs']
    if (digest(weights) != report['checkpoint_sha256'] or digest(PREDICTED) != inputs['baseline_sha256']
            or digest(AUDIT.with_name('holdout.json')) != inputs['camera_sha256']):
        raise ValueError('Pedestrian ranking inputs differ from the evaluated inputs')
    nms_report = SOURCE/'comparison.json'
    if digest(nms_report) != report['nms_report_sha256']:
        raise ValueError('Pedestrian candidate configuration differs from the evaluated report')
    name = json.loads(nms_report.read_text())['selected_alternative']
    _, alternatives, ordered, fingerprint = load_split('holdout', SOURCE/f'holdout_{name}.pkl')
    if ordered != ids or fingerprint != inputs['alternative_sha256']:
        raise ValueError('Pedestrian ranking proposals differ from the evaluated inputs')
    fit_path = folder/'robust_box_fit.json'
    fit_report = json.loads(fit_path.read_text())
    fit_digest = digest(fit_path)
    if (digest(ranking_path) != fit_report['prior_report_sha256']
            or fit_report['holdout']['inputs'] != inputs
            or fit_report['quality_cutoff'] != report['selected_on_validation']['score_threshold']):
        raise ValueError('Pedestrian center fit differs from the evaluated ranking inputs')
    acceptance = json.loads((folder/'robust_box_fit_acceptance.json').read_text())
    if (acceptance['box_fit_sha256'] != fit_digest
            or any(acceptance[section]['metrics'] != fit_report[section]['candidate']
                   for section in ('validation', 'holdout'))):
        raise ValueError('Pedestrian center fit differs from the runtime verification')
    surface_path = folder/'pedestrian_surface_fit.json'
    surface = json.loads(surface_path.read_text())
    if (surface['schema'] != 'song_pedestrian_surface_fit_v1'
            or surface['published_center_fit_sha256'] != fit_digest
            or surface['cutoff'] != report['selected_on_validation']['score_threshold']
            or any(surface[section]['inputs'] != fit_report[section]['inputs']
                   or surface[section]['frames'] != fit_report[section]['frames']
                   or any(surface[section]['baseline'][key] != value
                          for key, value in fit_report[section]['candidate'].items())
                   for section in ('validation', 'holdout'))):
        raise ValueError('Pedestrian surface fit differs from the evaluated center-fit inputs')
    parameters = tuple(surface['selected_rule'][key] for key in ('blend', 'front_offset_m', 'min_projection_iou'))
    if not all(np.isfinite(parameters)) or not (0 < parameters[0] <= 1 and parameters[1] > 0 and 0 < parameters[2] <= 1):
        raise ValueError('Invalid pedestrian surface-fit parameters')
    display_report = {**report, 'holdout': surface['holdout'], 'box_fit_sha256': fit_digest,
                      'surface_fit_sha256': digest(surface_path), 'surface_parameters': parameters}
    silhouette_path = folder/'pedestrian_silhouette_fit.json'
    if silhouette_path.is_file():
        silhouette = json.loads(silhouette_path.read_text())
        if (silhouette['schema'] != 'song_pedestrian_silhouette_fit_v1'
                or silhouette['published_surface_fit_sha256'] != display_report['surface_fit_sha256']
                or silhouette['published_center_fit_sha256'] != fit_digest
                or silhouette['cutoff'] != surface['cutoff']
                or any(silhouette[section]['inputs'] != surface[section]['inputs']
                       or silhouette[section]['frames'] != surface[section]['frames']
                       or silhouette[section]['published'] != surface[section]['candidate']
                       for section in ('validation', 'holdout'))):
            raise ValueError('Pedestrian silhouette fit differs from the evaluated surface fit')
        selected = silhouette['selected_rule']
        candidate = tuple(selected[key] for key in ('blend', 'front_offset_m', 'min_projection_iou'))
        shape = tuple(selected.get(key, 0.) for key in ('size_blend', 'foot_blend'))
        if (not np.isfinite((*candidate, *shape)).all()
                or not (0 < candidate[0] <= 1 and candidate[1] > 0 and 0 < candidate[2] <= 1)
                or not all(0 <= value <= 1 for value in shape)):
            raise ValueError('Invalid pedestrian silhouette-fit parameters')
        quality = '3d_ap_r40_percent'
        if all(silhouette[section]['candidate'][quality] >= surface[section]['candidate'][quality]
               and all(silhouette[section]['candidate'][key] <= surface[section]['candidate'][key]
                       for key in ('fp', 'fn'))
               for section in ('validation', 'holdout')):
            display_report.update(holdout=silhouette['holdout'], surface_parameters=candidate,
                                  silhouette_parameters=shape, silhouette_fit_sha256=digest(silhouette_path))
    return display_report, restore(weights), alternatives, restore_box_fit(fit_report)


def ranked_pedestrian_detections(prediction, alternative, info, yolo, lidar, calib,
                                 width, height, dimensions, model, rule, box_fit, surface_parameters,
                                 silhouette_parameters=None):
    from evaluate_pedestrian_refinement import apply_surface, refined_pedestrian_frame

    points = np.fromfile(lidar, dtype=np.float32).reshape(-1, 4)
    adjusted, pedestrians, scores, evidence = refined_pedestrian_frame(
        prediction, alternative, points, yolo, model, rule, info, dimensions, box_fit)
    adjusted, _ = apply_surface(adjusted, pedestrians[scores >= 0.], points, yolo, info,
                                surface_parameters, silhouette_parameters)
    keep = scores >= rule['score_threshold']
    rows = {key: value[pedestrians[keep]] if key != 'frame_id' else value for key, value in adjusted.items()}
    projected = read_detections(rows, calib, width, height)
    return [{**box, 'camera_match': bool(support > 0)}
            for box, support in zip(projected, evidence[keep], strict=True)]


def pedestrian_comparison(ids, scratch):
    from analyze_vehicle_errors import traced_matcher
    from audit_remaining_pedestrian_misses import MODE, SCORE_REPORT, trace_frame
    from evaluate_added_pedestrians import CAMERA, SOURCE, counts_for, metrics, prepare_split
    from evaluate_pedestrian_cyclist_conflicts import MARGIN_REPORT, cyclist_support
    from evaluate_pedestrian_score_margin import RULE_FIELDS, relaxed_candidates, score_gate_inputs
    from evaluate_three_class_holdout import load_split

    nms_path = SOURCE/'comparison.json'
    conflict_path = SCORE_REPORT.with_name('cyclist_conflicts.json')
    comparison, scores, margin, conflicts = (
        json.loads(path.read_text()) for path in (nms_path, SCORE_REPORT, MARGIN_REPORT, conflict_path))
    if (margin['nms_comparison_sha256'] != digest(nms_path)
            or margin['point_filter_sha256'] != digest(SCORE_REPORT)
            or conflicts['score_margin_sha256'] != digest(MARGIN_REPORT)
            or comparison['inputs_sha256']['holdout_camera_cache'] != digest(CAMERA/'holdout.json')):
        raise ValueError('Pedestrian comparison sources differ from the evaluated inputs')
    published = margin['holdout']['rules']['no_extra_fp']
    rule = tuple(published['rule'][field] for field in RULE_FIELDS)
    conflict = conflicts['holdout']['rules']['no_extra_fp']
    base = scores['holdout']['modes'][MODE]
    threshold = base['rule']['fused_score_min']
    if rule != (.025, 'near', 0., 'added') or threshold != .70:
        raise ValueError('Unexpected thresholds in pedestrian comparison')
    policies = comparison['combined_policies']
    ped = policies['Pedestrian']
    if ped['length_blend'] != 1.:
        raise ValueError('Expected the fixed training median pedestrian length')
    frame_ids, frames, data, evaluator = prepare_split('holdout', comparison, policies, scratch)
    if ids != frame_ids or len(ids) != margin['holdout']['frames'] or len(ids) != conflicts['holdout']['frames']:
        raise ValueError('Pedestrian comparison frame list differs from the demo')
    _, predictions, _, _ = load_split('holdout', scratch/'holdout.pkl')
    camera = json.loads((CAMERA/'holdout.json').read_text())['frames']
    matcher = evaluator['compute_statistics_jit']
    reference = ('pedestrian_base', 'pedestrian_recovery')
    counts = {name: {category: np.zeros(3, dtype=int) for category in CLASSES} for name in reference}
    example_ids = {frame for frame, _ in published['new_matches']}
    expected_matches = {tuple(target) for target in published['new_matches']}
    vetoed = {(item['frame'], item['prediction_index']) for item in conflict['vetoed_boxes']}
    actual_vetoes = set()
    gained, lost = set(), set()
    tracer = traced_matcher()
    admitted = 0
    rows = {}
    for index, (frame_id, frame, prediction, (match, _, evidence, _, names)) in enumerate(zip(
            ids, frames, predictions, data['Pedestrian'][ped['length_blend']], strict=True)):
        before, gap, origins, allowed = score_gate_inputs(frame, match[2][:, -1], evidence, names, ped, threshold)
        extra = relaxed_candidates(gap, prediction['location'][:, 2], evidence, origins, allowed, rule)
        selected = np.flatnonzero(extra)
        admitted += len(selected)
        cyclist = cyclist_support(prediction['bbox'][selected], camera[frame_id])
        removed = selected[cyclist > evidence[selected]]
        actual_vetoes.update((frame_id, int(item)) for item in removed)
        extra[removed] = False
        after = before | extra
        if extra.any():
            before_trace = trace_frame(tracer, match, before)[1]
            after_trace = trace_frame(tracer, match, after)[1]
            before_matches = {target for target, (status, _) in before_trace.items() if status == 'TP'}
            after_matches = {target for target, (status, _) in after_trace.items() if status == 'TP'}
            gained.update((frame_id, target) for target in after_matches-before_matches)
            lost.update((frame_id, target) for target in before_matches-after_matches)
        for mode, keep in zip(reference, (before, after), strict=True):
            for category in CLASSES:
                entry = data[category][policies[category]['length_blend']][index][0]
                counts[mode][category] += counts_for(matcher, entry, keep)
        rows[frame_id] = (prediction, evidence, before, after)
    if (actual_vetoes != vetoed or admitted != published['admitted_boxes']
            or gained != expected_matches or lost
            or metrics(counts[reference[0]]['Pedestrian']) != base['metrics']
            or metrics(counts[reference[1]]['Pedestrian']) != conflict['after']
            or any(not np.array_equal(counts[reference[0]][category], counts[reference[1]][category])
                   for category in ('Car', 'Cyclist'))):
        raise ValueError('Demo replay did not reproduce the evaluated pedestrian comparison')
    return rows, example_ids, {frame for frame, _ in vetoed}, {
        'comparison_frames': len(ids), 'source_sha256': digest(conflict_path),
        **{name: {category: metrics(values) for category, values in result.items()}
           for name, result in counts.items()},
    }


def drive_sequence(ids, limit):
    """Pick the densest run of consecutive samples from a single KITTI drive."""
    numbers = [int(x) for x in (MAPPING/'train_rand.txt').read_text().strip().split(',')]
    rows = [line.split() for line in (MAPPING/'train_mapping.txt').read_text().splitlines()]
    lookup = {f'{index:06d}': (rows[value - 1][1], int(rows[value - 1][2])) for index, value in enumerate(numbers)}
    grouped = {}
    for frame in ids:
        drive, raw = lookup[frame]
        grouped.setdefault(drive, []).append((raw, frame))
    best = None
    for drive, items in grouped.items():
        items.sort()
        gaps = np.diff([raw for raw, _ in items])
        if len(items) < 10:
            continue
        score = (len(items), -float(np.median(gaps)))
        if best is None or score > best[0]:
            best = (score, drive, items)
    if best is None:
        raise ValueError('No drive in this split has ten consecutive samples')
    _, drive, items = best
    return drive, items[:limit]


def annotate_tracks(records, sequence, key):
    """Attach track ids, speeds and BEV trails to one mode of the demo records."""
    tracker = Tracker(**TRACKER_PARAMETERS)
    by_id = {record['id']: record for record in records}
    seen, lengths = set(), {}
    continued = observed = 0
    for raw, frame in sequence:
        items = by_id[frame][key]
        boxes = np.asarray([item['lidar_box'] for item in items], dtype=float).reshape(-1, 7)
        classes = [CLASSES[item['category']] for item in items]
        active = tracker.step(boxes, classes, frame_id=raw)
        lookup = {}
        for position, item in enumerate(items):
            lookup.setdefault(tuple(np.round(item['lidar_box'], 4)), position)
        fresh = {track.id for track in active} - seen
        seen |= {track.id for track in active}
        observed += len(active)
        continued += len(active) - len(fresh)
        for track in active:
            lengths[track.id] = max(lengths.get(track.id, 0), track.hits)
            position = lookup.get(tuple(np.round(track.box, 4)))
            if position is None:
                continue
            trail = np.asarray([[x, y, 0.] for _, x, y in track.history[-20:]], dtype=float)
            items[position]['track'] = int(track.id)
            items[position]['speed'] = round(float(np.hypot(*track.velocity)), 1)
            items[position]['trail'] = np.round(bev_coordinate(trail, 440, 380), 1).tolist()
    values = np.asarray(list(lengths.values()), dtype=float)
    return {
        'tracks': len(lengths),
        'frames_with_tracks': sum(1 for record in records if any('track' in item for item in record.get(key, []))),
        'median_observed_frames': float(np.median(values)) if len(values) else 0.,
        'longest_track_frames': int(values.max()) if len(values) else 0,
        'association_rate': round(continued / observed, 4) if observed else 0.,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path, default=REPORTS/'perception_demo')
    parser.add_argument('--pedestrian-comparison', action='store_true', help='Include validated offline pedestrian modes')
    parser.add_argument('--pedestrian-ranking', action='store_true', help='Use the evaluated pedestrian ranking checkpoint')
    parser.add_argument('--lane-overlay', action='store_true', help='Add classical lane candidates to the same KITTI images')
    parser.add_argument('--tracking', type=int, default=0,
                        help='Append this many consecutive frames of one drive with track ids')
    args = parser.parse_args()
    output = args.output.resolve()
    if output.parent != REPORTS or output.exists():
        parser.error('Use a new child directory of the local report root')
    if args.lane_overlay:
        sys.path.insert(0, str(ROOT))
        from src.models.lane_geometry import detect_lane_geometry

    raw = PREDICTED.read_bytes()
    predictions = pickle.loads(raw)
    manifest = json.loads(PREDICTED.with_name('inference.json').read_text())
    incoming = json.loads(PREDICTED.with_name('comparison.json').read_text())
    with (DATA/'kitti_infos_holdout.pkl').open('rb') as file:
        infos = pickle.load(file)
    ids = (DATA/'ImageSets/holdout.txt').read_text().split()
    sha = hashlib.sha256(raw).hexdigest()
    if (sha != incoming['predictions_sha256'] or ids != manifest['frame_ids'] or len(set(ids)) != len(ids)
            or ids != [row['frame_id'] for row in predictions]
            or ids != [row['point_cloud']['lidar_idx'] for row in infos]):
        raise ValueError('Stored PointPillars predictions do not match holdout records')
    if not (REPORTS/'lane_detection_current/index.html').is_file():
        raise ValueError('Missing lane report')
    audit = json.loads(AUDIT.read_text()) if AUDIT.is_file() else None
    balance = json.loads(BALANCE.read_text()) if audit and BALANCE.is_file() else None
    cyclist = json.loads(CYCLIST_RECALL.read_text()) if balance and CYCLIST_RECALL.is_file() else None
    if cyclist and not cyclist['accepted_for_demo']:
        cyclist = None
    if audit and audit['holdout_predictions_sha256'] != sha:
        raise ValueError('Camera filter audit uses different PointPillars predictions')
    if balance and balance['holdout_predictions_sha256'] != sha:
        raise ValueError('Combined score audit uses different PointPillars predictions')
    if cyclist and cyclist['holdout_predictions_sha256'] != sha:
        raise ValueError('Cyclist recall audit uses different PointPillars predictions')
    cached = json.loads(AUDIT.with_name('holdout.json').read_text()) if audit else None
    if cached and (cached['weights_sha256'] != digest(WEIGHTS) or list(cached['frames']) != ids):
        raise ValueError('Camera filter audit uses different camera weights or frame IDs')
    if not cached:
        from ultralytics import YOLO

        detector = YOLO(str(WEIGHTS))
        if detector.names != dict(enumerate(CLASSES)):
            raise ValueError('Unexpected YOLO class mapping')
    if balance:
        from analyze_three_class_pedestrians import training_dimensions
        dimensions = training_dimensions(ids)
    ranking_report = None
    if args.pedestrian_ranking:
        if not balance or not cached:
            raise ValueError('Pedestrian ranking requires the evaluated camera and fusion data')
        ranking_report, ranking_model, ranking_candidates, box_fit = load_pedestrian_ranker(ids)
    records = []
    example_ids = {example['frame'] for example in cyclist['recovered_examples']} if cyclist else set()
    with TemporaryDirectory(dir=REPORTS, prefix='.perception-') as temporary:
        workspace = Path(temporary)
        pedestrian_rows, recovered, conflicts, pedestrian_metrics = {}, set(), set(), None
        if args.pedestrian_comparison:
            if not balance or not cached:
                raise ValueError('The pedestrian comparison requires the evaluated fusion and camera recordings')
            pedestrian_rows, recovered, conflicts, pedestrian_metrics = pedestrian_comparison(ids, workspace)
            from evaluate_three_class_holdout import resize_pedestrians

        examples = example_ids | recovered | conflicts
        indexes = list(dict.fromkeys(select_frames(infos)+[i for i, frame in enumerate(ids) if frame in examples]))
        sequence = []
        if args.tracking:
            tracking_drive, sequence = drive_sequence(ids, args.tracking)
            position = {frame: index for index, frame in enumerate(ids)}
            indexes = list(dict.fromkeys(indexes + [position[frame] for _, frame in sequence]))
        stage = workspace/'report'
        stage.mkdir()
        lane_configuration = {}

        def build_record(index):
            frame = ids[index]
            rgb = DATA/'training/image_2'/f'{frame}.png'
            lidar = DATA/'training/velodyne'/f'{frame}.bin'
            calib = module.Calibration(str(DATA/'training/calib'/f'{frame}.txt'))
            image = cv2.imread(str(rgb))
            if image is None:
                raise OSError(f'Invalid KITTI image {frame}')
            h, w = image.shape[:2]
            if (h, w) != tuple(infos[index]['image']['image_shape']):
                raise ValueError(f'Image dimensions differ from calibrated KITTI frame {frame}')
            if cached:
                yolo = cached['frames'][frame]
            else:
                boxes = detector.predict(source=image, imgsz=768, conf=.10, iou=.7, device='cpu', verbose=False)[0].boxes
                yolo = [{'category': int(label), 'score': float(score), 'bbox': coords}
                        for label, score, coords in zip(boxes.cls.tolist(), boxes.conf.tolist(), boxes.xyxy.tolist(), strict=True)]
            shutil.copyfile(rgb, stage/f'{frame}.png')
            save_image(stage/f'{frame}-bev.png', background_bev(lidar))
            pointpillars = read_detections(predictions[index], calib, w, h)
            if audit:
                add_camera_filters(pointpillars, predictions[index], yolo, audit['policies'])
            record = {'id': frame, 'width': w, 'height': h, 'image_sha256': digest(rgb),
                      'yolo': yolo, 'pointpillars': pointpillars, 'cyclist_review_example': frame in example_ids}
            if args.lane_overlay:
                lane = detect_lane_geometry(image)
                record['lane_candidates'] = [line['points'] for line in lane['lines']]
                lane_configuration.update(lane['configuration'])
            if balance:
                record['balanced'] = balanced_detections(
                    predictions[index], infos[index], yolo, calib, w, h, dimensions, balance['policies'])
            if ranking_report:
                optimized = ranked_pedestrian_detections(
                    predictions[index], ranking_candidates[index], infos[index], yolo, lidar, calib,
                    w, h, dimensions, ranking_model, ranking_report['selected_on_validation'], box_fit,
                    ranking_report['surface_parameters'], ranking_report.get('silhouette_parameters'))
                other_detections = [item for item in record['balanced']
                                    if CLASSES[item['category']] != 'Pedestrian']
                record['pedestrian_ranking'] = [*other_detections, *optimized]
            if cyclist:
                record['cyclist_recall'] = balanced_detections(
                    predictions[index], infos[index], yolo, calib, w, h, dimensions, cyclist['policies'])
            if pedestrian_metrics:
                prediction, evidence, before, after = pedestrian_rows[frame]
                adjusted = resize_pedestrians(prediction, infos[index], dimensions, (0., 0., 1.))
                projected = read_detections(adjusted, calib, w, h)
                for name, keep in (('pedestrian_base', before), ('pedestrian_recovery', after)):
                    record[name] = [
                        {**projected[i], 'camera_match': bool(evidence[i] > 0.), 'recovered': bool(not before[i])}
                        for i in np.flatnonzero(keep)
                    ]
                if frame in recovered:
                    record['pedestrian_review'] = '行人补检'
                elif frame in conflicts:
                    record['pedestrian_review'] = '类别冲突'
            cloud_points = np.fromfile(lidar, dtype=np.float32).reshape(-1, 4)
            clouds, cloud_lookup = [], {}
            for mode_items in list(record.values()):
                if not isinstance(mode_items, list):
                    continue
                for item in mode_items:
                    if not isinstance(item, dict) or 'lidar_box' not in item:
                        continue
                    cloud_key = tuple(np.round(item['lidar_box'], 4))
                    if cloud_key not in cloud_lookup:
                        cloud_lookup[cloud_key] = len(clouds)
                        clouds.append(box_cloud(cloud_points, item['lidar_box']))
                    item['cloud'] = cloud_lookup[cloud_key]
            record['clouds'] = clouds
            print(f'[demo] KITTI {frame} · {len(yolo)} YOLO · {len(predictions[index]["name"])} PointPillars', flush=True)
            return record

        for index in indexes:
            records.append(build_record(index))
        if any({item['category'] for row in records for item in row[name]} != set(range(len(CLASSES)))
               for name in ('yolo', 'pointpillars')):
            raise ValueError('The displayed predictions must cover all three classes in both models')
        tracking = None
        if args.tracking:
            by_id = {record['id']: record for record in records}
            for order, (_, frame) in enumerate(sequence):
                by_id[frame]['track_seq'] = order
            tracking_key = ('pedestrian_ranking' if ranking_report else 'balanced' if balance
                            else 'camera_supported' if audit else 'pointpillars')
            tracking = {'drive': tracking_drive, 'mode': tracking_key,
                        'frames': [frame for _, frame in sequence],
                        'parameters': TRACKER_PARAMETERS,
                        **annotate_tracks(records, sequence, tracking_key)}
        packet = {'split': 'KITTI holdout', 'classes': CLASSES, 'models': {
            'yolo': {'weights': str(WEIGHTS.relative_to(ROOT)), 'sha256': digest(WEIGHTS), 'device': 'cpu', 'imgsz': 768},
            'pointpillars': {'predictions_sha256': sha, 'device': manifest['device'], 'epoch': 80},
            }, 'minimum_score': .10, 'camera_filter_available': audit is not None,
            'balanced_available': balance is not None, 'cyclist_recall_available': cyclist is not None,
            'pedestrian_comparison': pedestrian_metrics,
            'frames': records}
        if ranking_report:
            packet['pedestrian_ranking'] = {
                'holdout': ranking_report['holdout'],
                'checkpoint_sha256': ranking_report['checkpoint_sha256'],
                'box_fit_sha256': ranking_report['box_fit_sha256'],
                'surface_fit_sha256': ranking_report['surface_fit_sha256'],
            }
            if 'silhouette_fit_sha256' in ranking_report:
                packet['pedestrian_ranking']['silhouette_fit_sha256'] = ranking_report['silhouette_fit_sha256']
        if args.lane_overlay:
            packet['lane_overlay'] = {
                'method': 'classical_lane_geometry',
                'configuration': lane_configuration,
                'coordinate_space': 'native_front_camera_pixels',
                'frames': len(records),
                'frames_with_candidates': sum(bool(record['lane_candidates']) for record in records),
                'candidate_count': sum(len(record['lane_candidates']) for record in records),
            }
        if tracking:
            packet['tracking'] = tracking
        data = json.dumps(packet, allow_nan=False, separators=(',', ':'))
        (stage/'data.json').write_text(data+'\n', encoding='utf-8')
        page = TEMPLATE.read_text(encoding='utf-8').replace('<!-- DEMO_DATA -->', data)
        if (REPORTS/'perception_miss_review/index.html').is_file():
            page = page.replace('<!-- MISS_REVIEW_LINK -->',
                                '<a href="../perception_miss_review/index.html">查看漏检复核 ↗</a>')
        if pedestrian_metrics and (REPORTS/'pedestrian_score_review/index.html').is_file():
            page = page.replace('<!-- PEDESTRIAN_REVIEW_LINK -->',
                                '<a href="../pedestrian_score_review/index.html">查看行人门槛复核 ↗</a>')
        (stage/'index.html').write_text(page, encoding='utf-8')
        stage.rename(output)
    print(output)


if __name__ == '__main__':
    main()
