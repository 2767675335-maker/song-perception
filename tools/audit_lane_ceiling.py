"""Compare paint refinement variants and measure their maximum matchable recall."""
import argparse
from collections import Counter, defaultdict
from hashlib import sha256
import json
import math
from pathlib import Path
from tempfile import TemporaryDirectory

import cv2
import numpy as np
import torch
from ultralytics import YOLO

from evaluate_clrernet_paint_trim import supported_fragments
from evaluate_clrernet_vehicle_mask import VEHICLES, mask_vehicles, remove_occluded
from evaluate_lane_holdout import (
    OUTPUT as DEVELOPMENT, digest, dump, lane_matches, match_counts, metrics, rasterize, read_manifest,
)
from evaluate_lane_release import REPORTS, TARGET_F1
from prepare_pointpainting_labels import DEFAULT_SEG_WEIGHTS
from review_lane_bev_overlay import draw, panel
from run_clrernet_cpu import WEIGHTS, load_model, predict
from src.models.lane_geometry import detect_lane_geometry
from src.models.lane_row_anchors import add_novel_lanes


CONTROLS = {'baseline': (8, 14, False), 'short_gap': (8, 4, False),
            'medium_gap': (8, 8, False), 'contrast_12': (12, 14, False),
            'contrast_16': (16, 14, False), 'snap': (8, 14, True),
            'short_gap_snap': (8, 4, True), 'medium_gap_snap': (8, 8, True)}
MODES = ('original', 'flip')
RECIPES = {f'{mode}_{label}': (mode, contrast, gap, snap) for mode in MODES
           for label, (contrast, gap, snap) in CONTROLS.items()}
SUPPORT_FILTERS = {
    f'{base}_support_{round(100 * fraction)}': (base, fraction)
    for base in ('original_medium_gap', 'original_short_gap_snap', 'original_medium_gap_snap')
    for fraction in (.45, .60, .75)
}
CAMERA_VIEWS = {'wider_context': (.18, 0., 1.), 'road_focus': (.35, 0., 1.),
                'center_zoom': (.25, .14, .86), 'left_zoom': (.25, 0., .76),
                'right_zoom': (.25, .24, 1.)}


def light_profiles(points, lightness):
    tangent = np.gradient(points, axis=0)
    normal = tangent[:, ::-1] * np.array([-1., 1.], np.float32)
    normal /= np.linalg.norm(normal, axis=1, keepdims=True).clip(min=.01)
    offsets = np.arange(-11, 12, dtype=np.float32)
    x, y = (points[:, None, :] + normal[:, None, :] * offsets[None, :, None]).transpose(2, 0, 1)
    return normal, cv2.remap(lightness, x, y, cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)


def paint_support(fragment, lightness):
    """Fraction of samples brighter than both the near and far shoulders."""
    _, profiles = light_profiles(np.asarray(fragment['points'], np.float32), lightness)
    center = profiles[:, 9:14].max(axis=1)
    left = profiles[:, 1:6].mean(axis=1)
    right = profiles[:, 17:22].mean(axis=1)
    return float(np.mean(center - np.maximum(left, right) >= 8))


def snap_to_paint(fragment, lightness):
    """Move a fragment within ±5 px toward a locally supported bright ridge."""
    line = np.asarray(fragment['points'], dtype=np.float32)
    normal, profiles = light_profiles(line, lightness)
    offsets = np.arange(-5, 6)
    support = np.stack([profiles[:, 11 + s] - np.maximum(profiles[:, 5 + s], profiles[:, 17 + s])
                        for s in offsets], axis=1)
    best = np.argmax(support - 1.5 * np.abs(offsets), axis=1)
    shifts = np.where(support[np.arange(len(line)), best] >= 8, offsets[best], 0).astype(np.float32)
    shifts = cv2.blur(shifts[None, :], (9, 1)).ravel()
    adjusted = line + normal * shifts[:, None]
    bounds = np.asarray(lightness.shape[::-1]) - 1
    return {**fragment, 'points': adjusted.clip(0, bounds).tolist()}


def variants(model, segmenter, classes, image, vehicle_mask=None):
    original = predict(model, image, with_confidence=True)
    flip = [{**line, 'points': [[image.shape[1] - 1 - x, y] for x, y in line['points']]}
            for line in predict(model, cv2.flip(image, 1), with_confidence=True)]
    pools = {'original': original, 'flip': add_novel_lanes(original, flip, image.shape[:2])}
    mask = vehicle_mask if vehicle_mask is not None else mask_vehicles(segmenter, image, classes)[0]
    lightness = cv2.cvtColor(image, cv2.COLOR_BGR2HLS)[:, :, 1].astype(np.float32)
    result = {}
    for name, (mode, contrast, gap, snap) in RECIPES.items():
        fragments = [part for line in pools[mode]
                     for part in supported_fragments(line, lightness, contrast, gap)]
        if snap:
            fragments = [snap_to_paint(fragment, lightness) for fragment in fragments]
        result[name] = remove_occluded(fragments, mask)
    support = {name: [paint_support(line, lightness) for line in result[name]]
               for name in {base for base, _ in SUPPORT_FILTERS.values()}}
    for name, (base, fraction) in SUPPORT_FILTERS.items():
        result[name] = [line for line, strength in zip(result[base], support[base], strict=True)
                        if strength >= fraction]
    return result


def additional_camera_views(model, image):
    width = image.shape[1]
    config = model.bbox_head.test_cfg
    original_crop = config.cut_height
    views = {}
    try:
        for name, (crop, start, end) in CAMERA_VIEWS.items():
            config.cut_height = round(crop * config.ori_img_h)
            left, right = round(start * width), round(end * width)
            views[name] = [{**line, 'points': [[x + left, y] for x, y in line['points']]}
                           for line in predict(model, image[:, left:right], with_confidence=True)]
    finally:
        config.cut_height = original_crop
    return views


def expanded_variants(model, segmenter, classes, image, camera_views=False, *, vehicle_mask=None):
    mask = vehicle_mask if vehicle_mask is not None else mask_vehicles(segmenter, image, classes)[0]
    result = variants(model, segmenter, classes, image, vehicle_mask=mask)
    config = model.bbox_head.test_cfg
    default_threshold = config.conf_threshold
    hls = cv2.cvtColor(image, cv2.COLOR_BGR2HLS)
    lightness = hls[:, :, 1].astype(np.float32)
    hls[:, :, 1] = cv2.createCLAHE(clipLimit=2., tileGridSize=(8, 8)).apply(hls[:, :, 1])
    enhanced = cv2.cvtColor(hls, cv2.COLOR_HLS2BGR)
    try:
        config.conf_threshold = .15
        low_confidence = predict(model, image, with_confidence=True)
        low_flip = [{**line, 'points': [[image.shape[1] - 1 - x, y] for x, y in line['points']]}
                    for line in predict(model, cv2.flip(image, 1), with_confidence=True)]
        config.conf_threshold = default_threshold
        enhanced_input = predict(model, enhanced, with_confidence=True)
    finally:
        config.conf_threshold = default_threshold
    sources = {'low_confidence': low_confidence, 'low_flip': low_flip,
               'local_contrast': enhanced_input, 'geometry': detect_lane_geometry(image)['lines']}
    if camera_views:
        sources.update(additional_camera_views(model, image))
    for source, lanes in sources.items():
        for gap in (4, 8):
            fragments = [snap_to_paint(fragment, lightness) for lane in lanes
                         for fragment in supported_fragments(lane, lightness, 8, gap)]
            visible = remove_occluded(fragments, mask)
            scores = [paint_support(line, lightness) for line in visible]
            # Save each confidence level independently to distinguish actual outputs from candidate coverage.
            for threshold in (0, .60, .75, .85):
                result[f'{source}_gap{gap}_support{round(100 * threshold)}'] = [
                    line for line, score in zip(visible, scores, strict=True) if score >= threshold]
    return result


def evaluate(model, segmenter, classes, folder, entries, label_path, manifest,
             keep_images=False, expand=False, camera_views=False, extra_candidates=None):
    annotations = json.loads(label_path.read_bytes())
    labels = annotations['frames']
    if (annotations['manifest_sha256'] != manifest or {row['frame'] for row in entries} != set(labels)
            or not all(row['reviewed'] is True for row in labels.values())):
        raise ValueError('Mismatched or incomplete annotation')
    totals, rows, views = defaultdict(Counter), {}, {}
    for entry in entries:
        frame = entry['frame']
        path = folder / entry['image']
        image = cv2.imread(str(path))
        if image is None or digest(path) != entry['image_sha256']:
            raise ValueError(f'Image fingerprint mismatch: {frame}')
        reference = rasterize(labels[frame]['lines'])
        if len(reference) != len(labels[frame]['lines']):
            raise ValueError(f'Too-short reference: {frame}')
        prediction = (expanded_variants(model, segmenter, classes, image, camera_views)
                      if expand else variants(model, segmenter, classes, image))
        if extra_candidates is not None:
            prediction.update(extra_candidates[frame])
        union, variants_by_index = {}, {}
        for name, lines in prediction.items():
            indices = []
            for mask in rasterize(line['points'] for line in lines):
                key = sha256(mask.tobytes()).digest()
                index, _ = union.setdefault(key, (len(union), mask))
                indices.append(index)
            variants_by_index[name] = indices
        hits = lane_matches([mask for _, mask in union.values()], reference)
        measured = {name: match_counts(hits[indices]) for name, indices in variants_by_index.items()}
        measured['candidate_union_oracle'] = match_counts(hits)
        for name, count in measured.items():
            totals[name].update(count)
        rows[frame] = measured
        if keep_images:
            views[frame] = (image, labels[frame]['lines'], prediction)
    oracle = totals.pop('candidate_union_oracle')
    maximum_matches = oracle['tp']
    reference_count = maximum_matches + oracle['fn']
    if not reference_count:
        raise ValueError('Expected positive markings to estimate recall')
    report = {'manifest_sha256': manifest, 'annotations_sha256': digest(label_path),
              'metrics': {name: metrics(count) for name, count in totals.items()},
              'candidate_union_oracle': metrics({'tp': maximum_matches, 'fp': 0, 'fn': oracle['fn']}),
              'frames': rows}
    return report, views


def operating_point(table, selected):
    chosen = table['metrics'][selected]
    reference = chosen['tp'] + chosen['fn']
    required = math.floor(TARGET_F1 * reference / (2 - TARGET_F1) + 1e-9) + 1
    fp_budget = math.ceil(2 * chosen['tp'] / TARGET_F1 - chosen['tp'] - reference - 1e-9) - 1
    return {'target_f1': TARGET_F1, 'segments': reference, 'minimum_true_matches_at_zero_fp': required,
            'comparison': 'greater_than', 'additional_true_matches': max(0, required - chosen['tp']),
            'maximum_fp_at_current_tp': fp_budget if fp_budget >= 0 else None}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', required=True, type=Path)
    parser.add_argument('--expand-candidates', action='store_true')
    parser.add_argument('--camera-views', action='store_true', help='Add five cropped camera views to the expanded pool')
    args = parser.parse_args()
    output = args.output.resolve()
    if output.parent != REPORTS or output.exists():
        parser.error('Use a new directory under outputs/road_training')
    torch.set_num_threads(4)
    cv2.setNumThreads(2)
    model, _ = load_model()
    segmenter = YOLO(str(DEFAULT_SEG_WEIGHTS))
    classes = [index for index, name in segmenter.names.items() if name in VEHICLES]
    if {segmenter.names[index] for index in classes} != VEHICLES:
        raise ValueError('Unexpected vehicle segmentation classes')
    entries, manifest = read_manifest()
    expand = args.expand_candidates or args.camera_views
    dev, _ = evaluate(model, segmenter, classes, DEVELOPMENT / 'blind', entries,
                      DEVELOPMENT / 'annotations_assistant_audit_v2.json', manifest,
                      expand=expand, camera_views=args.camera_views)
    order = sorted(dev['metrics'],
                   key=lambda name: (dev['metrics'][name]['f1'] or 0,
                                     dev['metrics'][name]['precision'] or 0), reverse=True)
    selected = order[0]
    print(f'Development-selected variant: {selected}', flush=True)
    rooms = {}
    with TemporaryDirectory(dir=REPORTS) as stage:
        result = Path(stage) / output.name
        result.mkdir()
        for lighting in ('day', 'night'):
            folder = REPORTS / f'lane_release_{lighting}_roads'
            manifest_path = folder / 'manifest.json'
            data = json.loads(manifest_path.read_bytes())
            table, views = evaluate(model, segmenter, classes, folder, data['frames'],
                                    folder / 'annotations.json', digest(manifest_path), keep_images=True,
                                    expand=expand, camera_views=args.camera_views)
            table['gap_to_target'] = operating_point(table, selected)
            expected = json.loads((folder / 'report.json').read_bytes())['totals']['trimmed']
            if any(table['metrics']['original_baseline'][key] != expected[key] for key in ('tp', 'fp', 'fn')):
                raise ValueError(f'Frozen baseline differs: {lighting}')
            rooms[lighting] = table
            cards = []
            for frame, (image, refs, candidates) in views.items():
                cards.append(np.hstack([
                    panel(draw(image, [{'points': line} for line in refs], (215, 140, 235)), f'{frame} | Reference'),
                    panel(draw(image, candidates['original_baseline'], (60, 245, 245)), 'Original baseline'),
                    panel(draw(image, candidates[selected], (60, 245, 245)), selected),
                ]))
            if not cv2.imwrite(str(result / f'{lighting}.jpg'), np.vstack(cards)):
                raise OSError(f'Could not save comparison: {lighting}')
        report = {'recipes': RECIPES, 'support_filters': SUPPORT_FILTERS, 'selected_on_development': selected,
                  'expanded_candidates': expand, 'camera_views': CAMERA_VIEWS if args.camera_views else {},
                  'target_f1': TARGET_F1,
                  'development': dev, 'road_samples': rooms,
                  'weights_sha256': digest(WEIGHTS), 'vehicle_weights_sha256': digest(DEFAULT_SEG_WEIGHTS),
                  'scope': 'Previously reviewed road samples. Oracle ignores unmatched candidates with ground truth '
                           'and is an upper bound only for this candidate pool.'}
        (result / 'report.json').write_text(dump(report))
        if output.exists():
            raise FileExistsError(output)
        result.rename(output)
    print(dump({name: {'baseline': row['metrics']['original_baseline'],
                       'selected': row['metrics'][selected], 'oracle': row['candidate_union_oracle'],
                       'best_seen': max(row['metrics'].items(), key=lambda item: item[1]['f1'] or 0)}
                for name, row in rooms.items()}), end='')


if __name__ == '__main__':
    main()
