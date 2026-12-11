"""Compare frozen lane methods on a labeled set of new road clips."""
import argparse
from collections import Counter, defaultdict
import json
from pathlib import Path
from tempfile import TemporaryDirectory

import cv2
import numpy as np
import torch
from ultralytics import YOLO

from audit_lane_ceiling import additional_camera_views, paint_support, snap_to_paint, variants
from evaluate_clrernet_paint_trim import supported_fragments
from evaluate_clrernet_vehicle_mask import VEHICLES, mask_vehicles, remove_occluded
from evaluate_lane_holdout import ROOT, counts, digest, dump, metrics, rasterize
from evaluate_lane_release import REPORTS
from prepare_pointpainting_labels import DEFAULT_SEG_WEIGHTS
from review_lane_bev_overlay import draw, panel
from run_clrernet_cpu import WEIGHTS, load_model
from src.models.lane_geometry import detect_lane_geometry
from train_visible_lane_segments import (add_local_appearance, decode, extract, head_model, probabilities,
                                         read_road_group, score)


def render(image, references, predictions, frame):
    sections = [(f'{frame} | Reference', [{'points': pair} for pair in references], (215, 140, 235)),
                ('CLRerNet with paint check', predictions['clrernet'], (80, 225, 245)),
                ('Visible segment head', predictions['segmentation_head'], (80, 225, 245))]
    if 'segmentation_reference' in predictions:
        sections.insert(2, ('Reference segment head', predictions['segmentation_reference'], (80, 225, 245)))
    else:
        sections.insert(1, ('Geometry default', predictions['geometry'], (80, 225, 245)))
    return np.hstack([panel(draw(image, lines, color), title)
                      for title, lines, color in sections])


def compare(rows, model, heads, vehicle_model, classes, paint_repair):
    frames, totals, clips, images = {}, defaultdict(Counter), defaultdict(lambda: defaultdict(Counter)), []
    for row in rows:
        image = row['pixels']
        mask, _ = mask_vehicles(vehicle_model, image, classes)
        lightness = cv2.cvtColor(image, cv2.COLOR_BGR2HLS)[:, :, 1].astype(np.float32)
        original = variants(model, vehicle_model, classes, image, vehicle_mask=mask)
        lanes = additional_camera_views(model, image)['road_focus']
        focused = remove_occluded([snap_to_paint(part, lightness) for lane in lanes
                                   for part in supported_fragments(lane, lightness, 8, 8)], mask)
        features = extract(model.backbone, image)
        predictions = {'geometry': detect_lane_geometry(image)['lines'],
                       'clrernet': original['original_short_gap_snap_support_75'],
                       'clrernet_road_focus': [line for line in focused if paint_support(line, lightness) >= .60]}
        for name, (head, threshold, local_appearance, pyramid) in heads.items():
            encoded = extract(model.backbone, image, local_appearance, model.neck) if pyramid else features
            if local_appearance and not pyramid:
                encoded = add_local_appearance(features, image)
            chance, = probabilities(head, [encoded])
            predictions[name] = [{'points': segment} for segment in decode(chance, threshold)]
        if paint_repair:
            candidates = remove_occluded([snap_to_paint(part, lightness)
                                          for line in predictions['segmentation_head']
                                          for part in supported_fragments(line, lightness, 8, 4)], mask)
            paint = [line for line in candidates if paint_support(line, lightness) >= .75]
            predictions['segmentation_paint'] = paint
            predictions['clrernet_with_paint_fallback'] = predictions['clrernet'] or paint
        frame = row['frame']
        measured = {name: counts(rasterize(line['points'] for line in lines), row['reference'])
                    for name, lines in predictions.items()}
        for name, values in measured.items():
            totals[name].update(values)
            clips[row['clip']][name].update(values)
        frames[frame] = {'clip': row['clip'], 'metrics': measured, 'predictions': predictions}
        images.append(render(image, row['lines'], predictions, frame))
        print(f'{frame} compared', flush=True)
    return {'metrics': {name: metrics(values) for name, values in totals.items()}, 'frames': frames,
            'clips': {clip: {name: metrics(values) for name, values in methods.items()}
                      for clip, methods in clips.items()}}, np.vstack(images)


def read_head(trained, rows):
    archive = json.loads((trained/'report.json').read_bytes())
    saved = torch.load(trained/'head.pt', weights_only=True, map_location='cpu')
    local_appearance = saved.get('local_appearance', False)
    pyramid = saved.get('pyramid', False)
    if (digest(trained/'head.pt') != archive['head_sha256'] or saved['backbone_sha256'] != digest(WEIGHTS)
            or saved['threshold'] != archive['selected']['threshold'] or saved['epoch'] != archive['selected']['epoch']
            or local_appearance != archive.get('local_appearance', False) or pyramid != archive.get('pyramid', False)):
        raise ValueError('Model does not match its frozen training report')
    seen = set(archive['training_source_sha256'])
    for group in archive['validation_source_sha256'].values():
        seen.update(group)
    seen_clips = set(archive.get('training_clips', [])) | set(archive.get('validation_clips', []))
    if seen & {row['source_sha256'] for row in rows} or seen_clips & {row['clip'] for row in rows}:
        raise ValueError('A comparison image or clip was used to train or select the segmentation head')
    head = head_model(local_appearance, pyramid)
    head.load_state_dict(saved['state_dict'], strict=True)
    return (head, saved['threshold'], local_appearance, pyramid), archive


def compare_heads(group, model, heads):
    options = {(local_appearance, pyramid) for _, _, local_appearance, pyramid in heads.values()}
    encoded = {(appearance, pyramid): [extract(model.backbone, row['pixels'], appearance,
                                               model.neck if pyramid else None) for row in group]
               for appearance, pyramid in options}
    scored = {name: score(group, probabilities(head, encoded[local_appearance, pyramid]), threshold)
              for name, (head, threshold, local_appearance, pyramid) in heads.items()}
    return {field: {name: value[field] for name, value in scored.items()} for field in ('metrics', 'frames')}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--data', type=Path, required=True)
    parser.add_argument('--trained', type=Path, required=True)
    parser.add_argument('--reference-trained', type=Path, help='Compare a second frozen head using the same images')
    parser.add_argument('--compare-paint-repair', action='store_true')
    parser.add_argument('--heads-only', action='store_true', help='Score frozen segmentation heads without rerunning detectors')
    args = parser.parse_args()
    data, output, trained = (path.resolve() for path in (args.data, args.output, args.trained))
    if output.parent != REPORTS or output.exists() or not data.is_relative_to(ROOT) or trained.parent != REPORTS:
        parser.error('Use Song inputs and a new road_training output')
    if args.heads_only and args.compare_paint_repair:
        parser.error('Paint repair uses the detector branch')
    torch.set_num_threads(4)
    cv2.setNumThreads(2)
    model, _ = load_model()
    model.backbone.model.out_indices = (1, 2, 3, 4, 5)
    if not args.heads_only:
        vehicle_model = YOLO(str(DEFAULT_SEG_WEIGHTS))
        classes = [index for index, name in vehicle_model.names.items() if name in VEHICLES]
    rows = read_road_group(data)
    head, archive = read_head(trained, rows)
    heads = {'segmentation_head': head}
    extra = {}
    if args.reference_trained is not None:
        reference = args.reference_trained.resolve()
        if reference.parent != REPORTS:
            parser.error('Reference weights must be in road_training')
        heads['segmentation_reference'], reference_archive = read_head(reference, rows)
        extra = {'reference_training_report_sha256': digest(reference/'report.json'),
                 'reference_head_sha256': reference_archive['head_sha256']}
    manifest = digest(data/'manifest.json')
    labels = digest(data/'annotations.json')
    groups = {}
    with TemporaryDirectory(dir=REPORTS) as directory:
        stage = Path(directory)/output.name
        stage.mkdir()
        for lighting in sorted({row['lighting'] for row in rows}):
            group = [row for row in rows if row['lighting'] == lighting]
            if args.heads_only:
                groups[lighting] = compare_heads(group, model, heads)
                print(f'{lighting}: {len(group)} images compared', flush=True)
                continue
            results, cards = compare(group, model, heads, vehicle_model, classes, args.compare_paint_repair)
            groups[lighting] = results
            if not cv2.imwrite(str(stage/f'{lighting}.jpg'), cards):
                raise OSError(f'Cannot write {lighting} comparison')
        report = {'manifest_sha256': manifest, 'annotations_sha256': labels,
                  'training_report_sha256': digest(trained/'report.json'), 'head_sha256': archive['head_sha256'],
                  'clrernet_sha256': digest(WEIGHTS),
                  **extra, 'scope': 'Image-only and per-frame. Fixed parameters, single-reviewer annotations '
                           'traced before inference.', 'groups': groups}
        if not args.heads_only:
            report['vehicle_mask_sha256'] = digest(DEFAULT_SEG_WEIGHTS)
        (stage/'report.json').write_text(dump(report))
        stage.rename(output)
    print(dump({name: group['metrics'] for name, group in groups.items()}), end='')


if __name__ == '__main__':
    main()
