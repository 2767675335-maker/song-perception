"""Extract weak paint positives from frame-level company road geometry."""
import argparse
from collections import Counter
import json
from pathlib import Path
from tempfile import TemporaryDirectory

import cv2
import numpy as np
import torch
from ultralytics import YOLO

from evaluate_clrernet_vehicle_mask import VEHICLES, mask_vehicles
from evaluate_lane_ground_motion import lightness, trim
from evaluate_lane_holdout import ROOT, SIZE, digest, dump, rasterize
from evaluate_lane_temporal_warp import SOURCE
from prepare_pointpainting_labels import DEFAULT_SEG_WEIGHTS


COLLECTIONS = {
    '0826_EM4_EMX': ('day', ('2026-08-26-16-13-35', '2026-08-26-16-18-35', '2026-08-26-16-23-35',
                            '2026-08-26-16-44-44', '2026-08-26-16-54-44', '2026-08-26-17-29-44')),
    '0907_EM4_EMX_night': ('night', tuple(f'2023-11-22-{time}-28' for time in (
        '05-18', '05-20', '05-24', '05-28', '05-34', '05-38', '05-42', '05-44',
        '05-50', '05-56', '06-02', '06-06', '06-14', '06-16', '06-22', '06-26'))),
}


def projected_dividers(document, dimensions, *, excluded_types=()):
    scale = np.asarray(SIZE) / np.asarray(dimensions)
    candidates = []
    for item in document['road_elements'].values():
        if item.get('class_name') != 'divider' or item.get('line_type_name') == 'virtual_line':
            continue
        view = item.get('visibility', {}).get('support', {}).get('per_camera', {}).get('CAM_FRONT')
        if not view:
            continue
        coordinates = np.asarray([point if point is not None else [np.nan, np.nan] for point in view['uv']])
        if not len(coordinates) or coordinates.shape != (len(view['mask']), 2):
            continue
        points = coordinates * scale
        visible = (np.asarray(view['mask'], dtype=bool) & np.isfinite(points).all(axis=1)
                   & ((points >= 0) & (points <= np.asarray(SIZE)-1)).all(axis=1)
                   & (points[:, 1] < 475))
        if excluded_types:
            # Attribute runs and the camera projection use support arc length.
            # The raw point-type array belongs to the original, unsampled geometry.
            arc = np.asarray(item.get('support_arc_length_s', ()), dtype=float)
            runs = item.get('attribute_runs', ())
            if arc.shape != visible.shape or not runs or not np.isfinite(arc).all():
                raise ValueError(f'Missing support attributes for divider {item.get("element_id")}')
            excluded = np.zeros_like(visible)
            for part in runs:
                if part['line_type'] in excluded_types:
                    excluded |= (arc >= part['s_start_m']-.001) & (arc <= part['s_end_m']+.001)
            visible &= ~excluded
        valid = np.flatnonzero(visible)
        for run in np.split(valid, np.flatnonzero(np.diff(valid) > 1)+1):
            if len(run) >= 3:
                candidates.append({'points': points[run].tolist()})
    return candidates


def known_hashes():
    locations = (*sorted((ROOT/'data/processed').glob('lane_*/manifest.json')),
                 *sorted((ROOT/'outputs/road_training').glob('lane_release_*_roads/manifest.json')))
    return {item['source_sha256'] for path in locations for item in json.loads(path.read_bytes()).get('frames', [])
            if 'source_sha256' in item and 'source_annotation_sha256' not in item}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    root = ROOT/'data/processed'
    output = args.output.resolve()
    if output.parent != root or output.exists():
        parser.error('Use a new output under Song/data/processed')
    cv2.setNumThreads(2)
    torch.set_num_threads(4)
    segmenter = YOLO(str(DEFAULT_SEG_WEIGHTS))
    classes = [index for index, name in segmenter.names.items() if name in VEHICLES]
    avoided = known_hashes()
    rows, labels, summary = [], {}, {}
    with TemporaryDirectory(dir=root) as temporary:
        staging = Path(temporary)/output.name
        staging.mkdir()
        (staging/'images').mkdir()
        for collection, (lighting, clips) in COLLECTIONS.items():
            for clip in clips:
                source = SOURCE/collection/clip
                entries = sorted((source/'result/bev/labeler_output/frame_labels').glob('frame_*.json'))
                stats = Counter()
                if entries:
                    for fraction in (.12,.24,.36,.48,.60,.72,.84,.91):
                        json_path = entries[round(fraction*(len(entries)-1))]
                        stats['sampled'] += 1
                        document = json.loads(json_path.read_bytes())
                        front = next(camera for camera in document['visibility_meta']['cameras'] if camera['channel']=='CAM_FRONT')
                        frame_path = (source/front['data_path']).resolve()
                        if not frame_path.is_relative_to(source.resolve()):
                            raise ValueError('Front image path escaped the capture')
                        sha = digest(frame_path)
                        if sha in avoided:
                            stats['duplicate'] += 1
                            continue
                        native = cv2.imread(str(frame_path))
                        if native is None:
                            raise ValueError(f'Cannot decode {frame_path}')
                        lines = projected_dividers(document, native.shape[1::-1])
                        if not lines:
                            continue
                        image = cv2.resize(native, SIZE, interpolation=cv2.INTER_AREA)
                        occupancy, _ = mask_vehicles(segmenter, image, classes)
                        parts = trim(lines, lightness(image), occupancy, 10, .73, 4)
                        unique = {}
                        for part in parts:
                            masks = rasterize([part['points']])
                            if masks:
                                unique[np.flatnonzero(masks[0]).tobytes()] = part['points']
                        accepted = list(unique.values())
                        if not accepted:
                            continue
                        key = f'V{len(rows)+1:03d}'
                        relative = f'images/{key}.png'
                        image_path = staging/relative
                        if not cv2.imwrite(str(image_path), image):
                            raise OSError(image_path)
                        rows.append({'frame': key, 'clip': clip, 'collection': collection, 'camera': 'Front_camera',
                                     'lighting': lighting, 'supervision': 'positive_only', 'source_file': frame_path.name,
                                     'source_sha256': sha, 'image': relative, 'image_sha256': digest(image_path),
                                     'source_annotation': json_path.name, 'source_annotation_sha256': digest(json_path)})
                        labels[key] = {'reviewed': True, 'lines': accepted}
                        avoided.add(sha)
                        stats['accepted_images'] += 1
                        stats['accepted_segments'] += len(accepted)
                summary[clip] = dict(stats)
                print(f'{lighting} {clip}: {dict(stats)}', flush=True)
        manifest = staging/'manifest.json'
        manifest.write_text(dump({'image_size': SIZE, 'frames': rows, 'clip_statistics': summary,
                                  'vehicle_weights_sha256': digest(DEFAULT_SEG_WEIGHTS),
                                  'selection': 'Only clips from older development data. Visible projections require '
                                               'bilateral local paint evidence. All unannotated pixels are unknown.'}))
        (staging/'annotations.json').write_text(dump({'schema': 'song_lane_holdout_labels_v1',
                                                     'manifest_sha256': digest(manifest), 'frames': labels}))
        staging.rename(output)
    print(f'Accepted {len(rows)} images with {sum(len(item["lines"]) for item in labels.values())} weak segments.')


if __name__ == '__main__':
    main()
