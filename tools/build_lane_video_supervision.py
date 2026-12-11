"""Project manual training marks into close video frames, auditing visible support."""
import argparse
import json
from pathlib import Path
from tempfile import TemporaryDirectory

import cv2
import numpy as np
import torch
from ultralytics import YOLO

from evaluate_clrernet_vehicle_mask import VEHICLES, mask_vehicles
from evaluate_lane_ground_motion import ground_homography, lightness, source_folder, transformed_lines, trim
from evaluate_lane_holdout import ROOT, SIZE, digest, dump, lane_matches, rasterize
from prepare_pointpainting_labels import DEFAULT_SEG_WEIGHTS
from train_visible_lane_segments import read_road_group


OFFSETS = (-5, 5)


def verified_projections(row, neighbor, segmenter, classes, center_mask):
    current = cv2.cvtColor(row['pixels'], cv2.COLOR_BGR2GRAY)
    nearby = cv2.cvtColor(neighbor, cv2.COLOR_BGR2GRAY)
    backward, fit = ground_homography(current, nearby, center_mask)
    if backward is None or fit['median_error_px'] > 1.25 or fit['inliers'] < 24:
        return [], fit
    forward = np.linalg.inv(backward)
    mask, _ = mask_vehicles(segmenter, neighbor, classes)
    evidence = lightness(neighbor)
    accepted = []
    for line in row['lines']:
        projected = transformed_lines([{'points': line}], forward)
        for proposal in projected:
            pieces = trim([proposal], evidence, mask, 7, .65, 4)
            projected_mask = rasterize([proposal['points']])
            eligible = [(item['points'], mask) for item in pieces for mask in rasterize([item['points']])]
            matches = lane_matches([mask for _, mask in eligible], projected_mask).any(axis=1)
            accepted.extend(points for (points, _), hit in zip(eligible, matches, strict=True) if hit)
    return accepted, fit


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--train', required=True, nargs='+', type=Path)
    parser.add_argument('--output', required=True, type=Path)
    args = parser.parse_args()
    root = ROOT/'data/processed'
    output = args.output.resolve()
    sources = [path.resolve() for path in args.train]
    if output.parent != root or output.exists() or any(not path.is_relative_to(root) for path in sources):
        parser.error('Use Song data and a new output under data/processed')
    torch.set_num_threads(4)
    cv2.setNumThreads(2)
    segmenter = YOLO(str(DEFAULT_SEG_WEIGHTS))
    classes = [index for index, name in segmenter.names.items() if name in VEHICLES]
    records, labels, audit, seen = [], {}, {}, set()
    with TemporaryDirectory(dir=root) as directory:
        staging = Path(directory)/output.name
        staging.mkdir()
        (staging/'images').mkdir()
        for folder in sources:
            for row in read_road_group(folder):
                camera = source_folder(row)
                if camera is None or row['lighting'] not in ('day', 'night') or not row['lines']:
                    continue
                files = sorted(camera.glob('*.jpeg'))
                center = [path.name for path in files].index(row['source_file'])
                if digest(files[center]) != row['source_sha256']:
                    raise ValueError(f'Manual source image changed: {row["frame"]}')
                center_mask, _ = mask_vehicles(segmenter, row['pixels'], classes)
                for offset in OFFSETS:
                    index = center + offset
                    if not 0 <= index < len(files):
                        continue
                    source = files[index]
                    delta_ms = (int(source.stem) - int(files[center].stem))/1e6
                    key = f'{row["frame"]}_{offset:+d}'
                    if not 0 < abs(delta_ms) <= 400 or key in audit:
                        raise ValueError(f'Invalid neighboring image: {source}')
                    fingerprint = digest(source)
                    if fingerprint in seen:
                        continue
                    src_image = cv2.imread(str(source))
                    if src_image is None:
                        raise ValueError(f'Cannot decode: {source}')
                    image = cv2.resize(src_image, SIZE, interpolation=cv2.INTER_AREA)
                    lines, fit = verified_projections(row, image, segmenter, classes, center_mask)
                    audit[key] = {'source_sha256': fingerprint, 'delta_ms': delta_ms,
                                  'manual_segments': len(row['lines']), 'kept_segments': len(lines), **fit}
                    if not lines:
                        continue
                    relative = f'images/{key}.png'
                    image_path = staging/relative
                    if not cv2.imwrite(str(image_path), image):
                        raise OSError(f'Cannot save {image_path}')
                    records.append({'frame': key, 'clip': row['clip'], 'lighting': row['lighting'],
                                    'source_file': source.name, 'source_sha256': fingerprint, 'image': relative,
                                    'image_sha256': digest(image_path), 'supervision': 'positive_only',
                                    'parent_frame': row['frame']})
                    labels[key] = {'reviewed': True, 'lines': lines}
                    seen.add(fingerprint)
                print(f'{row["frame"]}: {sum(len(v["lines"]) for k, v in labels.items() if k.startswith(row["frame"]+"_"))} projected', flush=True)
        manifest = staging/'manifest.json'
        manifest.write_text(dump({'image_size': SIZE, 'frames': records, 'offsets': OFFSETS,
                                  'inputs': {p.name: digest(p/'manifest.json') for p in sources},
                                  'label_inputs': {p.name: digest(p/'annotations.json') for p in sources},
                                  'vehicle_weights_sha256': digest(DEFAULT_SEG_WEIGHTS), 'audit': audit}))
        (staging/'annotations.json').write_text(dump({'schema': 'song_lane_holdout_labels_v1',
                                                     'manifest_sha256': digest(manifest), 'frames': labels,
                                                     'scope': 'Projected positives only. Unlabeled areas are unknown.'}))
        if output.exists():
            raise FileExistsError(output)
        staging.rename(output)
    print(f'Accepted {len(records)} images and {sum(len(v["lines"]) for v in labels.values())} positive segments.')


if __name__ == '__main__':
    main()
