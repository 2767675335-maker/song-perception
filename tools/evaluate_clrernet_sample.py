#!/usr/bin/env python3
"""Export Song's lane samples and score image-space CLRerNet polylines."""
import argparse
from hashlib import sha256
import json
from pathlib import Path

import cv2
import numpy as np

from evaluate_lane_semantic_confidence import REPORTS, SIZE, TOLERANCE, evaluate_lines, load_groups
from src.models.lane_geometry import detect_lane_geometry


def export_sample(output, groups):
    output.mkdir()
    manifest = {}
    for group, samples in groups.items():
        folder = output / group
        folder.mkdir()
        manifest[group] = {}
        for frame, image, _, _, digest in samples:
            path = folder / f'{frame}.png'
            if not cv2.imwrite(str(path), image):
                raise OSError(f'Cannot write {path}')
            manifest[group][frame] = {'image': str(path.relative_to(output)),
                                      'source_sha256': digest,
                                      'image_sha256': sha256(path.read_bytes()).hexdigest()}
    (output / 'manifest.json').write_text(json.dumps({'image_size': SIZE, 'groups': manifest}, indent=2) + '\n')


def read_lines(path):
    # A present but empty file represents a frame with no predictions.
    lines = []
    for number, row in enumerate(path.read_text().splitlines(), 1):
        if not row.strip():
            continue
        values = np.asarray([float(item) for item in row.split()])
        if values.size < 4 or values.size % 2 or not np.isfinite(values).all():
            raise ValueError(f'Expected at least two finite x y pairs in {path}:{number}')
        points = values.reshape(-1, 2)
        if np.any(points < 0) or np.any(points >= SIZE):
            raise ValueError(f'Coordinates must be in {SIZE[0]}x{SIZE[1]} image space: {path}:{number}')
        lines.append({'points': points.tolist()})
    return lines


def score(groups, predictions):
    result = {}
    for group, samples in groups.items():
        frames = []
        for frame, image, paint, interference, digest in samples:
            model_lines = read_lines(predictions / group / f'{frame}.lines.txt')
            baseline = detect_lane_geometry(image)['lines']
            frames.append({'frame': frame, 'source_sha256': digest,
                           'model_lines': model_lines, 'geometry_lines': baseline,
                           'geometry': evaluate_lines(baseline, paint, interference),
                           'clrernet': evaluate_lines(model_lines, paint, interference)})
        totals = {name: {key: sum(row[name][key] for row in frames)
                         for key in frames[0][name]} for name in ('geometry', 'clrernet')}
        result[group] = {'frames': frames, 'totals': totals}
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--predictions', type=Path,
                        help='Score a directory of per-group, per-frame .lines.txt predictions')
    args = parser.parse_args()
    output = args.output.resolve()
    if output.parent != REPORTS or output.exists():
        parser.error('Use a new output directory directly under outputs/road_training')
    cv2.setNumThreads(2)
    groups = load_groups()
    if args.predictions is None:
        export_sample(output, groups)
        print(f'Exported {sum(map(len, groups.values()))} frames to {output}')
        return
    results = score(groups, args.predictions)
    report = {'image_size': SIZE, 'tolerance_pixels': TOLERANCE, 'groups': results,
              'scope': 'Sparse development references. Model inference runs outside this evaluator.'}
    output.mkdir()
    (output / 'report.json').write_text(json.dumps(report, indent=2) + '\n')
    print(json.dumps({name: group['totals'] for name, group in results.items()}, indent=2))


if __name__ == '__main__':
    main()
