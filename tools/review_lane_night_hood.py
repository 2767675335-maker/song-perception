"""Review hood clipping on the six local night frames and cached CLRerNet output."""
import argparse
from hashlib import sha256
import json
from pathlib import Path

import cv2
import numpy as np

from review_lane_bev_overlay import draw, panel, split_valid


ROOT = Path(__file__).resolve().parents[1]
SAMPLE = ROOT / 'data/processed/lane_night_1210'
REPORTS = ROOT / 'outputs/road_training'
BASELINE = REPORTS / 'lane_night_1210/report.json'
SIZE = (960, 540)
# Trace the upper edge of the hood on this front-camera sample at SIZE.
HOOD_EDGE = [(0, 507), (80, 483), (147, 480), (237, 487), (275, 487),
             (322, 462), (356, 454), (460, 447), (580, 443), (638, 442),
             (728, 458), (792, 448), (864, 431), (911, 423), (959, 423)]


def clip_hood(lines, hood_top):
    visible = []
    for line in lines:
        points = np.array(line['points'])
        x, y = np.rint(points).astype(int).T
        visible.extend({**line, 'points': run.tolist()}
                       for run in split_valid(points, y < hood_top[x]))
    return visible


def rasterize(lines):
    mask = np.zeros(SIZE[::-1], np.uint8)
    for line in lines:
        cv2.polylines(mask, [np.rint(line['points']).astype(np.int32)], False, 1)
    return mask.astype(bool)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', required=True, type=Path)
    args = parser.parse_args()
    output = args.output.resolve()
    if output.parent != REPORTS or output.exists():
        parser.error('Use a new directory directly under outputs/road_training')

    manifest = json.loads((SAMPLE / 'manifest.json').read_bytes())
    fingerprints = {entry['local']: entry['sha256'] for entry in manifest['files']}
    source = BASELINE.read_bytes()
    baseline = json.loads(source)
    if tuple(baseline['image_size']) != SIZE:
        raise ValueError('Hood edge must match the saved prediction coordinates')
    edge_x, edge_y = np.array(HOOD_EDGE).T
    hood_top = np.interp(np.arange(SIZE[0]), edge_x, edge_y)
    hood = np.arange(SIZE[1])[:, None] >= hood_top
    results, cards = [], []
    for row in baseline['frames']:
        frame = row['frame']
        filename = f'{frame}.jpeg'
        payload = (SAMPLE / filename).read_bytes()
        if sha256(payload).hexdigest() != fingerprints[filename]:
            raise ValueError(f'Image fingerprint mismatch: {frame}')
        image = cv2.imdecode(np.frombuffer(payload, np.uint8), cv2.IMREAD_COLOR)
        image = cv2.resize(image, SIZE, interpolation=cv2.INTER_AREA)
        before = row['predictions']['trimmed']
        after = clip_hood(before, hood_top)
        before_pixels, after_pixels = rasterize(before), rasterize(after)
        if np.any(after_pixels & ~before_pixels):
            raise ValueError(f'Hood clipping introduced predictions: {frame}')
        if np.any(after_pixels & hood):
            raise ValueError(f'Prediction overlaps the hood region: {frame}')
        results.append({'frame': frame, 'predictions': after,
                        'hood_pixels_before': int(np.count_nonzero(before_pixels & hood)),
                        'hood_pixels_after': int(np.count_nonzero(after_pixels & hood)),
                        'outside_pixels_before': int(np.count_nonzero(before_pixels & ~hood)),
                        'outside_pixels_after': int(np.count_nonzero(after_pixels & ~hood))})
        color = (60, 245, 245)
        original = draw(image, before, color)
        clipped = draw(image, after, color)
        clipped[hood] = image[hood]
        reference = draw(image, [{'points': HOOD_EDGE}], (215, 140, 235))
        cards.append(np.hstack([panel(reference, f'{frame} | Hood boundary'),
                                panel(original, 'Before clipping'), panel(clipped, 'After clipping')]))
    output.mkdir()
    if not cv2.imwrite(str(output / 'comparison.jpg'), np.vstack(cards), [cv2.IMWRITE_JPEG_QUALITY, 94]):
        raise OSError('Could not save clipping comparison')
    report = {'scope': 'Single camera and single clip. Counts measure overlap with the traced hood region.',
              'source_report_sha256': sha256(source).hexdigest(), 'image_size': SIZE,
              'hood_edge': HOOD_EDGE, 'frames': results}
    (output / 'report.json').write_text(json.dumps(report, indent=2) + '\n')
    print(json.dumps([{k: v for k, v in row.items() if k != 'predictions'} for row in results], indent=2))


if __name__ == '__main__':
    main()
