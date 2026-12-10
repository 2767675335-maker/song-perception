"""Compare cached lane predictions against selected visible night markings."""
import json
from pathlib import Path

import cv2
import numpy as np

from evaluate_lane_holdout import SIZE, TOLERANCE, rasterize
from review_lane_bev_overlay import draw, panel
from review_lane_night_hood import BASELINE, REPORTS, SAMPLE


HOOD_REPORT = REPORTS / 'lane_night_hood_review_1210/report.json'
OUTPUT = REPORTS / 'lane_night_visible_review_1210'
# Approximate centerlines traced on selected, clearly visible portions at 960 x 540.
REFERENCES = {
    'frame_000000': {
        'left': [[66, 418], [179, 369], [277, 326], [329, 303]],
        'ego_left': [[344, 459], [362, 421], [389, 371], [408, 336]],
        'ego_right': [[763, 455], [694, 412], [622, 367], [541, 315]],
        'outer_right': [[947, 377], [829, 354], [746, 335], [635, 310]],
    },
    'frame_000035': {
        'left': [[87, 386], [187, 353], [297, 315], [344, 299]],
        'ego_left': [[329, 465], [366, 415], [402, 365], [435, 317]],
        'ego_right': [[748, 452], [679, 407], [609, 361], [537, 313]],
        'outer_right': [[949, 369], [841, 347], [737, 325], [642, 304]],
    },
    'frame_000090': {
        'left': [[25, 412], [133, 371], [220, 336], [298, 306]],
        'ego_left': [[272, 473], [329, 411], [378, 354], [419, 314]],
        'ego_right': [[491, 306], [554, 357], [631, 416], [653, 433]],
    },
    'frame_000167': {
        'ego_left': [[241, 483], [294, 430], [345, 379], [390, 333]],
        'ego_right': [[514, 322], [558, 367], [605, 418]],
    },
    'frame_001125': {
        'ego_left': [[251, 490], [320, 427], [372, 380], [418, 341]],
        'ego_right': [[531, 345], [582, 398], [631, 441], [679, 477]],
    },
    'frame_001180': {},
}


def main():
    baseline, hood = [json.loads(path.read_bytes()) for path in (BASELINE, HOOD_REPORT)]
    clipped = {row['frame']: row['predictions'] for row in hood['frames']}
    if tuple(baseline['image_size']) != SIZE or tuple(hood['image_size']) != SIZE:
        raise ValueError('Prediction coordinates differ from the reference image size')
    if {row['frame'] for row in baseline['frames']} != set(REFERENCES) or set(clipped) != set(REFERENCES):
        raise ValueError('Frame sets differ')

    cards, rows = [], []
    for row in baseline['frames']:
        frame = row['frame']
        reference = REFERENCES[frame]
        lines = [{'points': points} for points in reference.values()]
        masks = rasterize(reference.values())
        predictions = {**row['predictions'], 'hood_clipped': clipped[frame]}
        original = cv2.imread(str(SAMPLE / f'{frame}.jpeg'))
        if original is None:
            raise ValueError(f'Cannot read local image {frame}')
        image = cv2.resize(original, SIZE, interpolation=cv2.INTER_AREA)
        cards_for_frame = [panel(draw(image, lines, (215, 140, 235)), f'{frame} | Visible references')]
        coverage = {}
        for method, group in predictions.items():
            predicted = np.zeros(SIZE[::-1], np.uint8)
            for mask in rasterize(line['points'] for line in group):
                predicted |= mask
            distance = cv2.distanceTransform(255 - predicted, cv2.DIST_L2, 5)
            coverage[method] = {}
            for name, mask in zip(reference, masks, strict=True):
                mask = mask > 0
                coverage[method][name] = {'covered': int(np.count_nonzero(distance[mask] <= TOLERANCE)),
                                          'reference': int(mask.sum())}
            cards_for_frame.append(panel(draw(image, group, (60, 245, 245)), method))
        rows.append({'frame': frame, 'reference_lines': reference, 'coverage': coverage})
        cards.append(np.hstack(cards_for_frame))

    totals = {}
    for method in rows[0]['coverage']:
        segments = [segment for row in rows for segment in row['coverage'][method].values()]
        totals[method] = {key: sum(segment[key] for segment in segments) for key in ('covered', 'reference')}
        totals[method]['segments_at_least_half_covered'] = sum(
            2 * segment['covered'] >= segment['reference'] for segment in segments)
    OUTPUT.mkdir()
    if not cv2.imwrite(str(OUTPUT / 'comparison.jpg'), np.vstack(cards)):
        raise OSError('Could not save comparison')
    report = {'image_size': SIZE, 'tolerance_pixels': TOLERANCE,
              'scope': 'Selected visible portions on the previously reviewed clip. No full-image precision or recall.',
              'totals': totals, 'frames': rows}
    (OUTPUT / 'report.json').write_text(json.dumps(report, indent=2) + '\n')
    print(json.dumps(totals, indent=2))


if __name__ == '__main__':
    main()
