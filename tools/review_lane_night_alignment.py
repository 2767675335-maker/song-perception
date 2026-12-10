"""Measure localization sensitivity on the existing night lane references."""
import json

import cv2
import numpy as np

from evaluate_lane_holdout import SIZE, rasterize
from review_lane_bev_overlay import draw
from review_lane_night_hood import BASELINE, REPORTS, SAMPLE
from review_lane_night_visible import HOOD_REPORT, OUTPUT as VISIBLE_REVIEW


OUTPUT = REPORTS / 'lane_night_alignment_1210'
TOLERANCES = (4, 8, 12, 16, 24, 32)
EXAMPLES = {
    'frame_000035': ('outer_right', (575, 270, 960, 420)),
    'frame_000090': ('ego_right', (465, 270, 745, 460)),
    'frame_001125': ('ego_right', (485, 305, 755, 500)),
}
# Retraced against the original image crops without using prediction coordinates.
CORRECTED_POINTS = {
    'frame_000035': [[626, 301], [712, 325], [823, 355], [948, 387]],
    'frame_000090': [[495, 302], [539, 335], [590, 375], [632, 412], [647, 425]],
    'frame_001125': [[526, 337], [564, 371], [601, 405], [637, 438], [659, 458]],
}


def distance_maps(lines):
    return [cv2.distanceTransform(255 - mask, cv2.DIST_L2, 5)
            for mask in rasterize(line['points'] for line in lines)]


def describe(reference, distances):
    size = int(reference.sum())
    if distances:
        closest = np.minimum.reduce([distance[reference] for distance in distances])
        covered = [int(np.count_nonzero(closest <= value)) for value in TOLERANCES]
        median = round(float(np.median(closest)), 2)
    else:
        covered = [0] * len(TOLERANCES)
        median = None
    return {'reference': size, 'covered': dict(zip(TOLERANCES, covered)),
            'median_nearest_prediction_px': median}


def crop_panel(image, box, title):
    x1, y1, x2, y2 = box
    crop = image[y1:y2, x1:x2]
    scale = min(450 / crop.shape[1], 235 / crop.shape[0])
    crop = cv2.resize(crop, None, fx=scale, fy=scale, interpolation=cv2.INTER_LINEAR)
    panel = np.full((270, 470, 3), 24, dtype=np.uint8)
    panel[27:27 + crop.shape[0], 10:10 + crop.shape[1]] = crop
    cv2.putText(panel, title, (10, 19), cv2.FONT_HERSHEY_SIMPLEX, .50,
                (240, 240, 240), 1, cv2.LINE_AA)
    return panel


def main():
    previous = json.loads((VISIBLE_REVIEW / 'report.json').read_bytes())
    raw = {row['frame']: row['predictions'] for row in json.loads(BASELINE.read_bytes())['frames']}
    clipped = {row['frame']: row['predictions'] for row in json.loads(HOOD_REPORT.read_bytes())['frames']}
    examples, panels = {}, []
    for frame in previous['frames']:
        name = frame['frame']
        groups = {**raw[name], 'hood_clipped': clipped[name]}
        references = frame['reference_lines']
        masks = dict(zip(references, rasterize(references.values()), strict=True))
        distances = {method: distance_maps(lines) for method, lines in groups.items()}
        original = {method: {label: describe(mask > 0, maps) for label, mask in masks.items()}
                    for method, maps in distances.items()}
        for method, segments in original.items():
            for label, data in segments.items():
                old = frame['coverage'][method][label]
                if (data['covered'][8], data['reference']) != (old['covered'], old['reference']):
                    raise ValueError(f'8 px result differs from previous review: {name}/{method}/{label}')
        if name not in EXAMPLES:
            continue
        label, box = EXAMPLES[name]
        points = CORRECTED_POINTS[name]
        corrected_mask, = rasterize([points])
        corrected = {method: describe(corrected_mask > 0, maps) for method, maps in distances.items()}
        image = cv2.imread(str(SAMPLE / f'{name}.jpeg'))
        if image is None:
            raise ValueError(f'Cannot read local image: {name}')
        image = cv2.resize(image, SIZE, interpolation=cv2.INTER_AREA)
        reference_image = draw(image, [{'points': references[label]}], (215, 140, 235))
        corrected_image = draw(image, [{'points': points}], (180, 245, 95))
        prediction_image = draw(image, groups['hood_clipped'], (60, 245, 245))
        prediction_image = draw(prediction_image, [{'points': points}], (180, 245, 95))
        panels.append(np.hstack([crop_panel(image, box, f'{name} | Original'),
                                 crop_panel(reference_image, box, 'Original annotation'),
                                 crop_panel(corrected_image, box, 'Revised annotation'),
                                 crop_panel(prediction_image, box, 'Revised annotation and prediction')]))
        examples[name] = {'reference_name': label, 'points': points,
                          'original': {method: segments[label] for method, segments in original.items()},
                          'revised': corrected}
    OUTPUT.mkdir(exist_ok=True)
    if not cv2.imwrite(str(OUTPUT / 'annotation_audit.jpg'), np.vstack(panels)):
        raise OSError('Could not save the detail image')
    report = {'image_size': SIZE, 'tolerances_px': TOLERANCES, 'examples': examples,
              'scope': 'Post-hoc audit of three hand-traced references after viewing prediction overlays. '
                       'Distances are to any predicted centerline. Frame 001125 has ambiguous marking placement.'}
    (OUTPUT / 'annotation_audit.json').write_text(json.dumps(report, indent=2) + '\n')
    for frame, result in examples.items():
        before = result['original']['hood_clipped']
        after = result['revised']['hood_clipped']
        print(f"{frame}: {before['covered'][8]}/{before['reference']} -> "
              f"{after['covered'][8]}/{after['reference']} at 8 px")


if __name__ == '__main__':
    main()
