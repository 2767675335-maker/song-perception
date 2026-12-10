"""Compare CLRerNet with and without automatic extension toward the camera."""
import json

import cv2
import numpy as np
import torch

from evaluate_lane_holdout import OUTPUT, SIZE, counts, digest, metrics, rasterize, read_manifest
from evaluate_lane_semantics_on_clrernet import ANNOTATIONS, PREDICTIONS
from review_lane_bev_overlay import draw, panel
from review_lane_night_hood import BASELINE, HOOD_EDGE, SAMPLE, rasterize as rasterize_night
from run_clrernet_cpu import WEIGHTS, load_model, predict


DESTINATION = OUTPUT.parent / 'lane_clrernet_bottom_extension_1210'
MODES = {'default': True, 'no_extension': False}


def variants(model, image, cached):
    config = model.bbox_head.test_cfg
    original_setting = config.extend_bottom
    try:
        result = {}
        for name, extend in MODES.items():
            config.extend_bottom = extend
            result[name] = [{'points': points} for points in predict(model, image)]
    finally:
        config.extend_bottom = original_setting
    original = result['default']
    if len(original) != len(cached) or any(
            np.shape(line['points']) != np.shape(points) or not np.allclose(line['points'], points, atol=.03)
            for line, points in zip(original, cached, strict=True)):
        raise ValueError('Default decoding did not reproduce cached predictions')
    return result


def main():
    if DESTINATION.exists():
        raise FileExistsError(DESTINATION)
    torch.set_num_threads(4)
    cv2.setNumThreads(2)
    model, _ = load_model()
    entries, manifest = read_manifest()
    annotation = json.loads(ANNOTATIONS.read_bytes())
    cached = json.loads(PREDICTIONS.read_bytes())
    if any(source['manifest_sha256'] != manifest for source in (annotation, cached)):
        raise ValueError('KITTI manifest mismatch')
    kitti, night, strips = {}, {}, []
    for entry in entries:
        frame = entry['frame']
        image = cv2.imread(str(OUTPUT / 'blind' / entry['image']))
        result = variants(model, image, cached['frames'][frame]['clrernet'])
        reference = rasterize(annotation['frames'][frame]['lines'])
        kitti[frame] = {name: counts(rasterize(line['points'] for line in lines), reference)
                        for name, lines in result.items()}
    edge_x, edge_y = np.array(HOOD_EDGE).T
    hood = np.arange(SIZE[1])[:, None] >= np.interp(np.arange(SIZE[0]), edge_x, edge_y)
    sample_manifest = SAMPLE / 'manifest.json'
    hashes = {entry['local']: entry['sha256']
              for entry in json.loads(sample_manifest.read_bytes())['files']}
    for row in json.loads(BASELINE.read_bytes())['frames']:
        frame = row['frame']
        path = SAMPLE / f'{frame}.jpeg'
        if digest(path) != hashes[path.name]:
            raise ValueError(f'Unexpected night image: {frame}')
        image = cv2.resize(cv2.imread(str(path)), SIZE, interpolation=cv2.INTER_AREA)
        result = variants(model, image, [line['points'] for line in row['predictions']['clrernet']])
        night[frame] = {}
        for name, lines in result.items():
            pixels = rasterize_night(lines)
            night[frame][name] = {'hood_pixels': int(np.count_nonzero(pixels & hood)),
                                  'outside_pixels': int(np.count_nonzero(pixels & ~hood))}
        strips.append(np.hstack([
            panel(draw(image, result['default'], (60, 245, 245)), f'{frame} | Default'),
            panel(draw(image, result['no_extension'], (60, 245, 245)), 'Bottom extension off'),
        ]))
    totals = {
        'kitti': {name: metrics({key: sum(frame[name][key] for frame in kitti.values())
                                 for key in ('tp', 'fp', 'fn')}) for name in MODES},
        'night': {name: {key: sum(frame[name][key] for frame in night.values())
                         for key in ('hood_pixels', 'outside_pixels')} for name in MODES},
    }
    DESTINATION.mkdir()
    if not cv2.imwrite(str(DESTINATION / 'comparison.jpg'), np.vstack(strips)):
        raise OSError('Could not save visual comparison')
    report = {'weights_sha256': digest(WEIGHTS), 'manifest_sha256': manifest,
              'predictions_sha256': digest(PREDICTIONS), 'annotation_sha256': digest(ANNOTATIONS),
              'night_manifest_sha256': digest(sample_manifest), 'night_predictions_sha256': digest(BASELINE),
              'totals': totals, 'kitti_frames': kitti, 'night_frames': night}
    (DESTINATION / 'report.json').write_text(json.dumps(report, indent=2) + '\n')
    print(json.dumps(totals, indent=2))


if __name__ == '__main__':
    main()
