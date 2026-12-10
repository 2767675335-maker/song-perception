"""Score fine-tuned lane models as filters for cached CLRerNet fragments."""
from collections import Counter
import json

import cv2
import torch

from evaluate_lane_holdout import OUTPUT as KITTI, counts, digest, metrics, rasterize, read_manifest
from evaluate_lane_semantic_confidence import CHECKPOINT, REPORTS, SIZE, evaluate_lines, load_groups, model_input
from evaluate_lane_semantics_on_clrernet import ANNOTATIONS, PREDICTIONS, semantic_confidence
from src.models.road_pilot_net import RoadPilotNet


OUTPUT = REPORTS / 'lane_hard_negative_finetune'
MASKS = REPORTS / 'lane_clrernet_vehicle_mask/report.json'
THRESHOLDS = (.25, .35, .45, .50)


def filter_lines(model, image, lines, threshold):
    probability = model(model_input(image)[None])[0, 0].sigmoid().numpy()
    probability = cv2.resize(probability, SIZE, interpolation=cv2.INTER_LINEAR)
    return [line for line in lines if semantic_confidence(line['points'], probability) >= threshold]


@torch.inference_mode()
def main():
    torch.set_num_threads(4)
    cv2.setNumThreads(2)
    paths = {'frozen': CHECKPOINT, 'control': OUTPUT / 'control.pt',
             'hard_negative': OUTPUT / 'hard_negative.pt'}
    cached = json.loads(MASKS.read_bytes())['groups']
    groups = load_groups()
    entries, manifest = read_manifest()
    labels, predictions = [json.loads(path.read_bytes()) for path in (ANNOTATIONS, PREDICTIONS)]
    if any(data['manifest_sha256'] != manifest for data in (labels, predictions)):
        raise ValueError('KITTI manifest mismatch')
    results = {}
    for name, path in paths.items():
        model = RoadPilotNet().eval()
        model.load_state_dict(torch.load(path, map_location='cpu', weights_only=True)['state_dict'])
        day = {threshold: Counter() for threshold in (0., *THRESHOLDS)}
        for group, samples in groups.items():
            for (frame, image, paint, negative, fingerprint), row in zip(
                    samples, cached[group]['frames'], strict=True):
                if (row['frame'], row['source_sha256']) != (frame, fingerprint):
                    raise ValueError(f'Daytime input mismatch: {frame}')
                pred = row['predictions']
                prefix = len(pred['geometry'])
                if pred['mask_0'][:prefix] != pred['geometry']:
                    raise ValueError(f'Invalid baseline prediction prefix: {frame}')
                lines = pred['mask_0'][prefix:]
                for threshold in day:
                    filtered = filter_lines(model, image, lines, threshold) if threshold else lines
                    day[threshold].update(evaluate_lines(filtered, paint, negative))
        baseline = day[0.]
        eligible = [threshold for threshold in THRESHOLDS
                    if day[threshold]['paint_covered'] == baseline['paint_covered']
                    and day[threshold]['interference_covered'] <= baseline['interference_covered']]
        selected = min(eligible, key=lambda threshold: (day[threshold]['candidates'], threshold), default=0.)
        totals, frames = Counter(), {}
        for entry in entries:
            frame = entry['frame']
            row = predictions['frames'][frame]
            prefix = len(row['geometry'])
            if row['fusion'][:prefix] != row['geometry'] or labels['frames'][frame]['reviewed'] is not True:
                raise ValueError(f'Unexpected KITTI record: {frame}')
            image = cv2.imread(str(KITTI / 'blind' / entry['image']))
            lines = [{'points': points} for points in row['fusion'][prefix:]]
            kept = filter_lines(model, image, lines, selected) if selected else lines
            measured = counts(rasterize(line['points'] for line in kept),
                              rasterize(labels['frames'][frame]['lines']))
            frames[frame] = measured
            totals.update(measured)
        results[name] = {'selected_on_day': selected, 'day': day, 'kitti': metrics(totals),
                         'kitti_frames': frames, 'checkpoint_sha256': digest(path)}
    report = {'scope': 'Sparse daytime development selection; previously reviewed KITTI frames.',
              'manifest_sha256': manifest, 'annotations_sha256': digest(ANNOTATIONS),
              'predictions_sha256': digest(PREDICTIONS), 'day_predictions_sha256': digest(MASKS),
              'results': results}
    with (OUTPUT / 'filter_check.json').open('x') as stream:
        json.dump(report, stream, indent=2)
        stream.write('\n')
    print(json.dumps({name: (row['selected_on_day'], row['kitti']) for name, row in results.items()}, indent=2))


if __name__ == '__main__':
    main()
