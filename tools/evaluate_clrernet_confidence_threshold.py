"""Sweep CLRerNet's native lane confidence threshold on cached KITTI lane samples."""
import json
from pathlib import Path

import cv2
import numpy as np
import torch

from evaluate_lane_holdout import OUTPUT, SIZE, counts, digest, metrics, rasterize, read_manifest
from run_clrernet_cpu import WEIGHTS, load_model


THRESHOLDS = (0.41, 0.50, 0.60, 0.70, 0.80, 0.90)
ANNOTATIONS = OUTPUT / 'annotations_assistant_audit_v2.json'
PREDICTIONS = OUTPUT / 'predictions.json'
RESULTS = OUTPUT.parent / 'lane_clrernet_confidence_1210'


def predict_at_thresholds(model, image, thresholds):
    height, width = image.shape[:2]
    test = model.bbox_head.test_cfg
    crop = round(height * test.cut_height / test.ori_img_h)
    resized = cv2.resize(image[crop:], (model.bbox_head.img_w, model.bbox_head.img_h))
    inputs = torch.from_numpy(resized).permute(2, 0, 1).unsqueeze(0).float().div_(255)
    raw = model.bbox_head(model.neck(model.backbone(inputs)))[-1]
    results = {}
    for threshold in thresholds:
        test.conf_threshold = threshold
        lanes, scores = model.bbox_head.get_lanes(
            raw, as_lanes=False, extend_bottom=test.extend_bottom)
        output = []
        for line, score in zip(lanes[0], scores[0], strict=True):
            valid = (line[:, 0] >= 0) & (line[:, 0] < 1)
            points = line[valid].clone()
            points[:, 0] = (points[:, 0] * width).clamp(max=width - 1)
            y = (points[:, 1] * test.ori_img_h - test.cut_height) / (
                test.ori_img_h - test.cut_height)
            points[:, 1] = (crop + y * (height - crop)).clamp(0, height - 1)
            if len(points) >= 2:
                output.append({'points': points.tolist(), 'score': float(score)})
        results[threshold] = output
    return results


def main():
    if RESULTS.exists():
        raise FileExistsError(RESULTS)
    entries, manifest_hash = read_manifest()
    annotations = json.loads(ANNOTATIONS.read_bytes())
    prediction_payload = json.loads(PREDICTIONS.read_bytes())
    if annotations['manifest_sha256'] != manifest_hash or prediction_payload['manifest_sha256'] != manifest_hash:
        raise ValueError('Frozen image manifest mismatch')
    if not all(annotations['frames'][entry['frame']]['reviewed'] for entry in entries):
        raise ValueError('The saved labels have not completed review')
    torch.set_num_threads(4)
    cv2.setNumThreads(2)
    model, weight_count = load_model()
    totals = {threshold: {'tp': 0, 'fp': 0, 'fn': 0} for threshold in THRESHOLDS}
    rows, scored_predictions = [], {}
    for entry in entries:
        frame = entry['frame']
        image_path = OUTPUT / 'blind' / entry['image']
        image = cv2.imread(str(image_path))
        if image is None:
            raise ValueError(f'Cannot read frozen image {frame}')
        refs = rasterize(annotations['frames'][frame]['lines'])
        variants = predict_at_thresholds(model, image, THRESHOLDS)
        scored_predictions[frame] = {str(threshold): variants[threshold] for threshold in THRESHOLDS}
        frame_results = {}
        for threshold, candidates in variants.items():
            measured = counts(rasterize([row['points'] for row in candidates]), refs)
            for key, value in measured.items():
                totals[threshold][key] += value
            frame_results[str(threshold)] = measured
        saved = prediction_payload['frames'][frame]['clrernet']
        same_default = len(variants[0.41]) == len(saved) and all(
            np.allclose(candidate['points'], points, atol=.03)
            for candidate, points in zip(variants[0.41], saved, strict=True))
        if not same_default:
            raise ValueError(f'Native 0.41 output differs from cached baseline: {frame}')
        rows.append({'frame': frame, 'thresholds': frame_results})
        print(f'{frame}: ' + ', '.join(
            f'{threshold:.2f}={len(variants[threshold])} lines' for threshold in THRESHOLDS), flush=True)
    summarized = {threshold: metrics(value) for threshold, value in totals.items()}
    RESULTS.mkdir()
    (RESULTS / 'threshold_sweep.json').write_text(json.dumps({
        'thresholds': THRESHOLDS, 'device': 'cpu', 'weight_sha256': digest(WEIGHTS),
        'weight_tensor_count': weight_count, 'manifest_sha256': manifest_hash,
        'annotations_sha256': digest(ANNOTATIONS), 'source_predictions_sha256': digest(PREDICTIONS),
        'candidate_predictions': scored_predictions, 'per_frame': rows, 'metrics': summarized,
        'scope': 'Exploratory threshold sweep on a previously reviewed 12-frame KITTI holdout. '
                 'Labels have been seen during prior analysis. Results are not an independent test.'},
        ensure_ascii=False, indent=2) + '\n')
    (RESULTS / 'summary.json').write_text(json.dumps({
        'thresholds': THRESHOLDS, 'metrics': summarized,
        'scope': 'Exploratory same-set analysis only. No threshold is promoted to the formal model.'},
        ensure_ascii=False, indent=2) + '\n')
    print(json.dumps(summarized, indent=2))


if __name__ == '__main__':
    main()
