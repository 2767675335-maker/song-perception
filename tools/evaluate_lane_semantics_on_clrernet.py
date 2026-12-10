"""Use the trained Song lane-semantic map to filter cached CLRerNet lines."""
import json
from pathlib import Path

import cv2
import numpy as np
import torch

from evaluate_lane_holdout import OUTPUT, SIZE, counts, digest, metrics, rasterize, read_manifest
from evaluate_lane_semantic_confidence import CHECKPOINT, INPUT_SIZE, model_input
from run_clrernet_cpu import WEIGHTS
from src.models.road_pilot_net import RoadPilotNet


THRESHOLDS = (0.20, 0.35, 0.50, 0.65, 0.80)
ANNOTATIONS = OUTPUT / 'annotations_assistant_audit_v2.json'
PREDICTIONS = OUTPUT / 'predictions.json'
RESULTS = OUTPUT.parent / 'lane_semantic_clrernet_1210'


def semantic_confidence(line, probabilities):
    points = np.asarray(line, dtype=float)
    lengths = np.linalg.norm(np.diff(points, axis=0), axis=1)
    cumulative = np.r_[0.0, lengths.cumsum()]
    if cumulative[-1] < 1:
        return 0.0
    distances = np.arange(0, cumulative[-1] + 1, 1.0)
    sampled = np.column_stack([
        np.interp(distances, cumulative, points[:, axis]) for axis in range(2)])
    x, y = np.rint(sampled).astype(np.int32).T
    height, width = probabilities.shape
    inside = (x >= 0) & (x < width) & (y >= 0) & (y < height)
    x, y = x[inside], y[inside]
    if len(x) == 0:
        return 0.0
    neighborhood = np.clip(x[:, None] + np.arange(-4, 5), 0, width - 1)
    local = probabilities[y[:, None], neighborhood]
    return float(np.mean(np.max(local, axis=1)))


@torch.inference_mode()
def main():
    if RESULTS.exists():
        raise FileExistsError(RESULTS)
    entries, manifest_hash = read_manifest()
    annotations = json.loads(ANNOTATIONS.read_bytes())
    source_predictions = json.loads(PREDICTIONS.read_bytes())
    if annotations['manifest_sha256'] != manifest_hash or source_predictions['manifest_sha256'] != manifest_hash:
        raise ValueError('Frozen image manifest mismatch')
    if set(annotations['frames']) != {entry['frame'] for entry in entries}:
        raise ValueError('Annotation frame set mismatch')
    checkpoint = torch.load(CHECKPOINT, map_location='cpu', weights_only=True)
    if checkpoint['schema'] != 'song_lane_pilot_checkpoint_v1':
        raise ValueError('Unexpected semantic checkpoint')
    model = RoadPilotNet().eval()
    model.load_state_dict(checkpoint['state_dict'], strict=True)
    torch.set_num_threads(4)
    cv2.setNumThreads(2)
    totals = {threshold: {'tp': 0, 'fp': 0, 'fn': 0} for threshold in THRESHOLDS}
    rows = []
    for entry in entries:
        frame = entry['frame']
        image = cv2.imread(str(OUTPUT / 'blind' / entry['image']))
        if image is None:
            raise ValueError(f'Cannot read frozen image {frame}')
        network_input = cv2.resize(image, INPUT_SIZE, interpolation=cv2.INTER_AREA)
        network_input = cv2.cvtColor(network_input, cv2.COLOR_BGR2RGB)
        tensor = torch.from_numpy(network_input.transpose(2, 0, 1).copy()).float().div_(255)[None]
        probability = model(tensor)[0, 0].sigmoid().numpy()
        probability = cv2.resize(probability, SIZE, interpolation=cv2.INTER_LINEAR)
        candidates = source_predictions['frames'][frame]['clrernet']
        scores = [semantic_confidence(line, probability) for line in candidates]
        references = rasterize(annotations['frames'][frame]['lines'])
        per_threshold = {}
        for threshold in THRESHOLDS:
            selected = [line for line, score in zip(candidates, scores, strict=True)
                        if score >= threshold]
            measured = counts(rasterize(selected), references)
            for key, value in measured.items():
                totals[threshold][key] += value
            per_threshold[str(threshold)] = measured
        rows.append({'frame': frame, 'candidate_count': len(candidates),
                     'candidate_semantic_scores': scores, 'thresholds': per_threshold})
        print(f'{frame}: candidates={len(candidates)} ' +
              ' '.join(f'{threshold:.2f}={per_threshold[str(threshold)]["tp"]}/'
                       f'{per_threshold[str(threshold)]["fp"]}/'
                       f'{per_threshold[str(threshold)]["fn"]}' for threshold in THRESHOLDS),
              flush=True)
    summarized = {threshold: metrics(value) for threshold, value in totals.items()}
    RESULTS.mkdir()
    (RESULTS / 'report.json').write_text(json.dumps({
        'device': 'cpu', 'thresholds': THRESHOLDS, 'metrics': summarized, 'frames': rows,
        'semantic_checkpoint_sha256': digest(CHECKPOINT),
        'clrernet_checkpoint_sha256': digest(WEIGHTS),
        'annotations_sha256': digest(ANNOTATIONS), 'source_predictions_sha256': digest(PREDICTIONS),
        'manifest_sha256': manifest_hash,
        'scope': 'Exploratory filter test on the previously reviewed 12-frame KITTI holdout. '
                 'The labels and predictions were previously inspected. This is not an independent test.'},
        ensure_ascii=False, indent=2) + '\n')
    print(json.dumps(summarized, indent=2))


if __name__ == '__main__':
    main()
