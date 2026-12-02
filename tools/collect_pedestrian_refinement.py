#!/usr/bin/env python3
"""Collect frozen PointPillars proposals on the KITTI training partition."""
import argparse
import hashlib
import json
import pickle
from pathlib import Path

import numpy as np
import torch

from evaluate_three_class_nms import BASELINE, PED, select_boxes
from fit_pedestrian_length_head import features, setup
from run_three_class_holdout import CHECKPOINT, MODEL_CONFIG, ROOT


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--positive-frames', type=int, default=700)
    parser.add_argument('--negative-frames', type=int, default=180)
    parser.add_argument('--checkpoint', type=Path, default=CHECKPOINT)
    parser.add_argument('--model-config', type=Path, default=MODEL_CONFIG)
    args = parser.parse_args()
    out = args.output.resolve()
    if ROOT/'outputs/three_class' not in out.parents or out.exists():
        parser.error('Use a new output file below Song/outputs/three_class')
    if min(args.positive_frames, args.negative_frames) < 1:
        parser.error('Frame counts must be positive')
    checkpoint, config = args.checkpoint.resolve(), args.model_config.resolve()
    if any(ROOT not in path.parents or not path.is_file() for path in (checkpoint, config)):
        parser.error('Use a checkpoint and model configuration stored in Song')
    torch.set_num_threads(4)
    model, datasets = setup(checkpoint, ('train',), config)
    dataset = datasets['train']
    rng = np.random.default_rng(666)
    positive = np.array(['Pedestrian' in info['annos']['name'] for info in dataset.kitti_infos])
    # Interleave the two groups to make partial progress visible in the logs.
    indices = []
    for mask, count in ((positive, args.positive_frames), (~positive, args.negative_frames)):
        selected = np.flatnonzero(mask)
        indices.extend(rng.choice(selected, min(count, len(selected)), replace=False))
    indices = rng.permutation(indices)
    proposals = []
    with torch.inference_mode():
        for number, index in enumerate(indices, 1):
            batch, _ = features(model, dataset, int(index))
            boxes = batch['batch_box_preds'][0].contiguous()
            scores, labels = batch['batch_cls_preds'][0].sigmoid().max(dim=1)
            kept = select_boxes(boxes, scores, labels, model.model_cfg.POST_PROCESSING,
                                {BASELINE: None, 'pedestrian': .20})['pedestrian']
            kept = kept[labels[kept] == PED]
            row = dataset.generate_prediction_dicts(batch, [{
                'pred_boxes': boxes[kept], 'pred_scores': scores[kept], 'pred_labels': labels[kept]+1,
            }], dataset.class_names)[0]
            proposals.append(row)
            if number in (1, len(indices)) or number % 100 == 0:
                print(f'[proposals] {number}/{len(indices)}', flush=True)
    temporary = out.with_suffix('.tmp')
    with temporary.open('xb') as stream:
        pickle.dump(proposals, stream, protocol=pickle.HIGHEST_PROTOCOL)
    temporary.rename(out)
    hashes = {str(path.relative_to(ROOT)): hashlib.sha256(path.read_bytes()).hexdigest()
              for path in (checkpoint, config, out)}
    out.with_suffix('.json').write_text(json.dumps({
        'split': 'train', 'seed': 666, 'frames': [row['frame_id'] for row in proposals],
        'input_and_output_sha256': hashes,
    }, indent=2)+'\n')


if __name__ == '__main__':
    main()
