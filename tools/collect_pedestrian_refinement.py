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
from evaluate_batch2_fusion import config_files


def select_training_indices(infos, max_frames=None, positive_frames=700, negative_frames=180):
    rng = np.random.default_rng(666)
    if max_frames is not None:
        if not 1 <= max_frames <= len(infos):
            raise ValueError(f'--max-frames must be between 1 and {len(infos)}')
        return rng.permutation(len(infos))[:max_frames]
    positive = np.array(['Pedestrian' in info['annos']['name'] for info in infos])
    indices = []
    for mask, count in ((positive, positive_frames), (~positive, negative_frames)):
        available = np.flatnonzero(mask)
        indices.extend(rng.choice(available, min(count, len(available)), replace=False))
    return rng.permutation(indices)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--positive-frames', type=int, help='Sample frames containing pedestrians (default: 700)')
    parser.add_argument('--negative-frames', type=int, help='Sample frames without pedestrians (default: 180)')
    parser.add_argument('--max-frames', type=int, help='Sample this many distinct training frames, up to all 5,277')
    parser.add_argument('--checkpoint', type=Path, default=CHECKPOINT)
    parser.add_argument('--model-config', type=Path, default=MODEL_CONFIG)
    parser.add_argument('--device', choices=('cpu', 'cuda'), default='cpu')
    args = parser.parse_args()
    out = args.output.resolve()
    if ROOT/'outputs/three_class' not in out.parents or out.exists():
        parser.error('Use a new output file below Song/outputs/three_class')
    frame_counts = (args.positive_frames, args.negative_frames, args.max_frames)
    if any(count is not None and count < 1 for count in frame_counts):
        parser.error('Frame counts must be positive')
    if args.max_frames is not None and any(count is not None for count in frame_counts[:2]):
        parser.error('--max-frames and class-stratified sampling are separate options')
    checkpoint, config = args.checkpoint.resolve(), args.model_config.resolve()
    if any(ROOT not in path.parents or not path.is_file() for path in (checkpoint, config)):
        parser.error('Use a checkpoint and model configuration stored in Song')
    torch.set_num_threads(4)
    if args.device == 'cuda' and not torch.cuda.is_available():
        parser.error('CUDA is unavailable')
    model, datasets = setup(checkpoint, ('train',), config, args.device)
    dataset = datasets['train']
    indices = select_training_indices(dataset.kitti_infos, args.max_frames,
                                      args.positive_frames or 700, args.negative_frames or 180)
    proposals = []
    with torch.inference_mode():
        for number, index in enumerate(indices, 1):
            batch, _ = features(model, dataset, int(index))
            boxes = batch['batch_box_preds'][0].cpu().contiguous()
            scores, labels = batch['batch_cls_preds'][0].sigmoid().max(dim=1)
            scores, labels = scores.cpu(), labels.cpu()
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
        'frame_count': len(proposals),
        'frame_sampling': 'uniform_without_replacement' if args.max_frames is not None else 'stratified',
        'input_and_output_sha256': hashes,
        'inherited_configs_sha256': {str(path.relative_to(ROOT)): hashlib.sha256(path.read_bytes()).hexdigest()
                                     for path in config_files(config)},
    }, indent=2)+'\n')


if __name__ == '__main__':
    main()
