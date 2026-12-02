#!/usr/bin/env python3
"""Train both pedestrian fusion models on a fresh Scheme B proposal cache."""
import argparse
import json
from pathlib import Path

import cv2
import torch

import evaluate_pedestrian_refinement as ranking
from evaluate_pedestrian_robust_box_fit import fit as fit_center
from build_perception_demo import WEIGHTS
from evaluate_batch2_fusion import config_files


EXPERIMENT = ranking.OUT / 'scheme_b_fusion'


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--checkpoint', type=Path, required=True)
    parser.add_argument('--model-config', type=Path, required=True)
    parser.add_argument('--output', type=Path, default=EXPERIMENT)
    parser.add_argument('--camera-predictions', type=Path)
    parser.add_argument('--camera-weights', type=Path, default=WEIGHTS)
    parser.add_argument('--imgsz', type=int, default=768)
    parser.add_argument('--camera-dropout', type=float, default=0.,
                        help='Training-only probability of masking all camera features for a candidate')
    args = parser.parse_args()
    if not 0. <= args.camera_dropout < 1.:
        parser.error('--camera-dropout must be in [0, 1)')
    checkpoint = args.checkpoint.resolve()
    config = args.model_config.resolve()
    output = args.output.resolve()
    if ranking.OUT not in output.parents:
        parser.error('Use an output folder under Song/outputs/three_class')
    proposals = output / 'train_proposals.pkl'
    camera = (args.camera_predictions or output / 'train_camera.json').resolve()
    weights = args.camera_weights.resolve()
    manifest = proposals.with_suffix('.json')
    trained = output / 'scheme_b_refiner.pt'
    center = output / 'scheme_b_center_fit.json'
    if any(ranking.ROOT not in item.parents or not item.is_file()
           for item in (checkpoint, config, proposals, camera, manifest, weights)):
        parser.error('Use the Scheme B checkpoint, resolved configuration and local proposal inputs')
    if trained.exists() or center.exists():
        parser.error('Fusion training outputs already exist')
    collected = json.loads(manifest.read_text())
    hashes = {str(item.relative_to(ranking.ROOT)): ranking.sha256(item)
              for item in (checkpoint, config, proposals)}
    if collected['split'] != 'train' or hashes != collected['input_and_output_sha256']:
        raise ValueError('Training proposals must be generated from this exact checkpoint and configuration')
    dependencies = {str(path.relative_to(ranking.ROOT)): ranking.sha256(path) for path in config_files(config)}
    if collected.get('inherited_configs_sha256') != dependencies:
        raise ValueError('Inherited configurations differ from the training proposal manifest')
    frames = collected['frames']
    splits = {key: set((ranking.DATA / 'ImageSets' / f'{key}.txt').read_text().split())
              for key in ('train', 'val', 'holdout')}
    if (not frames or len(set(frames)) != len(frames) or not set(frames) <= splits['train']
            or set(frames) & (splits['val'] | splits['holdout'])):
        raise ValueError('Fusion training must use distinct KITTI training frames')

    torch.set_num_threads(4)
    cv2.setNumThreads(1)
    tensors = ranking.prepare_training(proposals, camera, score_adjusted_boxes=True,
                                       camera_weights=weights, camera_imgsz=args.imgsz,
                                       size_prior_hwl=ranking.SCHEME_B_SIZE_PRIOR)
    features, _, ious, _ = tensors
    if not 0 < int((ious >= .50).sum()) < len(ious):
        raise ValueError('Quality training needs examples on both sides of the 0.50 IoU threshold')
    (mean, scale, coefficients), count = fit_center(tensors)
    ranking.fit(tensors, epochs=40, seed=666, model_path=trained, camera_dropout=args.camera_dropout)

    hashes.update(dependencies)
    hashes.update({str(item.relative_to(ranking.ROOT)): ranking.sha256(item)
                   for item in (camera, weights, manifest, trained)})
    report = {
        'schema': 'song_pedestrian_robust_box_fit_v1',
        'split': 'train',
        'training_frames': len(frames),
        'quality_training_candidates': len(features),
        'center_training_candidates': count,
        'quality_epochs': 40,
        'seed': 666,
        'frame_sampling': collected.get('frame_sampling', 'stratified'),
        'camera_weights_sha256': ranking.sha256(weights),
        'camera_imgsz': args.imgsz,
        'size_prior_hwl': ranking.SCHEME_B_SIZE_PRIOR,
        'camera_dropout': args.camera_dropout,
        'selected_rule': {'box_components': 'center', 'blend': .60},
        'files_sha256': hashes,
        'regressor': {'mean': mean.tolist(), 'scale': scale.tolist(), 'coefficients': coefficients.tolist()},
    }
    with center.open('x') as stream:
        json.dump(report, stream, indent=2, allow_nan=False)
        stream.write('\n')
    print(f'Fitted from scratch on {len(frames)} training frames with {len(features)} candidates', flush=True)


if __name__ == '__main__':
    main()
