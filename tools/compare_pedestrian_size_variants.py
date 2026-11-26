#!/usr/bin/env python3
"""Choose a pedestrian dimension adjustment on val and evaluate it on KITTI holdout."""
import argparse
import json
from pathlib import Path

from analyze_three_class_pedestrians import PREDICTIONS, training_dimensions
from evaluate_three_class_holdout import ROOT, evaluate, load_split


HOLDOUT = ROOT/'outputs/three_class/holdout_epoch80/result.pkl'
REFERENCE = 'pedestrian_size_prior'
CANDIDATES = {
    REFERENCE: (1., 1., 1.),
    'width_only': (0., 1., 0.),
    'length_only': (0., 0., 1.),
    'width_and_length': (0., 1., 1.),
    'half_width_and_length': (0., .5, .5),
}


def write_json(path, report):
    with path.open('x', encoding='utf-8') as output:
        json.dump(report, output, ensure_ascii=False, indent=2)
        output.write('\n')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    if args.output.exists() or not args.output.parent.is_dir():
        parser.error('Specify a new output directory')

    infos, predictions, val_ids, val_hash = load_split('val', PREDICTIONS)
    dimensions = training_dimensions(val_ids)
    validation = evaluate(infos, predictions, dimensions, CANDIDATES, categories=('Pedestrian',))
    val_ap = validation['Pedestrian']['3d_ap_r40']
    selected = max(val_ap, key=val_ap.__getitem__)
    args.output.mkdir()
    write_json(args.output/'validation.json', {
        'frames': len(val_ids), 'predictions_sha256': val_hash,
        'selection_metric': 'KITTI Pedestrian Moderate 3D AP_R40 at IoU 0.50',
        'training_median_hwl_m': dimensions.tolist(), 'candidate_weights_hwl': CANDIDATES,
        'selected_variant': selected, 'metrics_percent': validation,
    })
    print(f'[selection] {selected}: {val_ap[selected]:.4f}% on val', flush=True)

    holdout_info, holdout_predictions, holdout_ids, holdout_hash = load_split('holdout', HOLDOUT)
    if set(val_ids).intersection(holdout_ids):
        raise ValueError('Selection and holdout split overlap')
    training_dimensions(holdout_ids)
    tested = {name: CANDIDATES[name] for name in dict.fromkeys((REFERENCE, selected)) if name in CANDIDATES}
    holdout = evaluate(holdout_info, holdout_predictions, dimensions, tested)
    write_json(args.output/'holdout.json', {
        'frames': len(holdout_ids), 'predictions_sha256': holdout_hash,
        'selected_variant': selected, 'tested_weights_hwl': tested, 'metrics_percent': holdout,
        'method': 'Stored epoch 80 detections. Resize Pedestrian boxes after NMS, retain the LiDAR '
                  'centre, score and yaw, then reproject and recompute KITTI ignore flags.',
        'prior_holdout_use': 'This split was already used for the full-size comparison.'
    })

    # Follow up on the validation ablation by isolating the length adjustment.
    # It is exploratory and does not change the selection recorded above.
    length_only = evaluate(holdout_info, holdout_predictions, dimensions,
                           {'length_only': CANDIDATES['length_only']})
    write_json(args.output/'holdout_length_only.json', {
        'frames': len(holdout_ids), 'predictions_sha256': holdout_hash,
        'mode': 'exploratory follow-up on the previously used holdout',
        'weights_hwl': CANDIDATES['length_only'], 'metrics_percent': length_only,
    })
    print(args.output)


if __name__ == '__main__':
    main()
