#!/usr/bin/env python3
"""Paired frame-bootstrap of Pedestrian Moderate 3D AP_R40 between two Validation runs.

Both inputs are det_annos pickles written by ``reeval_u1_painting_ckpt.py --save-dets``
on the same 1,218-frame Validation split. Each resample draws the same frame
indices for both runs, so the interval describes the difference on this split
(frame sampling noise only, not training-seed noise). Holdout is never read.
"""
from __future__ import annotations

import argparse
import copy
import json
import pickle
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--a', type=Path, required=True)
    ap.add_argument('--b', type=Path, required=True)
    ap.add_argument('--n', type=int, default=200)
    ap.add_argument('--seed', type=int, default=666)
    ap.add_argument('--out', type=Path, required=True)
    args = ap.parse_args()

    sys.path.insert(0, str(ROOT / 'external/OpenPCDet'))
    from pcdet.datasets.kitti.kitti_object_eval_python import eval as kitti_eval

    infos = pickle.load((ROOT / 'data/processed/kitti_three_class_seed666/kitti_infos_val.pkl').open('rb'))
    gt = [copy.deepcopy(i['annos']) for i in infos]
    da, db = pickle.load(args.a.open('rb')), pickle.load(args.b.open('rb'))
    assert len(gt) == len(da) == len(db) == 1218
    ids = [i['point_cloud']['lidar_idx'] for i in infos]
    assert [d['frame_id'] for d in da] == ids == [d['frame_id'] for d in db]

    def ap_ped(idx):
        g = [gt[i] for i in idx]
        _, rd = kitti_eval.get_official_eval_result(g, [da[i] for i in idx], ['Pedestrian'])
        _, rdb = kitti_eval.get_official_eval_result(g, [db[i] for i in idx], ['Pedestrian'])
        return rd['Pedestrian_3d/moderate_R40'], rdb['Pedestrian_3d/moderate_R40']

    full = ap_ped(list(range(len(gt))))
    rng = np.random.default_rng(args.seed)
    diffs = []
    for k in range(args.n):
        idx = rng.integers(0, len(gt), len(gt)).tolist()
        a, b = ap_ped(idx)
        diffs.append(a - b)
        if (k + 1) % 25 == 0:
            print(f'[boot] {k + 1}/{args.n} mean diff {np.mean(diffs):.3f}', flush=True)
    diffs = np.array(diffs)
    out = {
        'schema': 'song_ped_ap_paired_bootstrap_v1', 'split': 'val', 'frames': len(gt),
        'a': str(args.a.resolve().relative_to(ROOT)), 'b': str(args.b.resolve().relative_to(ROOT)),
        'metric': 'Pedestrian 3D AP_R40 Moderate (%)', 'resample_unit': 'frame', 'n': args.n, 'seed': args.seed,
        'a_full': round(float(full[0]), 4), 'b_full': round(float(full[1]), 4),
        'diff_full_pp': round(float(full[0] - full[1]), 4),
        'diff_ci95_pp': [round(float(np.percentile(diffs, 2.5)), 4), round(float(np.percentile(diffs, 97.5)), 4)],
        'p_diff_le_0': round(float((diffs <= 0).mean()), 4),
        'note': 'Frame-level paired bootstrap; captures evaluation-set sampling only, not training-run variance.',
    }
    args.out.write_text(json.dumps(out, ensure_ascii=False, indent=2) + '\n', encoding='utf-8')
    print(json.dumps(out, ensure_ascii=False))


if __name__ == '__main__':
    main()
