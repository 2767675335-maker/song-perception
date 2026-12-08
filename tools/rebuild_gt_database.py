#!/usr/bin/env python3
"""Rebuild the GT-sampling database from kitti_dbinfos_train.pkl.

``gt_sampling`` in ``configs/planb_pointpillar_012.yaml`` reads one cropped point
cloud per annotated object from ``<data-root>/gt_database/*.bin``. The directory
was emptied by an earlier cleanup, which makes training fail inside the database
sampler. The pickle still records ``box3d_lidar`` and ``num_points_in_gt`` for
every entry, so each crop can be regenerated deterministically: take the points
inside the box and subtract the box centre.

Every written file is verified against ``num_points_in_gt``; a mismatch is
reported instead of silently accepted. Point order inside a box is not part of
the contract, so regenerated files are equivalent to the original ones but not
necessarily byte-identical.

Usage:
    python tools/rebuild_gt_database.py --data-root data/processed/kitti_three_class_seed666
"""
from __future__ import annotations

import argparse
import json
import pickle
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
DEFAULT_DATA = ROOT / 'data/processed/kitti_three_class_seed666'


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--data-root', type=Path, default=DEFAULT_DATA)
    ap.add_argument('--overwrite', action='store_true')
    args = ap.parse_args()

    for p in (ROOT / 'external/OpenPCDet',):
        if str(p) not in sys.path:
            sys.path.insert(0, str(p))
    import torch
    from pcdet.ops.roiaware_pool3d import roiaware_pool3d_utils

    db_infos = pickle.loads((args.data_root / 'kitti_dbinfos_train.pkl').read_bytes())
    by_frame: dict[str, list[dict]] = {}
    for entries in db_infos.values():
        for e in entries:
            by_frame.setdefault(str(e['image_idx']), []).append(e)

    out_dir = args.data_root / 'gt_database'
    out_dir.mkdir(parents=True, exist_ok=True)
    t0 = time.monotonic()
    written = skipped = mismatched = 0
    total_bytes = 0
    problems: list[dict] = []

    for step, (fid, entries) in enumerate(sorted(by_frame.items()), 1):
        targets = [e for e in entries if args.overwrite or not (out_dir / Path(e['path']).name).is_file()]
        if not targets:
            skipped += len(entries)
            continue
        pts = np.fromfile(str(args.data_root / 'training/velodyne' / f'{fid}.bin'),
                          dtype=np.float32).reshape(-1, 4)
        boxes = np.stack([np.asarray(e['box3d_lidar'], dtype=np.float32) for e in targets], axis=0)
        inside = roiaware_pool3d_utils.points_in_boxes_cpu(
            torch.from_numpy(pts[:, :3]), torch.from_numpy(boxes)).numpy() > 0
        for bi, e in enumerate(targets):
            crop = pts[inside[bi]].copy()
            expected = int(e['num_points_in_gt'])
            if len(crop) != expected:
                mismatched += 1
                if len(problems) < 10:
                    problems.append({'file': Path(e['path']).name, 'got': int(len(crop)), 'expected': expected})
                continue
            crop[:, :3] -= np.asarray(e['box3d_lidar'][:3], dtype=np.float32)
            path = out_dir / Path(e['path']).name
            crop.astype(np.float32).tofile(str(path))
            written += 1
            total_bytes += path.stat().st_size
        if step % 1000 == 0:
            print(f'[gt-database] {step}/{len(by_frame)} frames written={written} '
                  f'mismatch={mismatched} {time.monotonic() - t0:.0f}s', flush=True)

    manifest = {
        'schema': 'song_gt_database_rebuild_v1',
        'data_root': str(args.data_root.relative_to(ROOT)),
        'source': 'kitti_dbinfos_train.pkl (box3d_lidar + num_points_in_gt)',
        'rule': 'points inside box3d_lidar, shifted by -box3d_lidar[:3]',
        'files_written': written, 'files_skipped': skipped, 'point_count_mismatches': mismatched,
        'bytes_written': total_bytes, 'mismatch_examples': problems,
        'elapsed_s': round(time.monotonic() - t0, 1),
    }
    (ROOT / 'outputs/three_class/upgrade_v2/gt_database_rebuild_manifest.json').write_text(
        json.dumps(manifest, ensure_ascii=False, indent=2) + '\n', encoding='utf-8')
    print(json.dumps(manifest, ensure_ascii=False, indent=2), flush=True)
    if mismatched:
        raise SystemExit(f'{mismatched} objects did not match num_points_in_gt; database incomplete')


if __name__ == '__main__':
    main()
