#!/usr/bin/env python3
"""Rebuild KITTI gt_database/*.bin files from tracked kitti_dbinfos_train.pkl and velodyne/*.bin."""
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


def rebuild_gt_database(data_root: Path, overwrite: bool = False) -> dict:
    """Extract box-local 4-channel float32 GT point clouds matching kitti_dbinfos_train.pkl."""
    import torch

    openpcdet_root = str(ROOT / 'external/OpenPCDet')
    if openpcdet_root not in sys.path:
        sys.path.insert(0, openpcdet_root)
    from pcdet.ops.roiaware_pool3d import roiaware_pool3d_utils

    db_info_path = data_root / 'kitti_dbinfos_train.pkl'
    if not db_info_path.is_file():
        raise FileNotFoundError(f'Missing {db_info_path}')

    db_infos = pickle.loads(db_info_path.read_bytes())
    by_frame: dict[str, list[dict]] = {}
    expected_total = 0
    for entries in db_infos.values():
        for entry in entries:
            expected_total += 1
            by_frame.setdefault(str(entry['image_idx']), []).append(entry)

    gt_dir = data_root / 'gt_database'
    gt_dir.mkdir(parents=True, exist_ok=True)

    t0 = time.monotonic()
    written, skipped, mismatches = 0, 0, []
    for fid, entries in sorted(by_frame.items()):
        needs_work = overwrite or any(
            not (gt_dir / Path(e['path']).name).is_file()
            or (gt_dir / Path(e['path']).name).stat().st_size != int(e['num_points_in_gt']) * 16
            for e in entries
        )
        if not needs_work:
            skipped += len(entries)
            continue

        velo_path = data_root / 'training/velodyne' / f'{fid}.bin'
        if not velo_path.is_file():
            raise FileNotFoundError(f'Missing KITTI velodyne file: {velo_path}')
        pts_raw = np.fromfile(str(velo_path), dtype=np.float32).reshape(-1, 4)
        boxes = np.stack([np.asarray(e['box3d_lidar'], dtype=np.float32) for e in entries], axis=0)
        in_box = roiaware_pool3d_utils.points_in_boxes_cpu(
            torch.from_numpy(pts_raw[:, :3]), torch.from_numpy(boxes[:, :7])
        ).numpy() > 0

        for bi, entry in enumerate(entries):
            out_bin = gt_dir / Path(entry['path']).name
            exp_n = int(entry['num_points_in_gt'])
            if not overwrite and out_bin.is_file() and out_bin.stat().st_size == exp_n * 16:
                skipped += 1
                continue
            gp = pts_raw[in_box[bi]].copy()
            if len(gp) != exp_n:
                mismatches.append({'file': out_bin.name, 'expected': exp_n, 'actual': int(len(gp))})
                continue
            gp[:, :3] -= np.asarray(entry['box3d_lidar'][:3], dtype=np.float32)
            gp.astype(np.float32).tofile(str(out_bin))
            written += 1

    if mismatches:
        raise RuntimeError(
            f'gt_database point count mismatch on {len(mismatches)} entries; first={mismatches[0]}'
        )

    summary = {
        'status': 'complete',
        'data_root': str(data_root),
        'expected_entries': expected_total,
        'written_files': written,
        'skipped_verified_files': skipped,
        'mismatches': 0,
        'elapsed_s': round(time.monotonic() - t0, 1),
    }
    print('[REBUILD gt_database]', json.dumps(summary, ensure_ascii=False), flush=True)
    return summary


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--data-root', type=Path, default=DEFAULT_DATA)
    ap.add_argument('--overwrite', action='store_true', help='Overwrite existing gt_database/*.bin files')
    return ap.parse_args(argv)


def main(argv: list[str] | None = None):
    args = parse_args(argv)
    rebuild_gt_database(args.data_root, overwrite=args.overwrite)


if __name__ == '__main__':
    main()
