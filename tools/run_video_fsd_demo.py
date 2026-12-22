#!/usr/bin/env python3
"""CLI wrapper to export Dual-Mode Video Perception + Three.js Tesla FSD Reality View bundle."""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.models.video_perception_engine import DualModeVideoPerception


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('input', type=Path)
    ap.add_argument('--output', type=Path, required=True)
    ap.add_argument('--mode', choices=('realtime', 'high_quality'), default='realtime')
    ap.add_argument('--detector-profile', choices=('china_general', 'kitti_locked'), default='china_general')
    ap.add_argument('--realtime-lane-model', choices=('segformer_b4', 'segformer_b2'), default='segformer_b4')
    ap.add_argument('--depth-backend', choices=('da2_metric_small', 'mvda_small', 'da3_small', 'da3_metric_large'), default='da2_metric_small')
    ap.add_argument('--depth-interval', type=int, default=None)
    ap.add_argument('--no-metric-depth', action='store_true')
    ap.add_argument('--no-temporal-filter', action='store_true')
    ap.add_argument('--coast-frames', type=int, default=3)
    hood_grp = ap.add_mutually_exclusive_group()
    hood_grp.add_argument('--filter-ego-hood', dest='filter_ego_hood', action='store_true')
    hood_grp.add_argument('--no-ego-hood-filter', dest='filter_ego_hood', action='store_false')
    ap.set_defaults(filter_ego_hood=None)
    ap.add_argument('--device', default='auto')
    ap.add_argument('--max-frames', type=int, default=None)
    args = ap.parse_args()

    engine = DualModeVideoPerception(
        mode=args.mode,
        device=args.device,
        detector_profile=args.detector_profile,
        use_metric_depth=(not args.no_metric_depth),
        realtime_lane_model=args.realtime_lane_model,
        depth_interval=args.depth_interval,
        depth_backend=args.depth_backend,
        enable_temporal_filter=(not args.no_temporal_filter),
        coast_frames=args.coast_frames,
        filter_ego_hood=args.filter_ego_hood,
    )

    def log_cb(item, seen, lane_total):
        if item['frame_index'] % 5 == 0 or (item['total_frames'] and item['frame_index'] + 1 == item['total_frames']):
            print(
                f"[{args.mode}|{args.detector_profile}] {item['frame_index']+1}/{item['total_frames'] or '?'} "
                f"| {item['processing_fps']:.2f} FPS ({item['frame_ms']:.1f} ms) "
                f"| route={item['route']} depth={item['depth_active']} | counts={seen} lanes={lane_total}",
                flush=True,
            )

    summary = engine.export_video_bundle(args.input, args.output, max_frames=args.max_frames, progress_cb=log_cb)
    print(json.dumps(summary, ensure_ascii=False, indent=2), flush=True)


if __name__ == '__main__':
    main()
