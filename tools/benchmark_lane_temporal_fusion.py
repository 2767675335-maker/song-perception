#!/usr/bin/env python3
"""Controlled OFF vs ON ablation for cross-frame LaneTemporalSmoother on Beijing 30fr & Highway 200fr."""
from __future__ import annotations

import json
import sys
from pathlib import Path

import cv2
import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.models.monocular_3d_lift import _interp_x_at_z
from src.models.video_perception_engine import DualModeVideoPerception

BEIJING_MP4 = Path('/mnt/c/Users/27676/AI/beijing_culane_demo_clip.mp4')
HIGHWAY_MP4 = Path('/mnt/c/Users/27676/AI/highway_continuous_full.mp4')


def _closest_ego_sides(lanes_3d: list[list[list[float]]], z_val: float = 12.0) -> tuple[float | None, float | None]:
    xs = _interp_x_at_z(lanes_3d, z_val)
    if not xs:
        # Fallback to near-end x of each lane if none straddles z_val exactly
        xs = [float(seg[0][0]) for seg in lanes_3d if seg]
    lefts = [x for x in xs if -4.0 <= x <= -0.25]
    rights = [x for x in xs if 0.25 <= x <= 4.0]
    xl = max(lefts) if lefts else None
    xr = min(rights) if rights else None
    return xl, xr


def compute_lane_stability(jsonl_path: Path, frame_filter=None) -> dict:
    frames = [json.loads(line) for line in jsonl_path.read_text(encoding='utf-8').splitlines() if line.strip()]
    if frame_filter is not None:
        frames = [fr for fr in frames if frame_filter(fr)]
    n = len(frames)
    if n == 0:
        return {}

    l2_counts = [len(fr.get('lanes_2d', [])) for fr in frames]
    l3_counts = [len(fr.get('lanes_3d', [])) for fr in frames]
    zero_l3 = sum(1 for c in l3_counts if c == 0)

    # Track ego-side presence & lateral deltas across consecutive frames at z = 8, 12, 16, 20 m
    z_probes = (8.0, 12.0, 16.0, 20.0)
    dx_samples: list[float] = []
    ego_path_dx: list[float] = []
    dropout_flashes = 0
    both_ego_present = 0

    prev_sides = None
    prev_probe_sides = None
    prev_path_x12 = None
    prev_fi = None

    for fr in frames:
        fi = int(fr['frame_index'])
        l3 = fr.get('lanes_3d', [])
        xl12, xr12 = _closest_ego_sides(l3, 12.0)
        if xl12 is not None and xr12 is not None:
            both_ego_present += 1

        probe_sides = [_closest_ego_sides(l3, z) for z in z_probes]
        ep = fr.get('ego_path') or []
        path_x12 = None
        for pt in ep:
            if abs(float(pt[1]) - 12.0) < 0.5:
                path_x12 = float(pt[0])
                break

        if prev_fi is not None and fi == prev_fi + 1:
            # Count sudden ego-side flash dropouts (present in t-1, vanished in t)
            if prev_sides[0] is not None and xl12 is None:
                dropout_flashes += 1
            if prev_sides[1] is not None and xr12 is None:
                dropout_flashes += 1
            for (pl, pr), (cl, cr) in zip(prev_probe_sides, probe_sides):
                if pl is not None and cl is not None and abs(cl - pl) < 1.5:
                    dx_samples.append(cl - pl)
                if pr is not None and cr is not None and abs(cr - pr) < 1.5:
                    dx_samples.append(cr - pr)
            if prev_path_x12 is not None and path_x12 is not None:
                ego_path_dx.append(path_x12 - prev_path_x12)

        prev_sides = (xl12, xr12)
        prev_probe_sides = probe_sides
        prev_path_x12 = path_x12
        prev_fi = fi

    return {
        'frames': n,
        'avg_lanes_2d': round(float(np.mean(l2_counts)), 2),
        'avg_lanes_3d': round(float(np.mean(l3_counts)), 2),
        'zero_lane_frames': int(zero_l3),
        'both_ego_lanes_frames': int(both_ego_present),
        'ego_dropout_flashes': int(dropout_flashes),
        'dx_lane_std_m': round(float(np.std(dx_samples)), 4) if dx_samples else None,
        'dx_lane_mae_m': round(float(np.mean(np.abs(dx_samples))), 4) if dx_samples else None,
        'dx_lane_pairs': len(dx_samples),
        'ego_path_dx_std_m': round(float(np.std(ego_path_dx)), 4) if ego_path_dx else None,
    }


def extract_frames(mp4_path: Path, indices: list[int]) -> dict[int, np.ndarray]:
    want = set(indices)
    out = {}
    cap = cv2.VideoCapture(str(mp4_path))
    idx = 0
    while cap.isOpened():
        ok, img = cap.read()
        if not ok:
            break
        if idx in want:
            out[idx] = img
        idx += 1
        if len(out) == len(want):
            break
    cap.release()
    return out


def make_grid(frames_map: dict[int, np.ndarray], order: list[int], cols: int, tile_w: int, out_path: Path) -> None:
    tiles = []
    for fi in order:
        img = frames_map.get(fi)
        if img is None:
            continue
        h, w = img.shape[:2]
        th = max(1, int(round(h * tile_w / w)))
        tiles.append(cv2.resize(img, (tile_w, th), interpolation=cv2.INTER_AREA))
    if not tiles:
        return
    rows = []
    for i in range(0, len(tiles), cols):
        row = tiles[i:i + cols]
        while len(row) < cols:
            row.append(np.zeros_like(row[0]))
        rows.append(np.hstack(row))
    cv2.imwrite(str(out_path), np.vstack(rows), [int(cv2.IMWRITE_JPEG_QUALITY), 88])


def make_before_after(off_mp4: Path, on_mp4: Path, indices: list[int], out_path: Path) -> None:
    off_map = extract_frames(off_mp4, indices)
    on_map = extract_frames(on_mp4, indices)
    rows = []
    for fi in indices:
        a, b = off_map.get(fi), on_map.get(fi)
        if a is None or b is None:
            continue
        tw = 480
        th = max(1, int(round(a.shape[0] * tw / a.shape[1])))
        ta = cv2.resize(a, (tw, th), interpolation=cv2.INTER_AREA)
        tb = cv2.resize(b, (tw, th), interpolation=cv2.INTER_AREA)
        cv2.putText(ta, f'f{fi:02d} OFF (raw)', (12, th - 12), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (60, 120, 255), 2, cv2.LINE_AA)
        cv2.putText(tb, f'f{fi:02d} ON (temporal fusion)', (12, th - 12), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (80, 255, 140), 2, cv2.LINE_AA)
        rows.append(np.hstack([ta, tb]))
    if rows:
        cv2.imwrite(str(out_path), np.vstack(rows), [int(cv2.IMWRITE_JPEG_QUALITY), 88])


def main():
    eng = DualModeVideoPerception(mode='realtime', detector_profile='china_general')
    eng._ensure_loaded()
    # Warmup 2 frames so GPU clocks/kernels are steady before OFF vs ON timing
    cap = cv2.VideoCapture(str(BEIJING_MP4))
    for _ in range(2):
        ok, fr = cap.read()
        if ok:
            eng.detect_objects(fr)
            eng.detect_lanes(fr)
            eng.infer_depth(fr, frame_index=0)
    cap.release()
    eng.reset_depth_cache()

    results = {'schema': 'song_lane_temporal_fusion_ablation_v1', 'scenarios': {}}

    jobs = [
        ('beijing_30fr', BEIJING_MP4, 30, ROOT / 'outputs/video_perception/ablation_lane_tf_beijing_off', ROOT / 'outputs/video_perception/demo_beijing_realtime'),
        ('highway_200fr', HIGHWAY_MP4, 200, ROOT / 'outputs/video_perception/ablation_lane_tf_highway_off', ROOT / 'outputs/video_perception/demo_highway_longrun_200fr'),
    ]

    for name, mp4, n_fr, dir_off, dir_on in jobs:
        sc = {}
        for mode_key, enabled, out_dir in (('off', False, dir_off), ('on', True, dir_on)):
            eng.enable_lane_temporal_fusion = enabled
            eng.lane_coast_frames = 3
            if torch.cuda.is_available():
                torch.cuda.synchronize()
                alloc_start = round(torch.cuda.memory_allocated() / 1048576.0, 1)
            else:
                alloc_start = 0.0
            summary = eng.export_video_bundle(mp4, out_dir, max_frames=n_fr)
            if torch.cuda.is_available():
                torch.cuda.synchronize()
                alloc_end = round(torch.cuda.memory_allocated() / 1048576.0, 1)
            else:
                alloc_end = 0.0
            stab = compute_lane_stability(out_dir / 'frames.jsonl')
            rec = {
                'processing_fps': summary['processing_fps'],
                'elapsed_s': summary['elapsed_s'],
                'peak_vram_mb': summary['peak_vram_mb'],
                'cuda_alloc_start_mb': alloc_start,
                'cuda_alloc_end_mb': alloc_end,
                'lanes_coasted_total': summary['lanes_coasted_total'],
                'max_lane_tracks': summary['max_lane_tracks'],
                'max_active_tracks': summary['max_active_tracks'],
                'max_cipv_history': summary['max_cipv_history'],
                'cipv_frames': summary['cipv_frames'],
                'class_counts': summary['class_counts'],
                'stability_all': stab,
            }
            if name == 'beijing_30fr':
                rec['stability_tunnel_night'] = compute_lane_stability(
                    out_dir / 'frames.jsonl',
                    frame_filter=lambda fr: fr['frame_index'] == 12 or fr['frame_index'] >= 20,
                )
                rec['stability_night_clrernet'] = compute_lane_stability(
                    out_dir / 'frames.jsonl',
                    frame_filter=lambda fr: fr['frame_index'] >= 24,
                )
            sc[mode_key] = rec
            print(
                f"[{name:13s} | {mode_key.upper():3s}] FPS={rec['processing_fps']:4.2f} "
                f"VRAM={rec['peak_vram_mb']}MB alloc={alloc_start}->{alloc_end}MB | "
                f"lanes3d={stab['avg_lanes_3d']:.2f}/fr zero={stab['zero_lane_frames']} "
                f"flashes={stab['ego_dropout_flashes']} dx_std={stab['dx_lane_std_m']} "
                f"path_dx={stab['ego_path_dx_std_m']} coasted={rec['lanes_coasted_total']} "
                f"max_ltracks={rec['max_lane_tracks']}",
                flush=True,
            )
            if 'stability_tunnel_night' in rec:
                tn = rec['stability_tunnel_night']
                nc = rec['stability_night_clrernet']
                print(
                    f"   tunnel+night(f12,f20-29): lanes3d={tn['avg_lanes_3d']:.2f}/fr zero={tn['zero_lane_frames']} "
                    f"flashes={tn['ego_dropout_flashes']} dx_std={tn['dx_lane_std_m']} | "
                    f"night_clrernet(f24-29): lanes3d={nc['avg_lanes_3d']:.2f}/fr both_ego={nc['both_ego_lanes_frames']}/6 "
                    f"flashes={nc['ego_dropout_flashes']} dx_std={nc['dx_lane_std_m']}",
                    flush=True,
                )
        results['scenarios'][name] = sc

    # Update preview_frames.jpg for ON outputs & generate Beijing OFF vs ON visual comparison
    bj_on = ROOT / 'outputs/video_perception/demo_beijing_realtime'
    bj_off = ROOT / 'outputs/video_perception/ablation_lane_tf_beijing_off'
    bj_idxs = [0, 5, 12, 16, 21, 24, 27, 28, 29]
    make_grid(extract_frames(bj_on / 'annotated.mp4', bj_idxs), bj_idxs, 3, 420, bj_on / 'preview_frames.jpg')
    make_before_after(bj_off / 'annotated.mp4', bj_on / 'annotated.mp4', [12, 16, 21, 27, 28, 29], bj_on / 'lane_fusion_before_after.jpg')

    hw_on = ROOT / 'outputs/video_perception/demo_highway_longrun_200fr'
    hw_off = ROOT / 'outputs/video_perception/ablation_lane_tf_highway_off'
    hw_idxs = [0, 25, 50, 75, 100, 125, 150, 175, 199]
    make_grid(extract_frames(hw_on / 'annotated.mp4', hw_idxs), hw_idxs, 3, 420, hw_on / 'preview_frames.jpg')

    # Real continuous glare-blackout stress test on highway_200fr raw lanes (inject 2-frame blackouts every 25 frames)
    from src.models.monocular_3d_lift import LaneTemporalSmoother
    raw_hw = [json.loads(ln) for ln in (hw_off / 'frames.jsonl').read_text(encoding='utf-8').splitlines() if ln.strip()]
    blackout_set = {k for start in range(20, 195, 25) for k in (start, start + 1)}
    sm_glare = LaneTemporalSmoother(enabled=True, coast_frames=3)
    off_zero, on_zero, off_both, on_both = 0, 0, 0, 0
    for fr in raw_hw:
        fi = int(fr['frame_index'])
        l3_in = [] if fi in blackout_set else fr['lanes_3d']
        l3_out = sm_glare.update(l3_in)
        if fi in blackout_set:
            if len(l3_in) == 0:
                off_zero += 1
            if len(l3_out) == 0:
                on_zero += 1
            xl0, xr0 = _closest_ego_sides(l3_in, 12.0)
            xl1, xr1 = _closest_ego_sides(l3_out, 12.0)
            if xl0 is not None and xr0 is not None:
                off_both += 1
            if xl1 is not None and xr1 is not None:
                on_both += 1
    results['continuous_glare_blackout_test'] = {
        'blackout_frames': len(blackout_set),
        'off_zero_lane_frames': off_zero,
        'on_zero_lane_frames': on_zero,
        'off_both_ego_lanes': off_both,
        'on_both_ego_lanes': on_both,
    }
    print(
        f"[highway_glare_2fr] blackout={len(blackout_set)}fr | "
        f"zero_lane: OFF={off_zero} -> ON={on_zero} | both_ego: OFF={off_both} -> ON={on_both}",
        flush=True,
    )

    out_json = ROOT / 'docs/lane_temporal_fusion_ablation.json'
    out_json.write_text(json.dumps(results, ensure_ascii=False, indent=2) + '\n', encoding='utf-8')
    print(f'Saved ablation report -> {out_json}', flush=True)


if __name__ == '__main__':
    main()
