"""Lightweight CPU-only smoke tests for tools/export_champion_demo.py."""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.models.monocular_3d_lift import MonocularGroundProjector
from src.models.video_perception_engine import render_reality_view_html
from tools.export_champion_demo import (
    ENV_CLOUD_GRID,
    ENV_DEPTH_RANGE,
    StabilizedBEVTracker,
    assign_simple_lidar_track_ids,
    calibrate_camera_from_road_depth,
    compute_clamped_box_depth,
    decode_env_depth_png_b64,
    draw_kitti_3d_boxes_and_lanes,
    encode_env_depth_png_b64,
    encode_env_rgb_jpg_b64,
    encode_kitti_lidar_colored_b64,
    encode_kitti_lidar_points_b64,
    filter_night_detections,
    fuse_2d_wbf_same_class,
    is_hard_scene_cut,
    map_kitti_box_to_replay,
    project_kitti_box_corners_2d,
    select_best_kitti_window,
)


def test_filter_night_detections():
    dets = [
        {'class': 'Car', 'confidence': 0.38, 'bbox_xyxy': [100, 100, 220, 200]},   # too low conf
        {'class': 'Car', 'confidence': 0.65, 'bbox_xyxy': [100, 100, 110, 110]},   # too small glare
        {'class': 'Car', 'confidence': 0.52, 'bbox_xyxy': [100, 200, 240, 320]},   # keep
        {'class': 'Pedestrian', 'confidence': 0.46, 'bbox_xyxy': [50, 200, 90, 320]},  # too low (<0.50)
        {'class': 'Pedestrian', 'confidence': 0.55, 'bbox_xyxy': [50, 200, 90, 320]},  # keep
    ]
    day_out, day_drop = filter_night_detections(dets, 960, 540, is_night=False)
    assert len(day_out) == 5 and day_drop == 0
    night_out, night_drop = filter_night_detections(dets, 960, 540, is_night=True)
    assert len(night_out) == 2 and night_drop == 3, (night_out, night_drop)


def test_compute_clamped_box_depth():
    proj = MonocularGroundProjector(1280, 720)
    z_ipm = proj.project_point(640.0, 560.0)[1]
    # In-range outlier (25.0m vs z_ipm ~6.35m) should be clamped to 1.55 * z_ipm
    dmap = np.full((720, 1280), 25.0, dtype=np.float32)
    z_clamped = compute_clamped_box_depth([560, 420, 720, 560], dmap, proj)
    assert z_clamped is not None
    assert abs(z_clamped - min(68.0, 1.55 * z_ipm)) < 0.05, (z_clamped, z_ipm)


def test_stabilized_tracker_min_hits_night_coast_and_yaw():
    proj = MonocularGroundProjector(1280, 720)
    tr = StabilizedBEVTracker(min_hits=2, day_coast_frames=3, night_coast_frames=1, max_abs_yaw=0.28)
    det = [{'class': 'Car', 'confidence': 0.85, 'bbox_xyxy': [560, 380, 720, 520], 'depth_m_clamped': 14.0}]
    # First frame: unconfirmed ghost must NOT emit
    out1 = tr.update(det, proj, is_night=True)
    assert len(out1) == 0, out1
    # Second frame: hits == 2 -> confirmed & emitted with yaw near 0
    out2 = tr.update(det, proj, is_night=True)
    assert len(out2) == 1 and abs(out2[0][6]) <= 0.28, out2
    # Night miss #1: coast=1 keeps it
    out3 = tr.update([], proj, is_night=True)
    assert len(out3) == 1, out3
    # Night miss #2: exceeds night_coast_frames=1 -> dropped
    out4 = tr.update([], proj, is_night=True)
    assert len(out4) == 0, out4


def test_wbf_and_kitti_mapping_and_html():
    p = [{'class': 'Car', 'confidence': 0.80, 'bbox_xyxy': [100, 100, 200, 200]}]
    s = [{'class': 'Car', 'confidence': 0.90, 'bbox_xyxy': [104, 102, 202, 198]}]
    fused = fuse_2d_wbf_same_class(p, s)
    assert len(fused) == 1 and fused[0]['class'] == 'Car'

    row = map_kitti_box_to_replay('Pedestrian', 0.91, [12.5, 2.0, -0.8, 0.8, 0.6, 1.7, 0.3], 7)
    assert row is not None and row[0] == 1 and row[1] == -2.0 and row[2] == 12.5 and row[6] == -0.3
    tracked = assign_simple_lidar_track_ids([[row], [map_kitti_box_to_replay('Pedestrian', 0.88, [13.0, 2.1, -0.8, 0.8, 0.6, 1.7, 0.3], 99)]])
    assert tracked[0][0][7] == tracked[1][0][7]

    # +-pi yaw ambiguity across consecutive frames must not flip/spin the vehicle
    import math
    flip_yaws = [3.10, -0.05, 3.12, -0.04]
    flip_frames = [[map_kitti_box_to_replay('Car', 0.90, [15.0 + i * 0.2, 2.0, -1.0, 4.4, 1.8, 1.5, y], 1)] for i, y in enumerate(flip_yaws)]
    stabilized = assign_simple_lidar_track_ids(flip_frames)
    for i in range(1, len(stabilized)):
        d = (stabilized[i][0][6] - stabilized[i - 1][0][6] + math.pi) % (2.0 * math.pi) - math.pi
        assert abs(d) < 0.3, (i, stabilized[i - 1][0][6], stabilized[i][0][6], d)

    by_id = {
        f'{i:06d}': (
            {'name': ['Car', 'Pedestrian'], 'score': [0.9, 0.8], 'boxes_lidar': [[10.0, 0.0, -1.0, 4.0, 1.8, 1.5, 0.0], [15.0, 2.0, -1.0, 0.8, 0.6, 1.7, 0.0]]},
            {},
        )
        for i in range(4)
    }
    drv, seq = select_best_kitti_window({'drvA': [[(i, f'{i:06d}') for i in range(4)]]}, by_id, min_frames=2, max_frames=4)
    assert drv == 'drvA' and len(seq) == 4

    html = render_reality_view_html({'drive': 'smoke', 'fps': 10, 'frames': []})
    assert '__REPLAY_DATA__' not in html and '__THREE_JS_INLINE__' not in html
    assert 'clearDynamic' not in html and 'showTrails = false' in html


def test_is_hard_scene_cut():
    rng = np.random.default_rng(42)
    base = np.full((180, 320), 120, dtype=np.uint8)
    base[:, 100:220] = 200
    # Slight motion / shift with similar histogram should NOT trigger reset
    shifted = np.roll(base, shift=40, axis=1)
    assert is_hard_scene_cut(base, shifted, False, False) is False
    # Day -> night flip MUST trigger reset
    assert is_hard_scene_cut(base, shifted, False, True) is True
    # Completely different brightness & histogram (corr < 0.35 & diff > 45) MUST trigger reset
    other = np.full((180, 320), 25, dtype=np.uint8)
    other[:60, :] = rng.integers(0, 60, size=(60, 320), dtype=np.uint8)
    assert is_hard_scene_cut(base, other, False, False) is True


def test_env_depth_and_lidar_encoding_and_html_guards():
    import base64
    import tempfile

    proj = MonocularGroundProjector(1280, 720, fov_deg=62.0, camera_height_m=1.45, horizon_ratio=0.44)
    # Build depth map: 20.0 m everywhere, near hood (<2.8m) at bottom-left, sky (>16m height) at top
    dmap = np.full((720, 1280), 20.0, dtype=np.float32)
    dmap[680:, :200] = 1.8
    dmap[:10, :] = 60.0  # y_up well above 18m (at d=60m, v=0.01 -> y_up ~ 18.8m)
    dets = [{'class': 'Car', 'confidence': 0.9, 'bbox_xyxy': [520, 320, 760, 520]}]

    b64 = encode_env_depth_png_b64(dmap, dets, proj, grid_size=(96, 54), z_range=(2.8, 62.0))
    assert len(b64) > 20
    decoded = decode_env_depth_png_b64(b64, z_range=(2.8, 62.0))
    assert decoded.shape == (54, 96)
    # Foreground car center masked to 0
    assert decoded[31, 48] == 0.0
    # Near hood masked to 0
    assert decoded[52, 4] == 0.0
    # High sky row masked to 0 (y_up > 16 m at d=50m)
    assert decoded[0, 48] == 0.0
    # Valid roadside pixel near horizon (gy=26, gx=10 -> y_up ~ 0.8m, x_right ~ -9.4m) round-trips within < 3%
    valid_px = float(decoded[26, 10])
    assert abs(valid_px - 20.0) / 20.0 < 0.03, valid_px
    assert encode_env_depth_png_b64(None, dets, proj) == ''

    # KITTI LiDAR point cloud encoding test
    rng = np.random.default_rng(123)
    pts_in = np.column_stack([
        rng.uniform(3.0, 55.0, size=1000),
        rng.uniform(-20.0, 20.0, size=1000),
        rng.uniform(-2.0, 3.0, size=1000),
        rng.uniform(0.0, 1.0, size=1000),
    ]).astype(np.float32)
    pts_out = np.array([[0.5, 0.0, 0.0, 0.5], [90.0, 0.0, 0.0, 0.5], [10.0, 40.0, 0.0, 0.5]], dtype=np.float32)
    with tempfile.NamedTemporaryFile(suffix='.bin', delete=False) as tf:
        np.vstack([pts_in, pts_out]).tofile(tf)
        bin_path = Path(tf.name)
    try:
        lb64, n_pts = encode_kitti_lidar_points_b64(bin_path, max_points=300, voxel_m=0.25, scale=100.0, seed=0)
        assert len(lb64) > 20 and 1 <= n_pts <= 300
        arr = np.frombuffer(base64.b64decode(lb64), dtype='<i2').reshape(-1, 3).astype(np.float32) / 100.0
        assert arr.shape == (n_pts, 3)
        assert np.all((arr[:, 2] >= 2.0) & (arr[:, 2] <= 65.0))
        assert np.all(np.abs(arr[:, 0]) <= 25.0)
    finally:
        bin_path.unlink(missing_ok=True)

    # 3-class rich window must beat a 2-class window even if shorter
    by_id_3cls = {
        f'a{i:05d}': ({'name': ['Car', 'Car'], 'score': [0.9, 0.9], 'boxes_lidar': [[10.0, 0.0, -1.0, 4.0, 1.8, 1.5, 0.0], [20.0, 3.0, -1.0, 4.0, 1.8, 1.5, 0.0]]}, {})
        for i in range(4)
    }
    by_id_3cls.update({
        f'b{i:05d}': ({'name': ['Car', 'Pedestrian', 'Cyclist'], 'score': [0.9, 0.8, 0.85], 'boxes_lidar': [[10.0, 0.0, -1.0, 4.0, 1.8, 1.5, 0.0], [15.0, 2.0, -1.0, 0.8, 0.6, 1.7, 0.0], [18.0, -2.0, -1.0, 1.8, 0.7, 1.6, 0.0]]}, {})
        for i in range(4)
    })
    drv3, seq3 = select_best_kitti_window(
        {'drv2cls': [[(i, f'a{i:05d}') for i in range(4)]], 'drv3cls': [[(i, f'b{i:05d}') for i in range(4)]]},
        by_id_3cls,
        min_frames=2,
        max_frames=4,
    )
    assert drv3 == 'drv3cls' and len(seq3) == 4

    html = render_reality_view_html({'drive': 'smoke', 'mode': 'champion_offline', 'fps': 10, 'frames': []})
    for tok in ('ShaderMaterial', 'aColorRgb', 'aColorHeight', 'env_rgb_b64', 'lidar_rgb_b64', 'tgCloudColor', 'showFakeEnv = false', 'showTrails = false', 'envPointsGeo', 'env_depth_b64', 'lidar_pts_b64', 'CHAMPION ·'):
        assert tok in html, f'Missing token in HTML: {tok}'
    assert 'clearDynamic' not in html


def test_road_depth_auto_calibration():
    import math

    gw, gh = 128, 72
    img_w, img_h = 1280, 720
    true_h, true_cam_h, fov_deg = 0.58, 1.85, 62.0
    f_norm_y = (0.5 / math.tan(math.radians(fov_deg * 0.5))) * (img_w / img_h)
    v_norm = (np.arange(gh, dtype=np.float32) + 0.5) / float(gh)
    dmap = np.full((gh, gw), 80.0, dtype=np.float32)
    sem = np.full((gh, gw), 30, dtype=np.uint8)  # vegetation elsewhere
    for r in range(gh):
        if v_norm[r] > true_h + 0.025:
            z = true_cam_h / ((v_norm[r] - true_h) / f_norm_y)
            if 4.0 <= z <= 55.0:
                dmap[r, 32:96] = z
                sem[r, 32:96] = 13  # Mapillary road

    est_h, est_cam_h, r2 = calibrate_camera_from_road_depth([dmap], [sem], img_w, img_h, fov_deg=fov_deg)
    assert abs(est_h - true_h) < 0.01, (est_h, true_h)
    assert abs(est_cam_h - true_cam_h) < 0.10, (est_cam_h, true_cam_h)
    assert r2 > 0.99, r2

    # Insufficient road must safely fall back to defaults
    sem_empty = np.full((gh, gw), 27, dtype=np.uint8)
    fb_h, fb_cam_h, fb_r2 = calibrate_camera_from_road_depth([dmap], [sem_empty], img_w, img_h, default_horizon=0.44, default_cam_h=1.45)
    assert fb_h == 0.44 and fb_cam_h == 1.45 and fb_r2 == 0.0


def test_semantic_rgb_d_masking_and_colored_lidar_obb():
    import base64
    import tempfile

    proj = MonocularGroundProjector(1280, 720, fov_deg=62.0, camera_height_m=1.85, horizon_ratio=0.58)
    gw, gh = ENV_CLOUD_GRID
    dmap = np.full((gh, gw), 20.0, dtype=np.float32)
    sem = np.full((gh, gw), 5, dtype=np.uint8)  # barrier everywhere
    sem[:20, :] = 27     # sky
    sem[65:, :] = 64     # ego hood
    sem[40:55, 50:78] = 13  # road inside lane corridor
    sem[30:40, 20:32] = 55  # dynamic car
    sem[20:40, 90:120] = 30 # roadside vegetation
    # Inject a flying-pixel depth ramp at (30, 100) between 5m and 45m
    dmap[29, 100] = 5.0
    dmap[31, 100] = 45.0

    b64 = encode_env_depth_png_b64(dmap, [], proj, grid_size=ENV_CLOUD_GRID, z_range=ENV_DEPTH_RANGE, semantic_grid=sem, filter_edges=True)
    dec = decode_env_depth_png_b64(b64, z_range=ENV_DEPTH_RANGE)
    assert dec.shape == (gh, gw)
    assert dec[5, 64] == 0.0      # sky masked
    assert dec[68, 64] == 0.0     # ego hood masked
    assert dec[48, 64] == 0.0     # mid-lane road masked
    assert dec[35, 25] == 0.0     # dynamic car masked
    assert dec[30, 100] == 0.0    # flying-pixel ramp filtered
    assert abs(float(dec[30, 110]) - 20.0) / 20.0 < 0.03  # roadside vegetation survives

    rgb_b64 = encode_env_rgb_jpg_b64(np.full((720, 1280, 3), 120, dtype=np.uint8))
    assert len(rgb_b64) > 100

    # Colored LiDAR with 3D OBB masking + P2 RGB projection
    car_box = [15.0, 0.0, -1.0, 4.4, 1.9, 1.6, 0.0]
    inside_pts = np.array([[15.0, 0.0, -1.0, 0.5], [14.5, 0.2, -0.8, 0.5]], dtype=np.float32)
    struct_pts = np.array([[20.0, 5.0, 0.5, 0.5], [22.0, -6.0, 1.0, 0.5]], dtype=np.float32)
    ground_pts = np.array([[10.0, 0.0, -1.73, 0.5], [12.0, 2.0, -1.73, 0.5]], dtype=np.float32)
    with tempfile.NamedTemporaryFile(suffix='.bin', delete=False) as tf:
        np.vstack([inside_pts, struct_pts, ground_pts]).tofile(tf)
        bin_path = Path(tf.name)
    try:
        img = np.zeros((375, 1242, 3), dtype=np.uint8)
        img[:, :] = (10, 200, 30)  # BGR -> RGB (30, 200, 10)
        p2 = np.array([[720, 0, 620, 0], [0, 720, 180, 0], [0, 0, 1, 0], [0, 0, 0, 1]], dtype=np.float32)
        tr = np.array([[0, -1, 0, 0], [0, 0, -1, 0], [1, 0, 0, 0], [0, 0, 0, 1]], dtype=np.float32)
        calib = {'P2': p2, 'R0_rect': np.eye(4, dtype=np.float32), 'Tr_velo_to_cam': tr}
        xyz_b64, rgb_b64, n_pts = encode_kitti_lidar_colored_b64(
            bin_path, max_points=100, calib=calib, image_bgr=img, boxes_lidar=[car_box],
        )
        assert n_pts == 4, n_pts  # 2 inside car box masked out!
        xyz = np.frombuffer(base64.b64decode(xyz_b64), dtype='<i2').reshape(-1, 3) / 100.0
        rgb = np.frombuffer(base64.b64decode(rgb_b64), dtype=np.uint8).reshape(-1, 3)
        assert xyz.shape == (4, 3) and rgb.shape == (4, 3)
        # No point left inside car box around (x_right=0, z_fwd=15)
        assert not np.any((np.abs(xyz[:, 0]) < 0.9) & (np.abs(xyz[:, 2] - 15.0) < 2.1))
        # In-FOV projected points receive true RGB (30, 200, 10)
        assert np.any((rgb[:, 0] == 30) & (rgb[:, 1] == 200) & (rgb[:, 2] == 10)), rgb
    finally:
        bin_path.unlink(missing_ok=True)


def test_kitti_3d_box_and_lane_pip_overlay():
    img = np.zeros((375, 1242, 3), dtype=np.uint8)
    p2 = np.array([[720, 0, 620, 0], [0, 720, 180, 0], [0, 0, 1, 0], [0, 0, 0, 1]], dtype=np.float64)
    tr = np.array([[0, -1, 0, 0], [0, 0, -1, 0], [1, 0, 0, 0], [0, 0, 0, 1]], dtype=np.float64)
    calib = {'P2': p2, 'R0_rect': np.eye(4, dtype=np.float64), 'Tr_velo_to_cam': tr}

    boxes = [
        [15.0, 0.0, -1.0, 4.4, 1.9, 1.6, 0.0],   # Car (CIPV)
        [10.0, 2.5, -0.9, 0.8, 0.6, 1.7, 0.1],   # Pedestrian
        [12.0, -3.0, -0.9, 1.8, 0.7, 1.6, -0.1], # Cyclist
        [-5.0, 0.0, -1.0, 4.4, 1.9, 1.6, 0.0],   # Behind camera -> skipped
    ]
    objs = [
        [0, 0.0, 15.0, 1.9, 4.4, 1.6, 0.0, 11, 0.92],
        [1, -2.5, 10.0, 0.6, 0.8, 1.7, -0.1, 12, 0.85],
        [2, 3.0, 12.0, 0.7, 1.8, 1.6, 0.1, 13, 0.88],
        [0, 0.0, -5.0, 1.9, 4.4, 1.6, 0.0, 14, 0.90],
    ]
    lanes = [{'points': [[420.0, 360.0], [520.0, 260.0], [590.0, 200.0]]}]
    corners = project_kitti_box_corners_2d(boxes[0], calib)
    assert corners is not None and corners.shape == (8, 2)
    assert project_kitti_box_corners_2d(boxes[3], calib) is None

    vis, n_drawn = draw_kitti_3d_boxes_and_lanes(img, boxes, objs, calib, lanes_2d=lanes, cipv_track_id=11)
    assert n_drawn == 3
    assert vis.shape == img.shape
    # Original image must remain completely untouched (for clean LiDAR RGB projection)
    assert int(img.sum()) == 0
    # Rendered overlay must contain non-zero wireframe, lane, and label pixels
    assert int((vis > 0).sum()) > 1500


if __name__ == '__main__':
    test_filter_night_detections()
    test_compute_clamped_box_depth()
    test_stabilized_tracker_min_hits_night_coast_and_yaw()
    test_wbf_and_kitti_mapping_and_html()
    test_is_hard_scene_cut()
    test_env_depth_and_lidar_encoding_and_html_guards()
    test_road_depth_auto_calibration()
    test_semantic_rgb_d_masking_and_colored_lidar_obb()
    test_kitti_3d_box_and_lane_pip_overlay()
    print('ALL 9 test_export_champion_demo tests PASSED')
