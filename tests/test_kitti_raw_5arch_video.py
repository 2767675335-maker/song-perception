"""Unit tests for KITTI Raw continuous 5-Arch 16-Way point-cloud video runner."""
from __future__ import annotations

import math
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
for _p in (ROOT, ROOT / 'tools', ROOT / 'external/OpenPCDet'):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

from tools.run_kitti_raw_5arch_video import (
    Lidar3DBEVTracker,
    audit_split_overlap,
    convert_kitti_raw_calib,
    project_3d_box_corners_to_image,
)


def test_convert_kitti_raw_calib_matches_kitti_object_000310():
    from pcdet.utils import calibration_kitti

    raw_date = ROOT / 'data/raw/kitti_raw_2011_09_26_drive_0005/2011_09_26'
    ref_cal = ROOT / 'data/processed/kitti_three_class_seed666/training/calib/000310.txt'
    assert raw_date.is_dir() and ref_cal.is_file()

    txt = convert_kitti_raw_calib(
        raw_date / 'calib_cam_to_cam.txt',
        raw_date / 'calib_velo_to_cam.txt',
        raw_date / 'calib_imu_to_velo.txt',
    )
    tmp_lines = {ln.split(':')[0].strip(): np.fromstring(ln.split(':', 1)[1], sep=' ') for ln in txt.strip().splitlines()}
    ref_lines = {ln.split(':')[0].strip(): np.fromstring(ln.split(':', 1)[1], sep=' ') for ln in ref_cal.read_text().strip().splitlines() if ':' in ln}

    for key in ('P0', 'P1', 'P2', 'P3', 'R0_rect', 'Tr_velo_to_cam', 'Tr_imu_to_velo'):
        assert np.allclose(tmp_lines[key], ref_lines[key], atol=1e-6), f'{key} mismatch: {tmp_lines[key]} vs {ref_lines[key]}'

    cal_ref = calibration_kitti.Calibration(ref_cal)
    pts = np.array([[15.0, -2.0, -0.8], [28.0, 3.5, -0.5]], dtype=np.float32)
    uv_ref, d_ref = cal_ref.lidar_to_img(pts)
    cal_dict = {
        'P2': tmp_lines['P2'].reshape(3, 4).astype(np.float32),
        'P3': tmp_lines['P3'].reshape(3, 4).astype(np.float32),
        'R0': tmp_lines['R0_rect'].reshape(3, 3).astype(np.float32),
        'Tr_velo2cam': tmp_lines['Tr_velo_to_cam'].reshape(3, 4).astype(np.float32),
    }
    cal_conv = calibration_kitti.Calibration(cal_dict)
    uv_conv, d_conv = cal_conv.lidar_to_img(pts)
    assert np.allclose(uv_ref, uv_conv, atol=1e-4) and np.allclose(d_ref, d_conv, atol=1e-4)


def test_project_3d_box_corners_front_and_behind_camera():
    from pcdet.utils import calibration_kitti

    ref_cal = calibration_kitti.Calibration(ROOT / 'data/processed/kitti_three_class_seed666/training/calib/000310.txt')
    front_box = np.array([18.0, -1.8, -0.9, 4.2, 1.8, 1.5, 0.0], dtype=np.float32)
    corners = project_3d_box_corners_to_image(front_box, ref_cal, 1242, 375)
    assert corners is not None and corners.shape == (8, 2)
    assert float(corners[:4, 1].mean()) > float(corners[4:, 1].mean())

    behind_box = np.array([-8.0, 0.0, -0.9, 4.2, 1.8, 1.5, 0.0], dtype=np.float32)
    assert project_3d_box_corners_to_image(behind_box, ref_cal, 1242, 375) is None


def test_lidar_bev_tracker_preserves_oncoming_heading_and_coasts():
    tracker = Lidar3DBEVTracker(coast_frames=2)
    oncoming = {
        'class': 'Car',
        'score': 1.25,
        'box_lidar': np.array([26.0, 3.2, -0.8, 4.3, 1.8, 1.5, math.pi - 0.04], dtype=np.float32),
        'bbox_2d': [210.0, 175.0, 340.0, 255.0],
    }
    _, objs_3d = tracker.update([dict(oncoming)])
    assert len(objs_3d) == 1
    assert abs(abs(objs_3d[0][6]) - math.pi) < 0.15, f'Oncoming car yaw should stay near pi, got {objs_3d[0][6]}'

    oncoming2 = dict(oncoming)
    oncoming2['box_lidar'] = np.array([24.2, 3.2, -0.8, 4.3, 1.8, 1.5, -math.pi + 0.03], dtype=np.float32)
    _, objs_3d = tracker.update([oncoming2])
    assert len(objs_3d) == 1 and abs(abs(objs_3d[0][6]) - math.pi) < 0.15

    objs_2d_c, objs_3d_c = tracker.update([])
    assert len(objs_3d_c) == 1 and objs_2d_c[0]['coasted'] is True
    assert abs(abs(objs_3d_c[0][6]) - math.pi) < 0.15

    ov = audit_split_overlap('2011_09_30_drive_0027_sync', list(range(200)))
    assert ov['zero_train_val_holdout_overlap'] is True


if __name__ == '__main__':
    test_convert_kitti_raw_calib_matches_kitti_object_000310()
    test_project_3d_box_corners_front_and_behind_camera()
    test_lidar_bev_tracker_preserves_oncoming_heading_and_coasts()
    print('ALL 3 test_kitti_raw_5arch_video tests PASSED')
