"""Offline unit tests for monocular 3D lifting, BEV tracking, and FSD Reality View studio."""
from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.models.monocular_3d_lift import (
    MonocularGroundProjector,
    SimpleBEVTracker,
    estimate_ego_path,
)


def test_monocular_ground_projector_box_and_lanes():
    proj = MonocularGroundProjector(1280, 720, fov_deg=62.0, camera_height_m=1.45, horizon_ratio=0.44)
    # Above horizon -> None
    assert proj.project_point(640, 200) is None
    # Below horizon -> valid forward distance
    pt = proj.project_point(640, 560)
    assert pt is not None and abs(pt[0]) < 0.01 and 2.0 <= pt[1] <= 30.0, pt

    segs = proj.project_lane([[500, 700], [560, 550], [600, 440], [640, 200]])
    assert len(segs) == 1 and len(segs[0]) == 3, segs

    lifted = proj.lift_box_2d('Car', [560, 380, 720, 520])
    assert lifted is not None
    x, z, b, l, h = lifted
    assert abs(x) < 1.0 and 4.0 <= z <= 30.0 and b == 1.85 and l == 4.45 and h == 1.55, lifted


def test_simple_bev_tracker_persistence_and_smoothing():
    proj = MonocularGroundProjector(1280, 720)
    tr = SimpleBEVTracker(max_dist_m=4.5, max_age=3, alpha=0.45)

    det1 = [{'class': 'Car', 'confidence': 0.90, 'bbox_xyxy': [560, 380, 720, 520]}]
    out1 = tr.update(det1, proj)
    assert len(out1) == 1
    tid1 = out1[0][7]
    z1 = out1[0][2]

    det2 = [{'class': 'Car', 'confidence': 0.92, 'bbox_xyxy': [562, 385, 722, 526]}]
    out2 = tr.update(det2, proj)
    assert len(out2) == 1
    assert out2[0][7] == tid1, 'Same car must preserve track ID'
    assert out2[0][2] < z1, 'Approaching car must move closer in smoothed BEV z'


def test_estimate_ego_path_centerline_and_fallback():
    # Two parallel lanes at x=-1.6 and x=+2.0 -> centerline at +0.2
    lanes = [
        [[-1.6, 2.0], [-1.6, 45.0]],
        [[2.0, 2.0], [2.0, 45.0]],
    ]
    path = estimate_ego_path(lanes)
    assert len(path) == 8
    assert all(abs(p[0] - 0.2) < 0.05 for p in path), path

    # No lanes -> straight 0.0 fallback
    fb = estimate_ego_path([])
    assert all(p[0] == 0.0 for p in fb), fb


def test_reality_view_html_template_contains_placeholder_and_fsd_elements():
    tpl = (ROOT / 'tools/reality_view.html').read_text(encoding='utf-8')
    assert '__REPLAY_DATA__' in tpl
    assert 'ego_path' in tpl
    assert 'btnChase' in tpl and 'btnBev' in tpl
    assert 'pipBox' in tpl


def test_video_studio_routes_and_demo_resolution():
    import scripts.video_studio as vs

    assert (ROOT / 'scripts/video_studio.html').is_file()
    studio_html = (ROOT / 'scripts/video_studio.html').read_text(encoding='utf-8')
    assert '/jobs/demo' in studio_html and 'EventSource' in studio_html
    assert 'annotated.mp4' in vs.DOWNLOADS and 'reality_view.html' in vs.DOWNLOADS


if __name__ == '__main__':
    test_monocular_ground_projector_box_and_lanes()
    test_simple_bev_tracker_persistence_and_smoothing()
    test_estimate_ego_path_centerline_and_fallback()
    test_reality_view_html_template_contains_placeholder_and_fsd_elements()
    test_video_studio_routes_and_demo_resolution()
    print('ALL 5 test_video_reality_view tests PASSED')
