"""Offline unit tests for COCO adapter, metric depth lifting, ByteTrack, and Three.js FSD studio."""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.models.coco_road_adapter import map_coco_to_song_classes
from src.models.monocular_3d_lift import (
    MonocularGroundProjector,
    SimpleBEVTracker,
    estimate_ego_path,
)


def test_monocular_ground_projector_box_and_lanes():
    proj = MonocularGroundProjector(1280, 720, fov_deg=62.0, camera_height_m=1.45, horizon_ratio=0.44)
    assert proj.project_point(640, 200) is None
    pt = proj.project_point(640, 560)
    assert pt is not None and abs(pt[0]) < 0.01 and 2.0 <= pt[1] <= 30.0, pt

    segs = proj.project_lane([[500, 700], [560, 550], [600, 440], [640, 200]])
    assert len(segs) == 1 and len(segs[0]) >= 3, segs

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
    tid1, z1 = out1[0][7], out1[0][2]

    det2 = [{'class': 'Car', 'confidence': 0.92, 'bbox_xyxy': [562, 385, 722, 526]}]
    out2 = tr.update(det2, proj)
    assert len(out2) == 1 and out2[0][7] == tid1 and out2[0][2] < z1


def test_estimate_ego_path_centerline_and_fallback():
    lanes = [[[-1.6, 2.0], [-1.6, 45.0]], [[2.0, 2.0], [2.0, 45.0]]]
    path = estimate_ego_path(lanes)
    assert len(path) == 8 and all(abs(p[0] - 0.2) < 0.05 for p in path), path
    fb = estimate_ego_path([])
    assert all(p[0] == 0.0 for p in fb), fb


def test_reality_view_html_template_contains_placeholder_and_fsd_elements():
    tpl = (ROOT / 'tools/reality_view.html').read_text(encoding='utf-8')
    assert '__REPLAY_DATA__' in tpl
    assert 'ego_path' in tpl and 'btnChase' in tpl and 'btnBev' in tpl and 'pipBox' in tpl


def test_video_studio_routes_and_demo_resolution():
    import scripts.video_studio as vs

    assert (ROOT / 'scripts/video_studio.html').is_file()
    studio_html = (ROOT / 'scripts/video_studio.html').read_text(encoding='utf-8')
    assert '/jobs/demo' in studio_html and 'EventSource' in studio_html
    assert 'annotated.mp4' in vs.DOWNLOADS and 'reality_view.html' in vs.DOWNLOADS


def test_coco_road_adapter_merges_rider_and_maps_vehicles():
    raw = [
        {'coco_id': 0, 'confidence': 0.88, 'bbox_xyxy': [100, 200, 160, 340]},  # rider
        {'coco_id': 3, 'confidence': 0.80, 'bbox_xyxy': [95, 270, 170, 370]},   # motorcycle -> Cyclist
        {'coco_id': 0, 'confidence': 0.85, 'bbox_xyxy': [400, 220, 445, 340]},  # standalone Pedestrian
        {'coco_id': 5, 'confidence': 0.91, 'bbox_xyxy': [520, 180, 740, 390]},  # bus -> Car(bus)
        {'coco_id': 7, 'confidence': 0.77, 'bbox_xyxy': [760, 210, 920, 380]},  # truck -> Car(truck)
        {'coco_id': 1, 'confidence': 0.75, 'bbox_xyxy': [820, 300, 880, 360]},  # parked bicycle (no rider) -> dropped
    ]
    mapped = map_coco_to_song_classes(raw)
    classes = sorted((d['class'], d.get('vehicle_kind')) for d in mapped)
    assert classes == [
        ('Car', 'bus'),
        ('Car', 'truck'),
        ('Cyclist', 'cyclist'),
        ('Pedestrian', 'pedestrian'),
    ], classes
    cyc = [d for d in mapped if d['class'] == 'Cyclist'][0]
    assert cyc['bbox_xyxy'] == [95.0, 200.0, 170.0, 370.0]


def test_metric_depth_lifting_and_bytetrack_two_stage_rescue():
    proj = MonocularGroundProjector(1280, 720)
    # Uniform metric depth map at 24.0 m overrides flat-ground assumption on slopes
    dmap = np.full((720, 1280), 24.0, dtype=np.float32)
    lifted_bus = proj.lift_box_2d('Car', [560, 380, 720, 520], depth_map=dmap, vehicle_kind='bus')
    assert lifted_bus is not None
    _, z, b, l, h = lifted_bus
    assert abs(z - 24.0) < 3.0, z
    assert b == 2.55 and l == 10.5 and h == 3.10

    tr = SimpleBEVTracker(high_conf_thr=0.40, low_conf_thr=0.15)
    o1 = tr.update([{'class': 'Car', 'confidence': 0.85, 'bbox_xyxy': [560, 380, 720, 520]}], proj, depth_map=dmap)
    assert len(o1) == 1
    tid = o1[0][7]
    # Frame 2: confidence dips to 0.25 (occluded) -> Stage 2 rescues the same track ID
    o2 = tr.update([{'class': 'Car', 'confidence': 0.25, 'bbox_xyxy': [562, 382, 722, 522]}], proj, depth_map=dmap)
    assert len(o2) == 1 and o2[0][7] == tid
    # Frame 3: an unrelated low-conf detection does NOT spawn a ghost track
    o3 = tr.update([{'class': 'Pedestrian', 'confidence': 0.22, 'bbox_xyxy': [100, 300, 140, 420]}], proj, depth_map=dmap)
    assert all(row[0] != 1 for row in o3), o3


def test_threejs_offline_asset_and_templates():
    three_p = ROOT / 'tools/assets/three.min.js'
    assert three_p.is_file() and three_p.stat().st_size > 500_000
    assert 'WebGLRenderer' in three_p.read_text(encoding='utf-8', errors='ignore')
    rv = (ROOT / 'tools/reality_view.html').read_text(encoding='utf-8')
    assert '__THREE_JS_INLINE__' in rv and 'THREE.WebGLRenderer' in rv
    st = (ROOT / 'scripts/video_studio.html').read_text(encoding='utf-8')
    assert '/assets/three.min.js' in st and 'china_general' in st


def test_lane_smoothing_and_yaw_clamp():
    proj = MonocularGroundProjector(1280, 720)
    # Build noisy depth map that causes raw per-point zigzag along a lane polyline
    rng = np.random.default_rng(42)
    noisy_depth = (20.0 + rng.normal(0.0, 2.5, size=(720, 1280))).astype(np.float32)
    noisy_depth = np.clip(noisy_depth, 8.0, 40.0)
    pts = [[450 + i * 10, 700 - i * 25] for i in range(10)]
    segs = proj.project_lane(pts, depth_map=noisy_depth)
    assert len(segs) == 1
    zs = [p[1] for p in segs[0]]
    assert all(zs[i] < zs[i + 1] for i in range(len(zs) - 1)), f'Lane z must be strictly monotonic: {zs}'

    tr = SimpleBEVTracker(max_dist_m=6.0, high_conf_thr=0.40, low_conf_thr=0.15)
    for k in range(5):
        # Sudden large lateral shift across frames
        x_off = k * 85
        out = tr.update([{'class': 'Car', 'confidence': 0.90, 'bbox_xyxy': [520 + x_off, 400, 680 + x_off, 520]}], proj)
        if out:
            assert abs(out[0][6]) <= 0.45 + 1e-6, f'Vehicle yaw spun out of bounds: {out[0][6]}'


def test_label_box_anti_overlap_and_clipping():
    from src.models.video_perception_engine import _rect_overlap_area, draw_annotated_frame, place_label_box

    hud = (10, 10, 320, 36)
    occupied = [hud]
    rects = []
    # 5 dense targets packed at nearly identical coordinates
    for i in range(5):
        r = place_label_box(100 + i * 3, 120, 220, 120, 22, 640, 360, occupied)
        # Strictly inside canvas bounds
        assert 0 <= r[0] < r[2] <= 640 and 0 <= r[1] < r[3] <= 360, r
        # Must not overlap any prior placed label or HUD
        for prev in occupied:
            assert _rect_overlap_area(r, prev, pad=0) == 0, (r, prev)
        occupied.append(r)
        rects.append(r)
    assert len(rects) == 5

    # Edge clipping near right/top/bottom corners
    r_right = place_label_box(610, 5, 50, 140, 22, 640, 360, [hud])
    assert r_right[2] <= 638 and r_right[1] >= 2, r_right
    r_bot = place_label_box(0, 355, 359, 120, 22, 640, 360, [hud])
    assert r_bot[0] >= 2 and r_bot[3] <= 358, r_bot

    # Smoke-check full draw_annotated_frame on dense overlapping detections
    canvas = np.zeros((360, 640, 3), dtype=np.uint8)
    objs = [
        {'class': 'Car', 'confidence': 0.9, 'bbox_xyxy': [100 + i * 4, 140, 220 + i * 4, 240], 'track_id': i + 1}
        for i in range(4)
    ] + [{'class': 'Pedestrian', 'confidence': 0.8, 'bbox_xyxy': [610, 8, 639, 90], 'track_id': 9}]
    out = draw_annotated_frame(canvas, objs, [], {'is_night': False}, 5.0, 'realtime', detector_label='YOLO26s', depth_active=True)
    assert out.shape == canvas.shape


def test_depth_interval_cache_and_scene_cut_invalidation():
    from src.models.video_perception_engine import DualModeVideoPerception

    class _StubDepth:
        def __init__(self):
            self.calls = 0
            self.device = type('D', (), {'type': 'cpu'})()

        def infer_depth_meters(self, frame_bgr):
            self.calls += 1
            return np.full(frame_bgr.shape[:2], float(self.calls), dtype=np.float32)

        def to_cpu_fallback(self):
            pass

    eng = DualModeVideoPerception(mode='realtime', device='cpu', use_metric_depth=True, depth_interval=3)
    assert eng.depth_interval == 3
    eng_hq = DualModeVideoPerception(mode='high_quality', device='cpu', use_metric_depth=True)
    assert eng_hq.depth_interval == 1
    eng_b2 = DualModeVideoPerception(mode='realtime', device='cpu', realtime_lane_model='segformer_b2')
    assert eng_b2.realtime_lane_model == 'segformer_b2'

    stub = _StubDepth()
    eng._depth_estimator = stub
    f_day = np.full((64, 64, 3), 120, dtype=np.uint8)
    f_night = np.full((64, 64, 3), 20, dtype=np.uint8)

    d0 = eng.infer_depth(f_day, frame_index=0)
    d1 = eng.infer_depth(f_day, frame_index=1)
    d2 = eng.infer_depth(f_day, frame_index=2)
    assert stub.calls == 1 and float(d0[0, 0]) == float(d1[0, 0]) == float(d2[0, 0]) == 1.0
    d3 = eng.infer_depth(f_day, frame_index=3)
    assert stub.calls == 2 and float(d3[0, 0]) == 2.0
    # Scene cut triggers immediate refresh even on skipped frame index 4
    d4 = eng.infer_depth(f_night, frame_index=4)
    assert stub.calls == 3 and float(d4[0, 0]) == 3.0


def test_reality_view_uses_object_pool_and_lerp():
    rv = (ROOT / 'tools/reality_view.html').read_text(encoding='utf-8')
    assert 'clearDynamic' not in rv, 'clearDynamic() should be replaced by object pool'
    assert 'entityPool' in rv and 'freePools' in rv and 'laneRibbonPool' in rv
    assert 'lerpAngle' in rv and 'rowTrackKey' in rv and 'requestAnimationFrame' in rv


if __name__ == '__main__':
    test_monocular_ground_projector_box_and_lanes()
    test_simple_bev_tracker_persistence_and_smoothing()
    test_estimate_ego_path_centerline_and_fallback()
    test_reality_view_html_template_contains_placeholder_and_fsd_elements()
    test_video_studio_routes_and_demo_resolution()
    test_coco_road_adapter_merges_rider_and_maps_vehicles()
    test_metric_depth_lifting_and_bytetrack_two_stage_rescue()
    test_threejs_offline_asset_and_templates()
    test_lane_smoothing_and_yaw_clamp()
    test_label_box_anti_overlap_and_clipping()
    test_depth_interval_cache_and_scene_cut_invalidation()
    test_reality_view_uses_object_pool_and_lerp()
    print('ALL 12 test_video_reality_view tests PASSED')
