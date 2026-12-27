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
    # Test legacy behavior (enable_temporal_filter=False)
    tr = SimpleBEVTracker(max_dist_m=4.5, max_age=3, alpha=0.45, enable_temporal_filter=False)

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


def test_kalman_smoothing_reduces_depth_jitter():
    proj = MonocularGroundProjector(1280, 720)
    tr_legacy = SimpleBEVTracker(enable_temporal_filter=False, alpha=0.45)
    tr_kf = SimpleBEVTracker(enable_temporal_filter=True, coast_frames=3)

    # Alternating depth "breathing" noise around true distance 22.0 m on a steady car
    zs_legacy, zs_kf = [], []
    for k in range(18):
        z_noisy = 22.0 + (1.8 if k % 2 == 0 else -1.8)
        dmap = np.full((720, 1280), z_noisy, dtype=np.float32)
        det_a = [{'class': 'Car', 'confidence': 0.90, 'bbox_xyxy': [560, 380, 720, 520]}]
        det_b = [{'class': 'Car', 'confidence': 0.90, 'bbox_xyxy': [560, 380, 720, 520]}]
        o_leg = tr_legacy.update(det_a, proj, depth_map=dmap)
        o_kf = tr_kf.update(det_b, proj, depth_map=dmap)
        assert len(o_leg) == 1 and len(o_kf) == 1
        zs_legacy.append(o_leg[0][2])
        zs_kf.append(o_kf[0][2])

    std_leg = float(np.std(np.diff(zs_legacy[4:])))
    std_kf = float(np.std(np.diff(zs_kf[4:])))
    assert std_kf < std_leg * 0.70, f'Expected CV-Kalman diff-std ({std_kf:.3f}) < 0.7 * legacy ({std_leg:.3f})'


def test_track_coasting_extrapolates_and_recycles():
    proj = MonocularGroundProjector(1280, 720)
    tr_kf = SimpleBEVTracker(enable_temporal_filter=True, coast_frames=3, max_age=3)
    tr_leg = SimpleBEVTracker(enable_temporal_filter=False, max_age=3)

    # Establish a vehicle approaching at ~1.0 m/frame for 5 frames
    tid_kf = None
    last_z = None
    for k in range(5):
        z_true = 30.0 - k * 1.0
        dmap = np.full((720, 1280), z_true, dtype=np.float32)
        okf = tr_kf.update([{'class': 'Car', 'confidence': 0.90, 'bbox_xyxy': [560, 380, 720, 520]}], proj, depth_map=dmap)
        oleg = tr_leg.update([{'class': 'Car', 'confidence': 0.90, 'bbox_xyxy': [560, 380, 720, 520]}], proj, depth_map=dmap)
        assert len(okf) == 1 and len(oleg) == 1
        tid_kf, last_z = okf[0][7], okf[0][2]

    # Drop detections for 3 consecutive frames: KF coasts with negative z velocity, legacy disappears at miss #2
    coasted_zs = []
    for miss in range(1, 4):
        okf = tr_kf.update([], proj)
        oleg = tr_leg.update([], proj)
        assert len(okf) == 1 and okf[0][7] == tid_kf, f'miss {miss}: expected coasted track {tid_kf}, got {okf}'
        coasted_zs.append(okf[0][2])
        if miss >= 2:
            assert len(oleg) == 0, f'legacy should not emit at miss {miss}: {oleg}'
    assert coasted_zs[0] < last_z and coasted_zs[1] < coasted_zs[0] and coasted_zs[2] < coasted_zs[1], coasted_zs

    # Miss #4 exceeds coast_frames=3 -> track is recycled/removed
    assert tr_kf.update([], proj) == []

    # Single-hit low-conf detection should NOT coast when dropped
    tr_blip = SimpleBEVTracker(enable_temporal_filter=True, coast_frames=3, high_conf_thr=0.40)
    assert len(tr_blip.update([{'class': 'Car', 'confidence': 0.41, 'bbox_xyxy': [560, 380, 720, 520]}], proj)) == 1
    assert tr_blip.update([], proj) == []


def test_depth_backend_registry_fallback_and_scene_cut_reset():
    from src.models.metric_depth import (
        SUPPORTED_DEPTH_BACKENDS,
        create_depth_estimator,
        depth_backend_availability,
    )
    from src.models.video_perception_engine import DualModeVideoPerception

    avail = depth_backend_availability()
    assert set(SUPPORTED_DEPTH_BACKENDS).issubset(avail.keys())
    assert avail['da3_small']['metric'] is False

    # Requesting an unavailable backend with allow_fallback=False raises clearly
    if not avail['da3_small']['available']:
        try:
            create_depth_estimator('da3_small', allow_fallback=False)
            assert False, 'Expected ImportError for unavailable da3_small'
        except ImportError as exc:
            assert 'da3_small' in str(exc)

    # Verify reset_state() is invoked on hard scene cuts for streaming depth estimators
    class _StubStreamingDepth:
        backend_name = 'mvda_small'

        def __init__(self):
            self.calls = 0
            self.resets = 0
            self.device = type('D', (), {'type': 'cpu'})()

        def reset_state(self):
            self.resets += 1

        def infer_depth_meters(self, frame_bgr):
            self.calls += 1
            return np.full(frame_bgr.shape[:2], 15.0 + self.calls, dtype=np.float32)

        def to_cpu_fallback(self):
            pass

    eng = DualModeVideoPerception(mode='realtime', device='cpu', depth_backend='mvda_small')
    assert eng.depth_interval == 1 and eng.enable_temporal_filter is True and eng.coast_frames == 3
    stub = _StubStreamingDepth()
    eng._depth_estimator = stub
    f_day = np.full((64, 64, 3), 140, dtype=np.uint8)
    f_night = np.full((64, 64, 3), 15, dtype=np.uint8)
    eng.infer_depth(f_day, frame_index=0)
    eng.infer_depth(f_day, frame_index=1)
    assert stub.resets == 0 and stub.calls == 2
    eng.infer_depth(f_night, frame_index=2)
    assert stub.resets == 1 and stub.calls == 3


def test_ego_hood_reflection_filter_and_close_car_preservation():
    from src.models.video_perception_engine import (
        DualModeVideoPerception,
        EgoHoodReflectionFilter,
        is_ego_hood_geometry,
    )

    flt = EgoHoodReflectionFilter(enabled=True)
    # Beijing f00 / f05 / f26 ego-hood reflection bboxes on 960x540
    hood_f00 = {'class': 'Car', 'confidence': 0.413, 'bbox_xyxy': [86.2, 398.2, 950.2, 536.2]}
    hood_f05 = {'class': 'Car', 'confidence': 0.702, 'bbox_xyxy': [156.8, 403.1, 928.5, 536.6]}
    hood_f26 = {'class': 'Car', 'confidence': 0.296, 'bbox_xyxy': [147.6, 404.2, 851.2, 536.2]}
    assert is_ego_hood_geometry(hood_f00, 960, 540)
    assert is_ego_hood_geometry(hood_f05, 960, 540)
    assert is_ego_hood_geometry(hood_f26, 960, 540)

    # Legitimate close cars MUST be preserved:
    # 1. Close leading vehicle filling the ego lane right in front (tall, realistic aspect ~1.4)
    close_lead = {'class': 'Car', 'confidence': 0.92, 'bbox_xyxy': [200.0, 140.0, 760.0, 535.0]}
    # 2. Close side-parked KITTI cars touching the bottom edge (real f02 & f14 detections on 1242x374)
    kitti_left = {'class': 'Car', 'confidence': 0.945, 'bbox_xyxy': [0.5, 206.6, 401.7, 373.3]}
    kitti_right = {'class': 'Car', 'confidence': 0.938, 'bbox_xyxy': [858.2, 187.7, 1242.0, 372.3]}
    # 3. Beijing f21 real left-side car previously hijacked onto track #5
    bj_f21_left = {'class': 'Car', 'confidence': 0.735, 'bbox_xyxy': [0.3, 259.5, 170.2, 533.2]}
    assert not is_ego_hood_geometry(close_lead, 960, 540)
    assert not is_ego_hood_geometry(kitti_left, 1242, 374)
    assert not is_ego_hood_geometry(kitti_right, 1242, 374)
    assert not is_ego_hood_geometry(bj_f21_left, 960, 540)

    kept, dropped = flt.filter_frame([hood_f00, close_lead, bj_f21_left], 960, 540)
    assert dropped == 1 and len(kept) == 2 and kept[0] is close_lead and kept[1] is bj_f21_left

    # Cross-frame static confirmation catches slightly taller bottom windshield glare (aspect ~3.1)
    glare = {'class': 'Car', 'confidence': 0.50, 'bbox_xyxy': [120.0, 310.0, 840.0, 536.0]}
    assert not is_ego_hood_geometry(glare, 960, 540)
    flt.reset()
    k1, d1 = flt.filter_frame([glare], 960, 540)
    k2, d2 = flt.filter_frame([glare], 960, 540)
    k3, d3 = flt.filter_frame([glare], 960, 540)
    assert (len(k1), d1) == (1, 0) and (len(k2), d2) == (1, 0) and (len(k3), d3) == (0, 1)

    # Disabled switch passes all detections through untouched; profile defaults match dashcam vs KITTI roof cam
    flt_off = EgoHoodReflectionFilter(enabled=False)
    k_off, d_off = flt_off.filter_frame([hood_f00], 960, 540)
    assert len(k_off) == 1 and d_off == 0
    assert DualModeVideoPerception(device='cpu', detector_profile='china_general').filter_ego_hood is True
    assert DualModeVideoPerception(device='cpu', detector_profile='kitti_locked').filter_ego_hood is False


def test_cipv_selection_and_ttc_boundary_guards():
    from src.models.monocular_3d_lift import CIPVRiskEstimator, compute_ttc_and_risk

    # Boundary guards: zero speed, receding speed, NaN/inf, ultra-close range
    assert compute_ttc_and_risk(20.0, 0.0) == (None, 'safe')
    assert compute_ttc_and_risk(20.0, 3.5) == (None, 'safe')
    assert compute_ttc_and_risk(20.0, float('nan')) == (None, 'safe')
    assert compute_ttc_and_risk(20.0, -0.1) == (None, 'safe')
    ttc_c, risk_c = compute_ttc_and_risk(15.0, -4.0)
    assert ttc_c == 3.75 and risk_c == 'caution', (ttc_c, risk_c)
    ttc_w, risk_w = compute_ttc_and_risk(10.0, -5.0)
    assert ttc_w == 2.0 and risk_w == 'warning', (ttc_w, risk_w)
    # Very close vehicle triggers warning even if speed is stationary
    assert compute_ttc_and_risk(6.0, 0.0) == (None, 'warning')

    ego_path = [[0.0, 4.0], [0.0, 20.0], [0.0, 40.0]]
    est = CIPVRiskEstimator(fps=10.0)

    # Empty frame -> safe clear state
    c0, _ = est.update(0, [], ego_path)
    assert c0['has_cipv'] is False and c0['risk_level'] == 'safe' and c0['ttc_s'] is None

    # Adjacent-lane closer car (x=4.5, z=10) must NOT override ego-lane lead car (x=0.3, z=20)
    objs_f1 = [
        [0, 4.5, 10.0, 1.85, 4.45, 1.55, 0.0, 1, 0.9],
        [0, 0.3, 20.0, 1.85, 4.45, 1.55, 0.0, 2, 0.9],
    ]
    c1, m1 = est.update(1, objs_f1, ego_path)
    assert c1['has_cipv'] and c1['track_id'] == 2 and m1[2]['is_cipv'] and not m1[1]['is_cipv']

    # Same-frame duplicate index (df=0) must not divide by zero
    c1_dup, _ = est.update(1, objs_f1, ego_path)
    assert c1_dup['track_id'] == 2

    # Lead car closes rapidly (-1.0m / 0.1s = -10 m/s): 19m -> TTC=1.9s -> warning
    objs_f2 = [[0, 0.3, 19.0, 1.85, 4.45, 1.55, 0.0, 2, 0.9]]
    c2, _ = est.update(2, objs_f2, ego_path)
    assert c2['rel_speed_mps'] == -10.0 and c2['ttc_s'] == 1.9 and c2['risk_level'] == 'warning', c2

    # Receding car (+1.0m / 0.1s = +10 m/s) -> finite positive speed, ttc_s is None
    est_rec = CIPVRiskEstimator(fps=10.0)
    est_rec.update(0, [[0, 0.0, 20.0, 1.85, 4.45, 1.55, 0.0, 9, 0.9]], ego_path)
    cr, _ = est_rec.update(1, [[0, 0.0, 21.0, 1.85, 4.45, 1.55, 0.0, 9, 0.9]], ego_path)
    assert cr['rel_speed_mps'] == 10.0 and cr['ttc_s'] is None and cr['risk_level'] == 'safe', cr


def test_longrun_track_and_cipv_cache_bounds():
    from src.models.monocular_3d_lift import CIPVRiskEstimator

    proj = MonocularGroundProjector(1280, 720)
    tr = SimpleBEVTracker(max_active_tracks=32, max_age=3, coast_frames=3)
    cipv = CIPVRiskEstimator(fps=25.0, max_history_tracks=32, max_stale_frames=10)
    ego_path = [[0.0, 4.0], [0.0, 40.0]]

    for fi in range(250):
        # Burst 45 distinct well-separated detections across several frames to stress eviction
        dets = [
            {'class': 'Car', 'confidence': 0.85, 'bbox_xyxy': [float(50 + (k * 26) % 1140), 380.0, float(80 + (k * 26) % 1140), 420.0]}
            for k in range(45)
        ]
        objs_3d = tr.update(dets, proj)
        cipv.update(fi, objs_3d, ego_path)
        assert len(tr._tracks) <= 32, f'Active track cache leaked at f{fi}: {len(tr._tracks)}'
        assert len(cipv._history) <= 32, f'CIPV history leaked at f{fi}: {len(cipv._history)}'


def test_reality_view_cipv_corridor_views_and_trails():
    rv = (ROOT / 'tools/reality_view.html').read_text(encoding='utf-8')
    assert 'clearDynamic' not in rv
    for token in ('btnChase', 'btnBev', 'btnFree', 'cipvHud', 'cipvRingMesh', 'trailFreePool', 'vertexColors'):
        assert token in rv, f'Missing expected token in reality_view.html: {token}'


def test_lane_temporal_fusion_ema_reduces_lateral_jitter():
    from src.models.monocular_3d_lift import LaneTemporalSmoother

    sm = LaneTemporalSmoother(enabled=True, ema_alpha=0.40, coast_frames=3)
    zs = [6.0, 12.0, 18.0, 24.0, 30.0]
    raw_xs, smooth_xs = [], []
    for k in range(20):
        jitter = 0.28 if (k % 2 == 0) else -0.28
        left_raw = [[-1.80 + jitter + 0.002 * (z ** 2), z] for z in zs]
        right_raw = [[1.80 - jitter + 0.002 * (z ** 2), z] for z in zs]
        out = sm.update([left_raw, right_raw])
        assert len(out) == 2
        left_out = min(out, key=lambda seg: seg[0][0])
        assert all(left_out[i][1] < left_out[i + 1][1] for i in range(len(left_out) - 1))
        raw_xs.append(left_raw[1][0])
        # Interpolate x at z=12.0
        x12 = float(np.interp(12.0, [p[1] for p in left_out], [p[0] for p in left_out]))
        smooth_xs.append(x12)

    raw_dx_std = float(np.std(np.diff(raw_xs)))
    smooth_dx_std = float(np.std(np.diff(smooth_xs)))
    assert smooth_dx_std < 0.55 * raw_dx_std, f'Expected strong lateral smoothing: {smooth_dx_std:.4f} vs {raw_dx_std:.4f}'


def test_lane_temporal_fusion_glare_coasting_and_expiry():
    from src.models.monocular_3d_lift import LaneTemporalSmoother

    sm = LaneTemporalSmoother(enabled=True, ema_alpha=0.45, coast_frames=3, coast_decay=0.70)
    zs = [6.0, 14.0, 22.0, 30.0]
    lane_l = [[-1.85, z] for z in zs]
    lane_r = [[1.85, z] for z in zs]

    # Establish tracks across 3 normal frames
    for _ in range(3):
        out = sm.update([lane_l, lane_r])
        assert len(out) == 2 and sm.last_coasted_count == 0

    # Simulate headlight glare blackout for 3 frames -> both lanes hold with decaying weights
    prev_weights = [tr['weight'] for tr in sm._tracks.values()]
    for miss in range(1, 4):
        out = sm.update([])
        assert len(out) == 2 and sm.last_coasted_count == 2, f'miss {miss}: expected 2 coasted lanes, got {len(out)}'
        cur_weights = [tr['weight'] for tr in sm._tracks.values()]
        assert all(cw < pw for cw, pw in zip(cur_weights, prev_weights))
        prev_weights = cur_weights

    # Miss #4 exceeds coast_frames=3 -> tracks automatically released
    out_exp = sm.update([])
    assert out_exp == [] and sm.last_coasted_count == 0 and len(sm._tracks) == 0

    # Single-hit transient noise blip must NOT coast when dropped
    sm_blip = LaneTemporalSmoother(enabled=True, coast_frames=3, min_coast_hits=2)
    assert len(sm_blip.update([lane_l])) == 1
    assert sm_blip.update([]) == [] and sm_blip.last_coasted_count == 0

    # Anti-crossing guard: a coasted track that crosses an active lane must be suppressed (no X-ghost)
    sm_x = LaneTemporalSmoother(enabled=True, coast_frames=3, min_coast_hits=2)
    diag_old = [[0.5, 6.0], [1.5, 14.0], [2.5, 22.0], [3.5, 30.0]]
    for _ in range(3):
        sm_x.update([diag_old], lanes_2d=[[[500.0, 480.0], [560.0, 320.0]]])
    diag_cross = [[3.2, 6.0], [2.2, 14.0], [1.2, 22.0], [0.2, 30.0]]
    out_x = sm_x.update([diag_cross], lanes_2d=[[[700.0, 480.0], [500.0, 320.0]]])
    assert len(out_x) == 1 and sm_x.last_coasted_count == 0 and sm_x.last_coasted_lanes_2d == []

    # Hard scene-cut reset clears all lane tracks immediately so old lanes never bleed onto new scenes
    sm_x.reset()
    assert sm_x.update([]) == [] and len(sm_x._tracks) == 0


def test_lane_temporal_fusion_disabled_passthrough_and_cache_cap():
    from src.models.monocular_3d_lift import LaneTemporalSmoother
    from src.models.video_perception_engine import DualModeVideoPerception

    sample = [[[-1.8, 6.0], [-1.8, 18.0]], [[1.8, 6.0], [1.8, 18.0]]]
    sm_off = LaneTemporalSmoother(enabled=False, coast_frames=3)
    assert sm_off.update(sample) == sample
    assert sm_off.update([]) == [] and sm_off.last_coasted_count == 0

    # Bounded cache stress test over 150 frames with rotating lane positions
    sm_cap = LaneTemporalSmoother(enabled=True, coast_frames=3, max_tracks=16)
    for fi in range(150):
        burst = [[[-18.0 + ((fi * 7 + k * 2) % 36), 6.0], [-18.0 + ((fi * 7 + k * 2) % 36), 18.0]] for k in range(24)]
        sm_cap.update(burst)
        assert len(sm_cap._tracks) <= 16, f'Lane track cache leaked at f{fi}: {len(sm_cap._tracks)}'

    eng_on = DualModeVideoPerception(device='cpu')
    eng_off = DualModeVideoPerception(device='cpu', enable_lane_temporal_fusion=False)
    assert eng_on.enable_lane_temporal_fusion is True and eng_on.lane_coast_frames == 3
    assert eng_off.enable_lane_temporal_fusion is False and eng_off.model_info()['lane_coast_frames'] == 0


def test_encode_realtime_env_rgbd_masks_sky_hood_and_dynamic_boxes():
    import base64
    import cv2
    from src.models.video_perception_engine import encode_realtime_env_rgbd

    frame = np.full((360, 640, 3), 120, dtype=np.uint8)
    depth = np.full((360, 640), 18.0, dtype=np.float32)
    # Inject a sharp flying-pixel depth jump edge in the middle road band
    depth[180:220, 320:] = 42.0
    objs = [{'class': 'Car', 'confidence': 0.9, 'bbox_xyxy': [100, 160, 220, 280]}]

    d_b64, r_b64 = encode_realtime_env_rgbd(frame, depth, objs, grid_size=(128, 72), z_range=(2.8, 85.0))
    assert d_b64 and r_b64
    d_img = cv2.imdecode(np.frombuffer(base64.b64decode(d_b64), dtype=np.uint8), cv2.IMREAD_UNCHANGED)
    r_img = cv2.imdecode(np.frombuffer(base64.b64decode(r_b64), dtype=np.uint8), cv2.IMREAD_COLOR)
    assert d_img.shape == (72, 128) and d_img.dtype == np.uint8
    assert r_img.shape == (72, 128, 3)
    # Sky top band and ego-hood bottom band must be masked out (0)
    assert int(d_img[:int(0.22 * 72), :].max()) == 0
    assert int(d_img[int(0.92 * 72):, :].max()) == 0
    # Dynamic car box interior must be masked out (0)
    assert int(d_img[34:54, 22:42].max()) == 0
    # Static road area far from car/edge must hold valid quantized depth in [1, 255]
    assert int(d_img[56, 8]) >= 1


def test_lane_interval_refresh_on_scene_cut_and_lighting_flip():
    from unittest.mock import patch
    from src.models.video_perception_engine import DualModeVideoPerception

    frames = [
        np.full((180, 320, 3), 180, dtype=np.uint8),  # f0: day -> refresh
        np.full((180, 320, 3), 182, dtype=np.uint8),  # f1: day -> skip (interval=2)
        np.full((180, 320, 3), 183, dtype=np.uint8),  # f2: day -> refresh (idx % 2 == 0)
        np.full((180, 320, 3), 15, dtype=np.uint8),   # f3: night flip + hard cut -> force refresh
    ]

    class _FakeCap:
        def __init__(self):
            self.i = 0

        def isOpened(self):
            return True

        def get(self, _prop):
            return 10.0

        def read(self):
            if self.i >= len(frames):
                return False, None
            f = frames[self.i]
            self.i += 1
            return True, f

        def release(self):
            pass

    eng = DualModeVideoPerception(mode='realtime', device='cpu', lane_interval=2, enable_env_cloud=False)
    eng._loaded = True
    lane_calls = []

    def _fake_detect_lanes(fr):
        lane_calls.append(int(fr.mean()))
        is_n = float(fr.mean()) < 60.0
        return {'lines': [{'points': [[100, 170], [140, 110]], 'score': 0.9}], 'route': 'clrernet' if is_n else 'segformer_b4', 'lighting': {'is_night': is_n}}

    with patch('cv2.VideoCapture', return_value=_FakeCap()), \
         patch.object(eng, 'detect_objects', return_value=[]), \
         patch.object(eng, 'detect_lanes', side_effect=_fake_detect_lanes), \
         patch.object(eng, 'infer_depth', return_value=None):
        outs = list(eng.iter_process_video('dummy.mp4'))

    assert len(outs) == 4
    assert [o['lane_refreshed'] for o in outs] == [True, False, True, True]
    assert len(lane_calls) == 3 and lane_calls[-1] == 15


def test_roi_lane_draw_and_async_reader_parity():
    from src.models.video_perception_engine import _AsyncVideoReader, draw_annotated_frame

    img = np.full((360, 640, 3), 40, dtype=np.uint8)
    lanes = [{'points': [[200, 350], [280, 220], [310, 180]]}]
    out = draw_annotated_frame(img, [], lanes, {'is_night': False}, 30.0, 'realtime', detector_label='YOLO26s')
    assert out.shape == img.shape and out.dtype == np.uint8
    # Pixels far outside the lane ROI and HUD must remain untouched
    assert np.array_equal(out[300, 580], img[300, 580])
    assert not np.array_equal(out[220, 280], img[220, 280])

    # Verify _AsyncVideoReader returns exact frame count and respects max_frames
    class _SeqCap:
        def __init__(self, n):
            self.n = n
            self.k = 0

        def read(self):
            if self.k >= self.n:
                return False, None
            f = np.full((16, 16, 3), self.k, dtype=np.uint8)
            self.k += 1
            return True, f

    reader = _AsyncVideoReader(_SeqCap(10), max_frames=6, queue_size=3)
    got = []
    try:
        while True:
            ok, fr = reader.read()
            if not ok:
                break
            got.append(int(fr[0, 0, 0]))
    finally:
        reader.close()
    assert got == [0, 1, 2, 3, 4, 5], got


def test_reality_view_v15_risk_track_minimap_and_shortcuts():
    tpl = (ROOT / 'tools/reality_view.html').read_text(encoding='utf-8')
    for token in (
        'id="riskTrack"',
        'id="miniMapWrap"',
        'id="miniMap"',
        'id="tgMiniMap"',
        'populateRiskMarkers',
        'drawMiniMap',
        'setMiniMapVisible',
        'addEventListener("keydown"',
        'ArrowLeft',
        'ArrowRight',
    ):
        assert token in tpl, f'Missing FSD v15 UI token: {token}'
    assert 'clearDynamic' not in tpl


def test_cipv_monocular_shadow_jitter_suppression_and_env_cloud_default():
    from src.models.monocular_3d_lift import CIPVRiskEstimator, LaneTemporalSmoother

    # Monocular shadow jump: 39.0m -> 34.2m over 5 frames (~0.17s) then rebounds to 34.6m
    ego_path = [[0.0, 4.0], [0.0, 20.0], [0.0, 40.0]]
    est = CIPVRiskEstimator(
        fps=29.97,
        speed_ema_alpha=0.25,
        vel_window_s=0.45,
        min_vel_span_s=0.20,
        max_abs_rel_speed_mps=18.0,
        warning_debounce_frames=4,
        max_warning_dist_m=28.0,
    )
    z_seq = [39.0, 39.1, 38.9, 39.0, 38.0, 36.7, 36.2, 35.3, 34.2, 34.6, 34.1, 33.7]
    for fi, z in enumerate(z_seq):
        cipv, _ = est.update(fi, [[0, -0.8, z, 1.85, 4.45, 1.55, 0.0, 60, 0.9]], ego_path)
        assert cipv['risk_level'] != 'warning', f'False warning at f{fi} z={z}: {cipv}'
        if cipv['rel_speed_mps'] is not None:
            assert abs(cipv['rel_speed_mps']) <= 18.0, cipv

    # Tighter lane curvature clamp prevents extreme hooking
    curved = [[-1.8 + 0.025 * ((z - 15.0) ** 2), z] for z in [4.0, 8.0, 12.0, 16.0, 20.0]]
    fit = LaneTemporalSmoother._fit_curve(curved)
    assert fit is not None and abs(float(fit['coeffs'][0])) <= 0.005 + 1e-9, fit

    # Monocular default disables low-res RGB-D env cloud; LiDAR keeps it enabled
    tpl = (ROOT / 'tools/reality_view.html').read_text(encoding='utf-8')
    assert 'const hasLidarCloud = replay.source === "kitti_lidar_5arch"' in tpl
    assert 'showRealEnv = hasLidarCloud' in tpl
    assert 'yu > 4.2' in tpl
    assert 'uMaxPx.value = 6.5' in tpl


def test_no_ghost_coasted_cipv_and_approaching_yaw_and_divider_exclusion():
    from src.models.monocular_3d_lift import CIPVRiskEstimator

    # 1. Approaching car (dz < 0) must not wrap atan2(dx, dz) to ±0.45 sideways yaw
    proj = MonocularGroundProjector(1280, 720)
    tr = SimpleBEVTracker(enable_temporal_filter=True, coast_frames=0, max_age=3)
    for k in range(6):
        # Slightly shifts left while coming closer in z (bigger box)
        x1 = 590 - k * 3
        y2 = 435 + k * 6
        out = tr.update([{'class': 'Car', 'confidence': 0.85, 'bbox_xyxy': [x1, 415, x1 + 32, y2]}], proj)
        assert out, f'Expected active track at k={k}'
        assert abs(out[0][6]) <= 0.35 + 1e-6, f'Approaching yaw exceeded clamp: {out[0][6]}'
        assert out[0][7] in tr.last_active_track_ids
    # When occluded (empty detections) with coast_frames=0, NO ghost car is emitted
    assert tr.update([], proj) == [] and tr.last_active_track_ids == set()

    # 2. Coasted track ID must NOT be promoted to CIPV even if right in front of ego
    ego_path = [[0.0, 4.0], [0.0, 20.0], [0.0, 40.0]]
    est = CIPVRiskEstimator(fps=10.0)
    c_ghost, _ = est.update(0, [[0, 0.0, 20.0, 1.85, 4.45, 1.55, 0.0, 77, 0.4]], ego_path, active_track_ids=set())
    assert c_ghost['has_cipv'] is False, c_ghost

    # 3. Vehicle outside the left solid line / divider (extrapolated) must NOT become CIPV
    left_lanes = [[[-1.8, 5.0], [-1.2, 12.0], [-0.6, 19.0]]]
    c_div, _ = est.update(
        1,
        [[0, -1.85, 34.0, 1.85, 4.45, 1.55, 0.0, 61, 0.5]],
        estimate_ego_path(left_lanes),
        active_track_ids={61},
        lanes_3d=left_lanes,
    )
    assert c_div['has_cipv'] is False, c_div

    # 4. Normal ego-lane lead car remains CIPV
    c_ok, _ = est.update(
        2,
        [[0, 1.2, 24.0, 1.85, 4.45, 1.55, 0.0, 88, 0.9]],
        estimate_ego_path(left_lanes),
        active_track_ids={88},
        lanes_3d=left_lanes,
    )
    assert c_ok['has_cipv'] is True and c_ok['track_id'] == 88, c_ok


def test_fast_oncoming_track_continuity_across_depth_spike():
    proj = MonocularGroundProjector(1280, 720)
    tr = SimpleBEVTracker(enable_temporal_filter=True, coast_frames=0, max_age=3)

    normal_depth = np.full((720, 1280), 22.0, dtype=np.float32)
    spike_depth = np.full((720, 1280), 65.0, dtype=np.float32)

    out0 = tr.update([{'class': 'Car', 'confidence': 0.85, 'bbox_xyxy': [210, 424, 334, 487]}], proj, depth_map=normal_depth)
    out1 = tr.update([{'class': 'Car', 'confidence': 0.85, 'bbox_xyxy': [190, 422, 320, 491]}], proj, depth_map=normal_depth)
    assert out0 and out1 and out0[0][7] == out1[0][7]
    tid = out0[0][7]
    z_before = out1[0][2]

    # Sudden 25m+ stale-depth background spike (65m vs z_prior ~22m) on same car (high 2D IoU)
    out2 = tr.update([{'class': 'Car', 'confidence': 0.85, 'bbox_xyxy': [171, 420, 307, 495]}], proj, depth_map=spike_depth)
    assert out2 and out2[0][7] == tid, f'Track ID broke on depth spike: expected {tid}, got {out2}'
    assert abs(out2[0][2] - z_before) <= 5.0, f'Vehicle teleported in z: {z_before} -> {out2[0][2]}'


def test_oncoming_left_car_heading_and_diagonal_lane_slash_rejection():
    from src.models.monocular_3d_lift import LaneTemporalSmoother

    # 1. Confirmed left-side oncoming car (x < -2.2, closing fast) flips heading to ~pi (facing ego)
    proj = MonocularGroundProjector(1280, 720)
    tr = SimpleBEVTracker(enable_temporal_filter=True, coast_frames=0, max_age=3)
    out = []
    for k in range(5):
        z_true = 45.0 - k * 1.5
        dmap = np.full((720, 1280), z_true, dtype=np.float32)
        out = tr.update([{'class': 'Car', 'confidence': 0.85, 'bbox_xyxy': [280, 420, 360, 470]}], proj, depth_map=dmap)
    assert out and out[0][1] < -2.2 and abs(out[0][6]) > 2.5, f'Expected oncoming yaw ~pi, got {out}'

    # 2. Diagonal cross-lane slash (-0.21 slope) is dropped against parallel highway lanes (+0.02 slope)
    sm = LaneTemporalSmoother(enabled=True, ema_alpha=0.40, coast_frames=3)
    left_main = [[-2.1, 5.0], [-1.5, 20.0], [-0.9, 35.0], [-0.3, 50.0]]
    right_main = [[2.2, 16.0], [2.4, 28.0], [2.6, 40.0], [2.8, 52.0]]
    diag_slash = [[5.54, 22.7], [4.42, 28.1], [3.31, 33.6]]
    lanes_out = sm.update([left_main, right_main, diag_slash])
    assert len(lanes_out) == 2, f'Diagonal slash should be rejected: {lanes_out}'
    for seg in lanes_out:
        dx_dz = (seg[-1][0] - seg[0][0]) / max(0.1, seg[-1][1] - seg[0][1])
        assert abs(dx_dz) < 0.14, f'Unexpected diagonal lane slope: {dx_dz} in {seg}'


def test_backfill_oncoming_headings_and_yaw_snap_guard():
    from src.models.video_perception_engine import backfill_oncoming_headings

    frames = [
        {'objects': [[0, -10.0, 50.0, 1.85, 4.45, 1.55, 0.08, 42, 0.8], [0, 4.0, 30.0, 1.85, 4.45, 1.55, 0.02, 7, 0.9]]},
        {'objects': [[0, -10.5, 48.0, 1.85, 4.45, 1.55, 0.10, 42, 0.8]]},
        {'objects': [[0, -11.0, 46.0, 1.85, 4.45, 1.55, 3.24, 42, 0.8]]},
    ]
    n = backfill_oncoming_headings(frames)
    assert n == 2, n
    assert frames[0]['objects'][0][6] > 3.0 and frames[1]['objects'][0][6] > 3.0
    assert abs(frames[0]['objects'][1][6] - 0.02) < 1e-6

    tpl = (ROOT / 'tools/reality_view.html').read_text(encoding='utf-8')
    assert 'Math.abs(dYaw) > 1.8' in tpl


def test_ego_path_smooth_no_kink_on_single_sided_handoff():
    # Exact frame-0 lanes where right-only hands off to left-only between z=12m and z=16m
    lanes_f0 = [[[-1.63, 14.4], [0.13, 32.9]], [[2.93, 9.2], [2.83, 13.5]]]
    path = estimate_ego_path(lanes_f0)
    assert len(path) == 8
    assert abs(path[0][0]) <= 0.6, f'ego_path starts too far off-center: {path}'
    # Check smooth curve without S-kink using normalized slopes (z_grid spacing is non-uniform: 4/6/8 m)
    slopes = [(path[i + 1][0] - path[i][0]) / (path[i + 1][1] - path[i][1]) for i in range(len(path) - 1)]
    assert max(abs(slopes[i + 1] - slopes[i]) for i in range(len(slopes) - 1)) < 0.03, (path, slopes)


def test_polish_replay_frames_and_fsd_visual_polish():
    from src.models.video_perception_engine import polish_replay_frames

    frames = [
        {'objects': [[0, -10.0, 50.0, 1.85, 4.45, 1.55, 0.05, 10, 0.8], [0, 8.0, 60.0, 1.85, 4.45, 1.55, 0.0, 99, 0.45]]},
        {'objects': [[0, -10.4, 48.5, 1.85, 4.45, 1.55, 0.06, 10, 0.8]]},
        {'objects': [[0, -10.8, 35.0, 1.85, 4.45, 1.55, 0.04, 10, 0.8]]},  # 13m single-frame spike
        {'objects': [[0, -11.2, 45.5, 1.85, 4.45, 1.55, 0.05, 10, 0.8]]},
    ]
    stats = polish_replay_frames(frames)
    assert stats['blips_dropped'] == 1, stats
    assert all(int(r[7]) != 99 for fr in frames for r in fr['objects'])
    # Trajectory-inferred oncoming car (never hit tracker abs(yaw)>2.2) gets aligned to ~pi
    assert all(abs(r[6]) > 2.5 for fr in frames for r in fr['objects']), frames
    # Single-frame 13m depth spike at f2 is rejected & smoothed smoothly between 48.5 and 45.5
    z2 = frames[2]['objects'][0][2]
    assert 45.5 <= z2 <= 48.5, f'Depth spike not smoothed: {z2}'

    tpl = (ROOT / 'tools/reality_view.html').read_text(encoding='utf-8')
    for tok in (
        'new THREE.PlaneGeometry(46, ROAD_LEN)',
        'laneWhiteGlowMat',
        'laneWhiteCoreMat',
        'laneOuterCoreMat',
        'const epCur = [[0, 2.25]];',
        't * t * (3 - 2 * t)',
        'isYellowLeft',
    ):
        assert tok in tpl, f'Missing FSD polish token: {tok}'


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
    test_kalman_smoothing_reduces_depth_jitter()
    test_track_coasting_extrapolates_and_recycles()
    test_depth_backend_registry_fallback_and_scene_cut_reset()
    test_ego_hood_reflection_filter_and_close_car_preservation()
    test_cipv_selection_and_ttc_boundary_guards()
    test_longrun_track_and_cipv_cache_bounds()
    test_reality_view_cipv_corridor_views_and_trails()
    test_lane_temporal_fusion_ema_reduces_lateral_jitter()
    test_lane_temporal_fusion_glare_coasting_and_expiry()
    test_lane_temporal_fusion_disabled_passthrough_and_cache_cap()
    test_encode_realtime_env_rgbd_masks_sky_hood_and_dynamic_boxes()
    test_lane_interval_refresh_on_scene_cut_and_lighting_flip()
    test_roi_lane_draw_and_async_reader_parity()
    test_reality_view_v15_risk_track_minimap_and_shortcuts()
    test_cipv_monocular_shadow_jitter_suppression_and_env_cloud_default()
    test_no_ghost_coasted_cipv_and_approaching_yaw_and_divider_exclusion()
    test_fast_oncoming_track_continuity_across_depth_spike()
    test_oncoming_left_car_heading_and_diagonal_lane_slash_rejection()
    test_backfill_oncoming_headings_and_yaw_snap_guard()
    test_ego_path_smooth_no_kink_on_single_sided_handoff()
    test_polish_replay_frames_and_fsd_visual_polish()
    print('ALL 33 test_video_reality_view tests PASSED')
