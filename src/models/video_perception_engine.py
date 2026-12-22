"""Dual-mode (realtime & high-quality) video perception + Tesla FSD Three.js Reality View exporter."""
from __future__ import annotations

import base64
from collections import Counter
import json
import os
from pathlib import Path
import time

import cv2
import numpy as np

from src.models.coco_road_adapter import COCO_ROAD_IDS, map_coco_to_song_classes
from src.models.lane_adaptive import AdaptiveLaneDetector, classify_lighting
from src.models.metric_depth import MetricDepthEstimator, resolve_default_depth_dir
from src.models.monocular_3d_lift import (
    CLASSES,
    MonocularGroundProjector,
    SimpleBEVTracker,
    estimate_ego_path,
)

ROOT = Path(__file__).resolve().parents[2]
YOLO11M_WEIGHTS = ROOT / 'outputs/three_class/yolo/yolo11m_3class_1280_amp_seed666/weights/best.pt'
YOLOV8S_WEIGHTS = ROOT / 'outputs/three_class/yolo/yolov8s_3class_1024_amp_seed666/weights/best.pt'
YOLO26S_CANDIDATES = (
    Path('/mnt/c/Users/27676/AI/external/yolo26/yolo26s.pt'),
    Path(r'C:\Users\27676\AI\external\yolo26\yolo26s.pt'),
)
YOLO26M_CANDIDATES = (
    Path('/mnt/c/Users/27676/AI/external/yolo26/yolo26m.pt'),
    Path(r'C:\Users\27676\AI\external\yolo26\yolo26m.pt'),
)
REALITY_TEMPLATE = ROOT / 'tools/reality_view.html'
THREE_JS_ASSET = ROOT / 'tools/assets/three.min.js'

BOX_COLORS = {
    'Car': (242, 194, 72),
    'Pedestrian': (92, 178, 255),
    'Cyclist': (240, 152, 206),
}


def resolve_yolo26_weights(variant: str = 's') -> Path | None:
    cands = YOLO26S_CANDIDATES if variant == 's' else YOLO26M_CANDIDATES
    for p in cands:
        if p.is_file():
            return p
    return None


def render_reality_view_html(packet: dict) -> str:
    """Embed replay packet and offline Three.js bundle into standalone HTML."""
    html = REALITY_TEMPLATE.read_text(encoding='utf-8')
    three_src = THREE_JS_ASSET.read_text(encoding='utf-8') if THREE_JS_ASSET.is_file() else ''
    html = html.replace('__THREE_JS_INLINE__', three_src, 1)
    packet_json = json.dumps(packet, separators=(',', ':'), allow_nan=False)
    return html.replace('__REPLAY_DATA__', packet_json, 1)


def draw_annotated_frame(
    frame_bgr: np.ndarray,
    objects: list[dict],
    lanes: list,
    lighting: dict,
    fps_val: float,
    mode: str,
    *,
    detector_label: str = '',
    depth_active: bool = False,
) -> np.ndarray:
    overlay = frame_bgr.copy()
    glow = frame_bgr.copy()

    for line in lanes:
        pts_raw = line['points'] if isinstance(line, dict) else line
        if len(pts_raw) < 2:
            continue
        arr = np.rint(np.asarray(pts_raw, dtype=np.float32)).astype(np.int32)
        cv2.polylines(glow, [arr], False, (255, 224, 96), 8, cv2.LINE_AA)
        cv2.polylines(overlay, [arr], False, (255, 245, 195), 2, cv2.LINE_AA)
    cv2.addWeighted(glow, 0.35, overlay, 0.65, 0.0, overlay)

    for obj in objects:
        if obj.get('track_id') is None and float(obj.get('confidence', 0.0)) < 0.25:
            continue
        cls_name = obj['class']
        x1, y1, x2, y2 = (int(round(v)) for v in obj['bbox_xyxy'])
        color = BOX_COLORS.get(cls_name, (230, 230, 230))
        cv2.rectangle(overlay, (x1, y1), (x2, y2), color, 2, cv2.LINE_AA)
        tid = obj.get('track_id')
        tag = f"{cls_name} {obj['confidence']:.2f}" + (f" #{tid}" if tid is not None else '')
        (tw, th), _ = cv2.getTextSize(tag, cv2.FONT_HERSHEY_SIMPLEX, 0.46, 1)
        ty = max(th + 6, y1)
        cv2.rectangle(overlay, (x1, ty - th - 6), (x1 + tw + 8, ty + 2), color, -1)
        cv2.putText(overlay, tag, (x1 + 4, ty - 2), cv2.FONT_HERSHEY_SIMPLEX, 0.46, (18, 22, 26), 1, cv2.LINE_AA)

    mode_txt = 'REALTIME' if mode == 'realtime' else 'HQ-0.7500'
    light_txt = 'NIGHT' if lighting.get('is_night') else 'DAY'
    depth_txt = 'DEPTH-M' if depth_active else 'IPM'
    det_txt = f' | {detector_label}' if detector_label else ''
    hud = f"SONG | {mode_txt}{det_txt} | {depth_txt} | {light_txt} | {fps_val:.1f} FPS"
    (hw, hh), _ = cv2.getTextSize(hud, cv2.FONT_HERSHEY_SIMPLEX, 0.48, 1)
    cv2.rectangle(overlay, (10, 10), (22 + hw, 22 + hh), (14, 22, 28), -1)
    cv2.rectangle(overlay, (10, 10), (22 + hw, 22 + hh), (88, 208, 240), 1)
    cv2.putText(overlay, hud, (16, 16 + hh), cv2.FONT_HERSHEY_SIMPLEX, 0.48, (226, 244, 248), 1, cv2.LINE_AA)
    return overlay


class DualModeVideoPerception:
    """Unified dual-mode engine for arbitrary Chinese/KITTI monocular driving videos."""

    def __init__(
        self,
        mode: str = 'realtime',
        device: str | None = None,
        conf: float = 0.18,
        detector_profile: str = 'china_general',
        use_metric_depth: bool = True,
    ):
        if mode not in ('realtime', 'high_quality'):
            raise ValueError(f'Unsupported mode: {mode}')
        if detector_profile not in ('china_general', 'kitti_locked'):
            raise ValueError(f'Unsupported detector_profile: {detector_profile}')
        import torch

        self.mode = mode
        self.conf = float(conf)
        self.detector_profile = detector_profile
        self.use_metric_depth = bool(use_metric_depth)
        if device is None or device == 'auto':
            self.device = 'cuda' if torch.cuda.is_available() else 'cpu'
        else:
            self.device = device
        self._yolo_primary = None
        self._yolo_cyclist = None
        self._active_profile = None
        self._active_obj_label = ''
        self._lane_rt_day = None
        self._lane_rt_night = None
        self._lane_hq = None
        self._depth_estimator: MetricDepthEstimator | None = None
        self._loaded = False

    def _ensure_loaded(self) -> None:
        if self._loaded:
            return
        import torch

        os.environ.setdefault('YOLO_CONFIG_DIR', str(ROOT / 'outputs/video_perception/.ultralytics'))
        os.environ.setdefault('MPLCONFIGDIR', str(ROOT / 'outputs/video_perception/.matplotlib'))
        from ultralytics import YOLO

        use_half = self.device == 'cuda'

        # 1. Object Detector
        y26_path = resolve_yolo26_weights('s' if self.mode == 'realtime' else 'm') if self.detector_profile == 'china_general' else None
        if y26_path is not None:
            self._yolo_primary = YOLO(str(y26_path))
            self._yolo_cyclist = None
            self._active_profile = 'china_general'
            self._active_obj_label = f"YOLO26{y26_path.stem[-1].lower()}"
        elif self.mode == 'realtime':
            self._yolo_primary = YOLO(str(YOLOV8S_WEIGHTS))
            self._yolo_cyclist = None
            self._active_profile = 'kitti_locked'
            self._active_obj_label = 'YOLOv8s-KITTI'
        else:
            if YOLO11M_WEIGHTS.is_file():
                self._yolo_primary = YOLO(str(YOLO11M_WEIGHTS))
                self._yolo_cyclist = YOLO(str(YOLOV8S_WEIGHTS))
                self._active_obj_label = 'YOLO11m+v8s-KITTI'
            else:
                self._yolo_primary = YOLO(str(YOLOV8S_WEIGHTS))
                self._yolo_cyclist = None
                self._active_obj_label = 'YOLOv8s-KITTI'
            self._active_profile = 'kitti_locked'

        # 2. Lane Detector
        if self.mode == 'realtime':
            from src.models.lane_segformer import (
                SegFormerLaneDetector,
                resolve_default_b4_config_dir,
                resolve_default_b4_weights_path,
                resolve_default_config_dir,
                resolve_default_weights_path,
            )

            b4_w, b4_c = resolve_default_b4_weights_path(), resolve_default_b4_config_dir()
            b2_w, b2_c = resolve_default_weights_path(), resolve_default_config_dir()
            if b4_w.is_file() and (b4_c / 'config.json').is_file():
                self._lane_rt_day = ('segformer_b4', SegFormerLaneDetector(weights_path=b4_w, config_dir=b4_c, device=self.device, use_fp16=use_half))
            elif b2_w.is_file() and (b2_c / 'config.json').is_file():
                self._lane_rt_day = ('segformer_b2', SegFormerLaneDetector(weights_path=b2_w, config_dir=b2_c, device=self.device, use_fp16=use_half))
            else:
                self._lane_rt_day = ('none', None)
        else:
            self._lane_hq = AdaptiveLaneDetector(device=self.device)

        # 3. Metric Depth Estimator (graceful CPU fallback if 4 GB VRAM is tight)
        if self.use_metric_depth and (resolve_default_depth_dir() / 'config.json').is_file():
            try:
                self._depth_estimator = MetricDepthEstimator(device=self.device, use_fp16=use_half)
            except RuntimeError:
                if torch.cuda.is_available():
                    torch.cuda.empty_cache()
                self._depth_estimator = MetricDepthEstimator(device='cpu', use_fp16=False)
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
        self._loaded = True

    def _get_rt_night_lane(self):
        if self._lane_rt_night is None:
            from tools.run_clrernet_cpu import WEIGHTS, load_model, predict as predict_clrernet

            model, _ = load_model(WEIGHTS)
            model.eval()
            self._lane_rt_night = (model, predict_clrernet)
        return self._lane_rt_night

    def model_info(self) -> dict:
        depth_desc = (
            f"Depth-Anything-V2-Metric-Small ({self._depth_estimator.device.type})"
            if self._depth_estimator is not None
            else 'IPM flat-ground fallback'
        )
        lane_desc = (
            f"{self._lane_rt_day[0] if self._lane_rt_day else 'segformer_b4'} (day) / CLRerNet (night)"
            if self.mode == 'realtime'
            else 'Stage 9 AdaptiveLaneDetector 5-model (0.7500 day / 0.7532 night)'
        )
        return {
            'mode': self.mode,
            'detector_profile': self._active_profile or self.detector_profile,
            'object_model': self._active_obj_label or self.detector_profile,
            'lane_model': lane_desc,
            'depth_model': depth_desc,
            'device': self.device,
        }

    def infer_depth(self, frame_bgr: np.ndarray) -> np.ndarray | None:
        if self._depth_estimator is None:
            return None
        try:
            return self._depth_estimator.infer_depth_meters(frame_bgr)
        except RuntimeError:
            self._depth_estimator.to_cpu_fallback()
            return self._depth_estimator.infer_depth_meters(frame_bgr)

    def detect_objects(self, frame_bgr: np.ndarray) -> list[dict]:
        self._ensure_loaded()
        use_half = self.device == 'cuda'
        if self._active_profile == 'china_general':
            imgsz = 640 if self.mode == 'realtime' else 960
            res, = self._yolo_primary.predict(
                frame_bgr, device=self.device, imgsz=imgsz, conf=self.conf,
                iou=0.65, half=use_half, max_det=200, classes=list(COCO_ROAD_IDS), verbose=False,
            )
            raw = [
                {'coco_id': int(c), 'confidence': float(s), 'bbox_xyxy': b}
                for b, s, c in zip(res.boxes.xyxy.cpu().tolist(), res.boxes.conf.cpu().tolist(), res.boxes.cls.cpu().tolist())
            ]
            return map_coco_to_song_classes(raw, min_conf=self.conf)

        if self.mode == 'realtime' or self._yolo_cyclist is None:
            imgsz = 640 if self.mode == 'realtime' else 1024
            res, = self._yolo_primary.predict(
                frame_bgr, device=self.device, imgsz=imgsz, conf=self.conf,
                iou=0.70, half=use_half, max_det=200, verbose=False,
            )
            return [
                {'class': CLASSES[int(c)], 'confidence': float(s), 'bbox_xyxy': [round(float(v), 2) for v in b]}
                for b, s, c in zip(res.boxes.xyxy.cpu().tolist(), res.boxes.conf.cpu().tolist(), res.boxes.cls.cpu().tolist())
                if 0 <= int(c) < len(CLASSES)
            ]

        res_p, = self._yolo_primary.predict(
            frame_bgr, device=self.device, imgsz=1280, conf=self.conf,
            iou=0.70, half=use_half, max_det=200, verbose=False,
        )
        objs = [
            {'class': CLASSES[int(c)], 'confidence': float(s), 'bbox_xyxy': [round(float(v), 2) for v in b]}
            for b, s, c in zip(res_p.boxes.xyxy.cpu().tolist(), res_p.boxes.conf.cpu().tolist(), res_p.boxes.cls.cpu().tolist())
            if int(c) in (0, 1)
        ]
        res_c, = self._yolo_cyclist.predict(
            frame_bgr, device=self.device, imgsz=1024, conf=self.conf,
            iou=0.70, half=use_half, max_det=100, verbose=False,
        )
        objs.extend(
            {'class': CLASSES[int(c)], 'confidence': float(s), 'bbox_xyxy': [round(float(v), 2) for v in b]}
            for b, s, c in zip(res_c.boxes.xyxy.cpu().tolist(), res_c.boxes.conf.cpu().tolist(), res_c.boxes.cls.cpu().tolist())
            if int(c) == 2
        )
        return objs

    def detect_lanes(self, frame_bgr: np.ndarray) -> dict:
        self._ensure_loaded()
        if self.mode == 'high_quality':
            res = self._lane_hq.detect(frame_bgr)
            return {
                'lines': res.get('lines', []),
                'route': res.get('route', 'mapillary'),
                'lighting': res.get('lighting', classify_lighting(frame_bgr)),
            }

        lighting = classify_lighting(frame_bgr)
        if lighting['is_night']:
            model, predict_fn = self._get_rt_night_lane()
            oh, ow = frame_bgr.shape[:2]
            work_w, work_h = 960, 540
            work_img = cv2.resize(frame_bgr, (work_w, work_h), interpolation=cv2.INTER_AREA) if (ow, oh) != (work_w, work_h) else frame_bgr
            sx, sy = ow / float(work_w), oh / float(work_h)
            raw_pts = predict_fn(model, work_img)
            lines = [
                {'points': [[round(float(x) * sx, 2), round(float(y) * sy, 2)] for x, y in pts], 'score': 1.0, 'source': 'clrernet_night'}
                for pts in raw_pts
            ]
            return {'lines': lines, 'route': 'clrernet', 'lighting': lighting}

        rt_name, rt_det = self._lane_rt_day
        if rt_det is None:
            return {'lines': [], 'route': 'none', 'lighting': lighting}
        res = rt_det.detect(frame_bgr, prob_thr=0.55)
        return {'lines': res.get('lines', []), 'route': rt_name, 'lighting': lighting}

    def iter_process_video(self, source_path: Path | str, max_frames: int | None = None):
        self._ensure_loaded()
        cap = cv2.VideoCapture(str(source_path))
        if not cap.isOpened():
            raise ValueError(f'无法读取视频：{source_path}')
        try:
            fps = float(cap.get(cv2.CAP_PROP_FPS) or 15.0)
            if not np.isfinite(fps) or fps <= 0:
                fps = 15.0
            total_raw = int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
            total = min(total_raw, max_frames) if (max_frames and total_raw > 0) else (max_frames or total_raw or None)

            ok, frame = cap.read()
            if not ok:
                raise ValueError('视频没有可解码的画面。')
            h, w = frame.shape[:2]
            projector = MonocularGroundProjector(w, h)
            tracker = SimpleBEVTracker()
            prev_path = None
            t_start = time.perf_counter()
            idx = 0

            while ok:
                t0 = time.perf_counter()
                objects_2d = self.detect_objects(frame)
                lane_res = self.detect_lanes(frame)
                depth_map = self.infer_depth(frame)
                lanes_2d = [ln['points'] if isinstance(ln, dict) else ln for ln in lane_res['lines']]
                objects_3d = tracker.update(objects_2d, projector, depth_map=depth_map)
                lanes_3d = []
                for pts in lanes_2d:
                    lanes_3d.extend(projector.project_lane(pts, depth_map=depth_map))
                ego_path = estimate_ego_path(lanes_3d, prev_path)
                prev_path = ego_path

                dt_ms = (time.perf_counter() - t0) * 1000.0
                proc_fps = (idx + 1) / max(1e-6, time.perf_counter() - t_start)
                annotated = draw_annotated_frame(
                    frame, objects_2d, lanes_2d, lane_res['lighting'], proc_fps, self.mode,
                    detector_label=self._active_obj_label,
                    depth_active=(depth_map is not None),
                )

                pip_w = min(640, w)
                pip_h = max(1, int(round(h * pip_w / w)))
                pip = cv2.resize(annotated, (pip_w, pip_h), interpolation=cv2.INTER_AREA) if pip_w != w else annotated
                ok_jpg, buf = cv2.imencode('.jpg', pip, [int(cv2.IMWRITE_JPEG_QUALITY), 75])
                jpg_b64 = base64.b64encode(buf).decode('ascii') if ok_jpg else ''

                vis_objs = [o for o in objects_2d if o.get('track_id') is not None or float(o.get('confidence', 0.0)) >= 0.25]
                frame_counts = Counter(o['class'] for o in vis_objs)
                yield {
                    'frame_index': idx,
                    'total_frames': total,
                    'fps': round(fps, 3),
                    'timestamp_s': round(idx / fps, 4),
                    'frame_ms': round(dt_ms, 1),
                    'processing_fps': round(proc_fps, 2),
                    'annotated_bgr': annotated,
                    'annotated_jpeg_b64': jpg_b64,
                    'objects_2d': vis_objs,
                    'objects_3d': objects_3d,
                    'lanes_2d': lanes_2d,
                    'lanes_3d': lanes_3d,
                    'ego_path': ego_path,
                    'lighting': lane_res['lighting'],
                    'route': lane_res['route'],
                    'depth_active': depth_map is not None,
                    'counts': {c: int(frame_counts.get(c, 0)) for c in CLASSES},
                    'mode': self.mode,
                }
                idx += 1
                if max_frames is not None and idx >= max_frames:
                    break
                ok, frame = cap.read()
        finally:
            cap.release()

    def export_video_bundle(
        self,
        source_path: Path | str,
        output_dir: Path | str,
        *,
        max_frames: int | None = None,
        progress_cb=None,
    ) -> dict:
        source_p = Path(source_path)
        out_p = Path(output_dir)
        out_p.mkdir(parents=True, exist_ok=True)
        video_p = out_p / 'annotated.mp4'
        jsonl_p = out_p / 'frames.jsonl'
        html_p = out_p / 'reality_view.html'
        summary_p = out_p / 'summary.json'

        writer = None
        replay_frames = []
        seen = Counter({c: 0 for c in CLASSES})
        lane_total = 0
        fps_out = 15.0
        size_out = None
        n_frames = 0
        t_start = time.perf_counter()

        try:
            with jsonl_p.open('w', encoding='utf-8') as f_jsonl:
                for item in self.iter_process_video(source_p, max_frames=max_frames):
                    ann = item['annotated_bgr']
                    h, w = ann.shape[:2]
                    if writer is None:
                        fps_out = float(item['fps'] or 15.0)
                        size_out = (w, h)
                        writer = cv2.VideoWriter(str(video_p), cv2.VideoWriter_fourcc(*'mp4v'), fps_out, size_out)
                        if not writer.isOpened():
                            raise OSError(f'OpenCV 无法创建输出视频：{video_p}')
                    writer.write(ann)
                    n_frames += 1
                    seen.update(item['counts'])
                    lane_total += len(item['lanes_2d'])
                    f_jsonl.write(json.dumps({
                        'frame_index': item['frame_index'],
                        'timestamp_s': item['timestamp_s'],
                        'frame_ms': item['frame_ms'],
                        'route': item['route'],
                        'depth_active': item['depth_active'],
                        'lighting': item['lighting'],
                        'objects_2d': item['objects_2d'],
                        'objects_3d': item['objects_3d'],
                        'lanes_2d': item['lanes_2d'],
                        'lanes_3d': item['lanes_3d'],
                        'ego_path': item['ego_path'],
                    }, ensure_ascii=False) + '\n')
                    replay_frames.append({
                        'id': f"{item['frame_index']:06d}",
                        'raw': item['frame_index'],
                        'objects': item['objects_3d'],
                        'lanes': item['lanes_3d'],
                        'ego_path': item['ego_path'],
                        'lighting': item['lighting'],
                        'route': item['route'],
                        'depth_active': item['depth_active'],
                        'counts': item['counts'],
                        'image': item['annotated_jpeg_b64'],
                    })
                    if progress_cb is not None:
                        progress_cb(item, dict(seen), lane_total)
        finally:
            if writer is not None:
                writer.release()

        duration = max(1e-6, time.perf_counter() - t_start)
        summary = {
            'mode': self.mode,
            'frames': n_frames,
            'input_file': source_p.name,
            'output_size': list(size_out) if size_out else None,
            'playback_fps': round(fps_out, 3),
            'processing_fps': round(n_frames / duration, 2),
            'class_counts': {c: int(seen.get(c, 0)) for c in CLASSES},
            'lane_segments': int(lane_total),
            'model_info': self.model_info(),
            'files': {
                'annotated_mp4': 'annotated.mp4',
                'reality_view_html': 'reality_view.html',
                'frames_jsonl': 'frames.jsonl',
                'summary_json': 'summary.json',
            },
        }
        summary_p.write_text(json.dumps(summary, ensure_ascii=False, indent=2) + '\n', encoding='utf-8')

        if REALITY_TEMPLATE.is_file():
            packet = {
                'drive': source_p.stem,
                'source': 'monocular_video',
                'mode': self.mode,
                'model_info': summary['model_info'],
                'fps': round(fps_out, 2),
                'frames': replay_frames,
            }
            html_p.write_text(render_reality_view_html(packet), encoding='utf-8')
        return summary
