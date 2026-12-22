"""Dual-mode (realtime & high-quality) video perception + FSD Reality View exporter."""
from __future__ import annotations

import base64
from collections import Counter
import json
import os
from pathlib import Path
import time

import cv2
import numpy as np

from src.models.lane_adaptive import AdaptiveLaneDetector, classify_lighting
from src.models.monocular_3d_lift import (
    CLASSES,
    MonocularGroundProjector,
    SimpleBEVTracker,
    estimate_ego_path,
)

ROOT = Path(__file__).resolve().parents[2]
YOLO11M_WEIGHTS = ROOT / 'outputs/three_class/yolo/yolo11m_3class_1280_amp_seed666/weights/best.pt'
YOLOV8S_WEIGHTS = ROOT / 'outputs/three_class/yolo/yolov8s_3class_1024_amp_seed666/weights/best.pt'
REALITY_TEMPLATE = ROOT / 'tools/reality_view.html'

# BGR colors matching FSD Reality View palette
BOX_COLORS = {
    'Car': (242, 194, 72),          # sky-cyan/gold accent
    'Pedestrian': (92, 178, 255),   # warm amber
    'Cyclist': (240, 152, 206),     # soft violet
}


def draw_annotated_frame(
    frame_bgr: np.ndarray,
    objects: list[dict],
    lanes: list,
    lighting: dict,
    fps_val: float,
    mode: str,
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
        cls_name = obj['class']
        x1, y1, x2, y2 = (int(round(v)) for v in obj['bbox_xyxy'])
        color = BOX_COLORS.get(cls_name, (230, 230, 230))
        cv2.rectangle(overlay, (x1, y1), (x2, y2), color, 2, cv2.LINE_AA)
        tid = obj.get('track_id')
        tag = f"{cls_name} {obj['confidence']:.2f}" + (f" #{tid}" if tid is not None else '')
        (tw, th), _ = cv2.getTextSize(tag, cv2.FONT_HERSHEY_SIMPLEX, 0.48, 1)
        ty = max(th + 6, y1)
        cv2.rectangle(overlay, (x1, ty - th - 6), (x1 + tw + 8, ty + 2), color, -1)
        cv2.putText(overlay, tag, (x1 + 4, ty - 2), cv2.FONT_HERSHEY_SIMPLEX, 0.48, (18, 22, 26), 1, cv2.LINE_AA)

    mode_txt = 'REALTIME' if mode == 'realtime' else 'HIGH-QUALITY 0.7500'
    light_txt = 'NIGHT' if lighting.get('is_night') else 'DAY'
    hud = f"SONG · {mode_txt} · {light_txt} · {fps_val:.1f} FPS"
    (hw, hh), _ = cv2.getTextSize(hud, cv2.FONT_HERSHEY_SIMPLEX, 0.52, 1)
    cv2.rectangle(overlay, (12, 12), (24 + hw, 24 + hh), (16, 24, 30), -1)
    cv2.rectangle(overlay, (12, 12), (24 + hw, 24 + hh), (112, 224, 198), 1)
    cv2.putText(overlay, hud, (18, 18 + hh), cv2.FONT_HERSHEY_SIMPLEX, 0.52, (226, 244, 240), 1, cv2.LINE_AA)
    return overlay


class DualModeVideoPerception:
    """Unified dual-mode engine for arbitrary monocular driving videos."""

    def __init__(self, mode: str = 'realtime', device: str | None = None, conf: float = 0.25):
        if mode not in ('realtime', 'high_quality'):
            raise ValueError(f'Unsupported mode: {mode}')
        import torch

        self.mode = mode
        self.conf = float(conf)
        if device is None or device == 'auto':
            self.device = 'cuda' if torch.cuda.is_available() else 'cpu'
        else:
            self.device = device
        self._yolo_primary = None
        self._yolo_cyclist = None
        self._lane_rt_day = None
        self._lane_rt_night = None
        self._lane_hq = None
        self._loaded = False

    def _ensure_loaded(self) -> None:
        if self._loaded:
            return
        os.environ.setdefault('YOLO_CONFIG_DIR', str(ROOT / 'outputs/video_perception/.ultralytics'))
        os.environ.setdefault('MPLCONFIGDIR', str(ROOT / 'outputs/video_perception/.matplotlib'))
        from ultralytics import YOLO

        use_half = self.device == 'cuda'
        if self.mode == 'realtime':
            self._yolo_primary = YOLO(str(YOLOV8S_WEIGHTS))
            self._yolo_cyclist = None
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
            if YOLO11M_WEIGHTS.is_file():
                self._yolo_primary = YOLO(str(YOLO11M_WEIGHTS))
                self._yolo_cyclist = YOLO(str(YOLOV8S_WEIGHTS))
            else:
                self._yolo_primary = YOLO(str(YOLOV8S_WEIGHTS))
                self._yolo_cyclist = None
            self._lane_hq = AdaptiveLaneDetector(device=self.device)
        self._loaded = True

    def _get_rt_night_lane(self):
        if self._lane_rt_night is None:
            from tools.run_clrernet_cpu import WEIGHTS, load_model, predict as predict_clrernet

            model, _ = load_model(WEIGHTS)
            model.eval()
            self._lane_rt_night = (model, predict_clrernet)
        return self._lane_rt_night

    def model_info(self) -> dict:
        if self.mode == 'realtime':
            lane_name = self._lane_rt_day[0] if self._lane_rt_day else 'segformer_b4'
            return {
                'mode': 'realtime',
                'object_model': 'YOLOv8s@640 (FP16)' if self.device == 'cuda' else 'YOLOv8s@640',
                'lane_model': f'{lane_name} (day) / CLRerNet (night)',
                'device': self.device,
            }
        return {
            'mode': 'high_quality',
            'object_model': 'YOLO11m@1280 (Car/Ped) + YOLOv8s@1024 (Cyc)' if YOLO11M_WEIGHTS.is_file() else 'YOLOv8s@1024',
            'lane_model': 'Stage 9 AdaptiveLaneDetector 5-model (0.7500 day / 0.7532 night)',
            'device': self.device,
        }

    def detect_objects(self, frame_bgr: np.ndarray) -> list[dict]:
        self._ensure_loaded()
        use_half = self.device == 'cuda'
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
                lanes_2d = [ln['points'] if isinstance(ln, dict) else ln for ln in lane_res['lines']]
                objects_3d = tracker.update(objects_2d, projector)
                lanes_3d = []
                for pts in lanes_2d:
                    lanes_3d.extend(projector.project_lane(pts))
                ego_path = estimate_ego_path(lanes_3d, prev_path)
                prev_path = ego_path

                dt_ms = (time.perf_counter() - t0) * 1000.0
                proc_fps = (idx + 1) / max(1e-6, time.perf_counter() - t_start)
                annotated = draw_annotated_frame(frame, objects_2d, lanes_2d, lane_res['lighting'], proc_fps, self.mode)

                pip_w = min(640, w)
                pip_h = max(1, int(round(h * pip_w / w)))
                pip = cv2.resize(annotated, (pip_w, pip_h), interpolation=cv2.INTER_AREA) if pip_w != w else annotated
                ok_jpg, buf = cv2.imencode('.jpg', pip, [int(cv2.IMWRITE_JPEG_QUALITY), 72])
                jpg_b64 = base64.b64encode(buf).decode('ascii') if ok_jpg else ''

                frame_counts = Counter(o['class'] for o in objects_2d)
                yield {
                    'frame_index': idx,
                    'total_frames': total,
                    'fps': round(fps, 3),
                    'timestamp_s': round(idx / fps, 4),
                    'frame_ms': round(dt_ms, 1),
                    'processing_fps': round(proc_fps, 2),
                    'annotated_bgr': annotated,
                    'annotated_jpeg_b64': jpg_b64,
                    'objects_2d': objects_2d,
                    'objects_3d': objects_3d,
                    'lanes_2d': lanes_2d,
                    'lanes_3d': lanes_3d,
                    'ego_path': ego_path,
                    'lighting': lane_res['lighting'],
                    'route': lane_res['route'],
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
            packet = json.dumps({
                'drive': source_p.stem,
                'source': 'monocular_video',
                'mode': self.mode,
                'model_info': summary['model_info'],
                'fps': round(fps_out, 2),
                'frames': replay_frames,
            }, separators=(',', ':'), allow_nan=False)
            html_p.write_text(
                REALITY_TEMPLATE.read_text(encoding='utf-8').replace('__REPLAY_DATA__', packet),
                encoding='utf-8',
            )
        return summary
