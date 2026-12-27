#!/usr/bin/env python3
"""Serve Song's dual-mode real-time video perception & Three.js Tesla FSD Reality View studio."""
from __future__ import annotations

import argparse
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import json
from pathlib import Path
import queue
import re
import shutil
import sys
from threading import Lock, Thread
from urllib.parse import parse_qs, urlsplit
from uuid import uuid4

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

OUTPUTS = ROOT / 'outputs/video_perception'
PAGE = Path(__file__).with_name('video_studio.html')
THREE_JS = ROOT / 'tools/assets/three.min.js'
REPLAY = OUTPUTS / 'demo_kitti_raw_0930_0028_city_5arch_fsd_v15/reality_view_fsd_v15.html'
REPLAY_VIDEO = REPLAY.with_name('annotated.mp4')
FORMATS = {'.mp4', '.mov', '.mkv', '.avi', '.webm', '.m4v'}
DOWNLOADS = {'annotated.mp4', 'reality_view.html', 'summary.json', 'frames.jsonl'}
DEMO_VIDEOS = {
    'highway': (
        ROOT / 'data/demo_videos/udacity_challenge.mp4',
        Path('/mnt/c/Users/27676/AI/highway_continuous_demo_12s.mp4'),
        Path(r'C:\Users\27676\AI\highway_continuous_demo_12s.mp4'),
    ),
    'kitti': (
        Path('/mnt/c/Users/27676/AI/song_kitti_val_clip30.mp4'),
        Path(r'C:\Users\27676\AI\song_kitti_val_clip30.mp4'),
    ),
}
MAX_UPLOAD = 1024 ** 3
LOCK = Lock()
JOBS: dict[str, dict] = {}
QUEUES: dict[str, list[queue.Queue]] = {}


def resolve_demo_video(name: str = 'highway') -> Path | None:
    for cand in DEMO_VIDEOS.get(name, DEMO_VIDEOS['kitti']):
        if cand.is_file():
            return cand
    for key in ('highway', 'kitti'):
        for cand in DEMO_VIDEOS[key]:
            if cand.is_file():
                return cand
    return None


def _broadcast(job: str, event_name: str, payload: dict) -> None:
    msg = f"event: {event_name}\ndata: {json.dumps(payload, ensure_ascii=False)}\n\n".encode('utf-8')
    with LOCK:
        subs = list(QUEUES.get(job, []))
    for q in subs:
        try:
            q.put_nowait(msg)
        except queue.Full:
            pass


def run_job(
    job: str,
    source: Path,
    result: Path,
    device: str,
    mode: str,
    detector_profile: str,
    use_metric_depth: bool,
    delete_source: bool = True,
) -> None:
    from src.models.video_perception_engine import DualModeVideoPerception

    def on_progress(item: dict, seen_counts: dict, lane_total: int) -> None:
        state_update = {
            'phase': 'processing',
            'mode': mode,
            'detector_profile': detector_profile,
            'frames': item['frame_index'] + 1,
            'expected_frames': item['total_frames'],
            'processing_fps': item['processing_fps'],
            'frame_ms': item['frame_ms'],
            'class_counts': seen_counts,
            'lane_segments': lane_total,
            'route': item['route'],
            'depth_active': item['depth_active'],
        }
        with LOCK:
            JOBS[job].update(state_update)
        _broadcast(job, 'frame', {
            'frame_index': item['frame_index'],
            'total_frames': item['total_frames'],
            'fps': item['fps'],
            'timestamp_s': item['timestamp_s'],
            'frame_ms': item['frame_ms'],
            'processing_fps': item['processing_fps'],
            'annotated_jpeg_b64': item['annotated_jpeg_b64'],
            'objects': item['objects_3d'],
            'lanes': item['lanes_3d'],
            'ego_path': item['ego_path'],
            'lighting': item['lighting'],
            'route': item['route'],
            'depth_active': item['depth_active'],
            'counts': item['counts'],
            'mode': mode,
        })

    try:
        engine = DualModeVideoPerception(
            mode=mode,
            device=device,
            detector_profile=detector_profile,
            use_metric_depth=use_metric_depth,
        )
        summary = engine.export_video_bundle(source, result, progress_cb=on_progress)
        with LOCK:
            JOBS[job].update({**summary, 'phase': 'complete'})
        _broadcast(job, 'complete', summary)
    except Exception as error:
        with LOCK:
            JOBS[job].update({'phase': 'error', 'message': str(error)})
        _broadcast(job, 'error', {'message': str(error)})
        shutil.rmtree(result, ignore_errors=True)
    finally:
        if delete_source:
            source.unlink(missing_ok=True)


class Handler(BaseHTTPRequestHandler):
    def log_message(self, fmt, *args):
        return

    def reply(self, body: bytes, content_type: str, status=HTTPStatus.OK):
        self.send_response(status)
        self.send_header('Content-Type', content_type)
        self.send_header('Content-Length', str(len(body)))
        self.send_header('Cache-Control', 'no-store')
        self.send_header('X-Content-Type-Options', 'nosniff')
        self.end_headers()
        self.wfile.write(body)

    def reply_json(self, body: dict, status=HTTPStatus.OK):
        self.reply(json.dumps(body, ensure_ascii=False).encode('utf-8'), 'application/json; charset=utf-8', status)

    def _check_local_origin(self) -> bool:
        localhost = {f'127.0.0.1:{self.server.server_port}', f'localhost:{self.server.server_port}'}
        origin = self.headers.get('Origin')
        return self.headers.get('Host') in localhost and (origin is None or origin == f"http://{self.headers['Host']}")

    def do_POST(self):
        request = urlsplit(self.path)
        if not self._check_local_origin():
            self.reply_json({'message': '请从本机页面提交视频。'}, HTTPStatus.FORBIDDEN)
            return

        qs = parse_qs(request.query)
        mode = qs.get('mode', ['realtime'])[0]
        detector = qs.get('detector', ['china_general'])[0]
        depth = qs.get('depth', ['1'])[0] != '0'
        if mode not in ('realtime', 'high_quality') or detector not in ('china_general', 'kitti_locked'):
            self.reply_json({'message': '无效的模式或检测器参数。'}, HTTPStatus.BAD_REQUEST)
            return

        if request.path == '/jobs/demo':
            demo_key = qs.get('demo', ['highway'])[0]
            demo_p = resolve_demo_video(demo_key)
            if demo_p is None:
                self.reply_json({'message': '未找到本地示例视频。'}, HTTPStatus.NOT_FOUND)
                return
            job = uuid4().hex
            with LOCK:
                busy = any(it['phase'] in ('uploading', 'starting', 'processing') for it in JOBS.values())
                if not busy:
                    JOBS[job] = {'phase': 'starting', 'mode': mode, 'detector_profile': detector, 'frames': 0, 'source_name': demo_p.name}
                    QUEUES[job] = []
            if busy:
                self.reply_json({'message': '另一个视频正在处理，请稍后再试。'}, HTTPStatus.CONFLICT)
                return
            folder = OUTPUTS / job
            folder.mkdir(parents=True, exist_ok=True)
            Thread(target=run_job, args=(job, demo_p, folder / 'result', self.server.device, mode, detector, depth, False), daemon=True).start()
            self.reply_json({'job': job, 'mode': mode, 'detector': detector, 'depth': depth, 'source_name': demo_p.name}, HTTPStatus.ACCEPTED)
            return

        if request.path != '/jobs':
            self.send_error(HTTPStatus.NOT_FOUND)
            return
        name = qs.get('name', [''])[0]
        suffix = Path(name).suffix.lower()
        length = self.headers.get('Content-Length', '')
        if suffix not in FORMATS or not length.isdecimal() or not 0 < int(length) <= MAX_UPLOAD:
            self.reply_json({'message': '请选择不超过 1 GiB 的 MP4、MOV、M4V、MKV、AVI 或 WebM 视频。'}, HTTPStatus.BAD_REQUEST)
            return
        job = uuid4().hex
        with LOCK:
            busy = any(it['phase'] in ('uploading', 'starting', 'processing') for it in JOBS.values())
            if not busy:
                JOBS[job] = {'phase': 'uploading', 'mode': mode, 'detector_profile': detector, 'frames': 0, 'source_name': name}
                QUEUES[job] = []
        if busy:
            self.reply_json({'message': '另一个视频正在处理，请稍后再上传。'}, HTTPStatus.CONFLICT)
            return
        folder = OUTPUTS / job
        source = folder / f'source{suffix}'
        try:
            folder.mkdir(parents=True, exist_ok=True)
            remaining = int(length)
            self.connection.settimeout(60)
            with source.open('xb') as stream:
                while remaining:
                    data = self.rfile.read(min(remaining, 1024 * 1024))
                    if not data:
                        raise OSError('上传未完成。')
                    stream.write(data)
                    remaining -= len(data)
            with LOCK:
                JOBS[job]['phase'] = 'starting'
            Thread(target=run_job, args=(job, source, folder / 'result', self.server.device, mode, detector, depth, True), daemon=True).start()
        except OSError as error:
            source.unlink(missing_ok=True)
            with LOCK:
                JOBS[job].update(phase='error', message=str(error))
            self.reply_json({'message': '无法保存上传的视频。'}, HTTPStatus.BAD_REQUEST)
            return
        self.reply_json({'job': job, 'mode': mode, 'detector': detector, 'depth': depth}, HTTPStatus.ACCEPTED)

    def do_GET(self):
        request = urlsplit(self.path)
        if request.path == '/':
            self.reply(PAGE.read_bytes(), 'text/html; charset=utf-8')
            return
        if request.path == '/assets/three.min.js':
            if THREE_JS.is_file():
                self.reply(THREE_JS.read_bytes(), 'application/javascript; charset=utf-8')
            else:
                self.send_error(HTTPStatus.NOT_FOUND)
            return
        if request.path == '/status':
            self.reply_json({
                'device': self.server.device,
                'demo_highway': any(p.is_file() for p in DEMO_VIDEOS['highway']),
                'demo_kitti': any(p.is_file() for p in DEMO_VIDEOS['kitti']),
                'threejs': THREE_JS.is_file(),
            })
            return
        if request.path in ('/replay', '/replay/'):
            if REPLAY.is_file():
                self.reply(REPLAY.read_bytes(), 'text/html; charset=utf-8')
            else:
                self.reply('三维回放尚未生成。'.encode('utf-8'), 'text/plain; charset=utf-8', HTTPStatus.NOT_FOUND)
            return
        if request.path == '/replay/song-kitti-reality-view.webm':
            if REPLAY_VIDEO.is_file():
                self.send_file(REPLAY_VIDEO)
            else:
                self.send_error(HTTPStatus.NOT_FOUND)
            return

        match = re.fullmatch(r'/jobs/([a-f0-9]{32})(?:/([a-z0-9._-]+))?', request.path)
        if not match:
            self.send_error(HTTPStatus.NOT_FOUND)
            return
        job, name = match.groups()
        with LOCK:
            state = JOBS.get(job, {}).copy()
        directory = OUTPUTS / job / 'result'

        if name == 'stream':
            if not state:
                self.send_error(HTTPStatus.NOT_FOUND)
                return
            self.send_response(HTTPStatus.OK)
            self.send_header('Content-Type', 'text/event-stream; charset=utf-8')
            self.send_header('Cache-Control', 'no-cache')
            self.send_header('Connection', 'keep-alive')
            self.end_headers()
            sub: queue.Queue = queue.Queue(maxsize=120)
            with LOCK:
                QUEUES.setdefault(job, []).append(sub)
            try:
                if state.get('phase') == 'complete':
                    self.wfile.write(f"event: complete\ndata: {json.dumps(state, ensure_ascii=False)}\n\n".encode('utf-8'))
                    self.wfile.flush()
                    return
                if state.get('phase') == 'error':
                    self.wfile.write(f"event: error\ndata: {json.dumps({'message': state.get('message', 'error')}, ensure_ascii=False)}\n\n".encode('utf-8'))
                    self.wfile.flush()
                    return
                while True:
                    try:
                        chunk = sub.get(timeout=15.0)
                        self.wfile.write(chunk)
                        self.wfile.flush()
                        if chunk.startswith(b'event: complete') or chunk.startswith(b'event: error'):
                            break
                    except queue.Empty:
                        self.wfile.write(b': keepalive\n\n')
                        self.wfile.flush()
            except (BrokenPipeError, ConnectionResetError):
                pass
            finally:
                with LOCK:
                    if job in QUEUES and sub in QUEUES[job]:
                        QUEUES[job].remove(sub)
            return

        if not state and (directory / 'summary.json').is_file():
            state = {**json.loads((directory / 'summary.json').read_bytes()), 'phase': 'complete'}
        if not state or (name and (state['phase'] != 'complete' or name not in DOWNLOADS)):
            self.send_error(HTTPStatus.NOT_FOUND)
        elif name is None:
            self.reply_json(state)
        else:
            self.send_file(directory / name)

    def send_file(self, path: Path):
        if not path.is_file():
            self.send_error(HTTPStatus.NOT_FOUND)
            return
        size = path.stat().st_size
        first, last = 0, size - 1
        request_range = self.headers.get('Range')
        if request_range:
            match = re.fullmatch(r'bytes=(\d+)-(\d*)', request_range)
            if match:
                first = int(match[1])
                last = min(int(match[2]), last) if match[2] else last
            if not match or first > last:
                self.send_response(HTTPStatus.REQUESTED_RANGE_NOT_SATISFIABLE)
                self.send_header('Content-Range', f'bytes */{size}')
                self.end_headers()
                return
        self.send_response(HTTPStatus.PARTIAL_CONTENT if request_range else HTTPStatus.OK)
        types = {
            '.mp4': 'video/mp4',
            '.webm': 'video/webm',
            '.html': 'text/html; charset=utf-8',
            '.json': 'application/json',
            '.jsonl': 'application/x-ndjson',
        }
        self.send_header('Content-Type', types.get(path.suffix, 'application/octet-stream'))
        self.send_header('X-Content-Type-Options', 'nosniff')
        self.send_header('Accept-Ranges', 'bytes')
        if request_range:
            self.send_header('Content-Range', f'bytes {first}-{last}/{size}')
        remaining = last - first + 1
        self.send_header('Content-Length', str(remaining))
        self.end_headers()
        with path.open('rb') as stream:
            stream.seek(first)
            try:
                while remaining:
                    chunk = stream.read(min(remaining, 1024 * 1024))
                    if not chunk:
                        break
                    self.wfile.write(chunk)
                    remaining -= len(chunk)
            except (BrokenPipeError, ConnectionResetError):
                return


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--port', type=int, default=8766)
    parser.add_argument('--device', default='auto')
    args = parser.parse_args()
    OUTPUTS.mkdir(parents=True, exist_ok=True)
    with ThreadingHTTPServer(('127.0.0.1', args.port), Handler) as server:
        server.device = args.device
        print(f'http://127.0.0.1:{server.server_port}/', flush=True)
        try:
            server.serve_forever()
        except KeyboardInterrupt:
            pass


if __name__ == '__main__':
    main()
