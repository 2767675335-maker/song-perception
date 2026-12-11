#!/usr/bin/env python3
"""Serve Song's local video upload and detection interface."""
import argparse
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import json
from pathlib import Path
import re
import shutil
from threading import Lock, Thread
from urllib.parse import parse_qs, urlsplit
from uuid import uuid4

from predict_video import OUTPUTS, annotate


PAGE = Path(__file__).with_name('video_studio.html')
REPLAY = OUTPUTS / 'reality_view/index.html'
REPLAY_VIDEO = REPLAY.with_name('song-kitti-reality-view.webm')
FORMATS = {'.mp4', '.mov', '.mkv', '.avi', '.webm', '.m4v'}
DOWNLOADS = {'annotated.webm', 'objects.webm', 'lanes.webm', 'summary.json', 'frames.jsonl'}
MAX_UPLOAD = 1024 ** 3
LOCK = Lock()
JOBS = {}


def run_job(job, source, result, device):
    def progress(event):
        with LOCK:
            JOBS[job].update(event)

    try:
        result.mkdir()
        summary = annotate(source, result, progress, device)
        progress({**summary, 'phase': 'complete'})
    except Exception as error:
        progress({'phase': 'error', 'message': str(error)})
        shutil.rmtree(result, ignore_errors=True)
    finally:
        source.unlink(missing_ok=True)


class Handler(BaseHTTPRequestHandler):
    def reply(self, body, content_type, status=HTTPStatus.OK):
        self.send_response(status)
        self.send_header('Content-Type', content_type)
        self.send_header('Content-Length', str(len(body)))
        self.send_header('Cache-Control', 'no-store')
        self.send_header('X-Content-Type-Options', 'nosniff')
        self.end_headers()
        self.wfile.write(body)

    def reply_json(self, body, status=HTTPStatus.OK):
        self.reply(json.dumps(body, ensure_ascii=False).encode(), 'application/json; charset=utf-8', status)

    def do_POST(self):
        request = urlsplit(self.path)
        if request.path != '/jobs':
            self.send_error(HTTPStatus.NOT_FOUND)
            return
        localhost = {f'127.0.0.1:{self.server.server_port}', f'localhost:{self.server.server_port}'}
        origin = self.headers.get('Origin')
        if self.headers.get('Host') not in localhost or (origin is not None and origin != f"http://{self.headers['Host']}"):
            self.reply_json({'message': '请从本机页面提交视频。'}, HTTPStatus.FORBIDDEN)
            return
        name = parse_qs(request.query).get('name', [''])[0]
        suffix = Path(name).suffix.lower()
        length = self.headers.get('Content-Length', '')
        if suffix not in FORMATS or not length.isdecimal() or not 0 < int(length) <= MAX_UPLOAD:
            self.reply_json({'message': '请选择不超过 1 GiB 的 MP4、MOV、M4V、MKV、AVI 或 WebM 视频。'},
                            HTTPStatus.BAD_REQUEST)
            return
        job = uuid4().hex
        with LOCK:
            busy = any(item['phase'] in ('uploading', 'starting', 'processing', 'verifying')
                       for item in JOBS.values())
            if not busy:
                JOBS[job] = {'phase': 'uploading', 'frames': 0}
        if busy:
            self.reply_json({'message': '另一个视频正在处理，请稍后再上传。'}, HTTPStatus.CONFLICT)
            return
        folder = OUTPUTS / job
        source = folder / f'source{suffix}'
        try:
            folder.mkdir()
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
            Thread(target=run_job, args=(job, source, folder / 'result', self.server.device),
                   daemon=True).start()
        except OSError as error:
            source.unlink(missing_ok=True)
            with LOCK:
                JOBS[job].update(phase='error', message=str(error))
            self.reply_json({'message': '无法保存上传的视频。'}, HTTPStatus.BAD_REQUEST)
            return
        self.reply_json({'job': job}, HTTPStatus.ACCEPTED)

    def do_GET(self):
        request = urlsplit(self.path)
        if request.path == '/':
            self.reply(PAGE.read_bytes(), 'text/html; charset=utf-8')
            return
        if request.path in ('/replay', '/replay/'):
            try:
                body = REPLAY.read_bytes()
            except FileNotFoundError:
                self.reply('三维回放尚未生成。'.encode(), 'text/plain; charset=utf-8', HTTPStatus.NOT_FOUND)
            else:
                self.reply(body, 'text/html; charset=utf-8')
            return
        if request.path == '/replay/song-kitti-reality-view.webm':
            if REPLAY_VIDEO.is_file():
                self.send_file(REPLAY_VIDEO)
            else:
                self.send_error(HTTPStatus.NOT_FOUND)
            return
        match = re.fullmatch(r'/jobs/([a-f0-9]{32})(?:/([a-z.]+))?', request.path)
        if not match:
            self.send_error(HTTPStatus.NOT_FOUND)
            return
        job, name = match.groups()
        with LOCK:
            state = JOBS.get(job, {}).copy()
        directory = OUTPUTS / job / 'result'
        if not state and (directory / 'summary.json').is_file():
            state = {**json.loads((directory / 'summary.json').read_bytes()), 'phase': 'complete'}
        if not state or (name and (state['phase'] != 'complete' or name not in DOWNLOADS)):
            self.send_error(HTTPStatus.NOT_FOUND)
        elif name is None:
            self.reply_json(state)
        else:
            self.send_file(directory / name)

    def send_file(self, path):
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
        types = {'.webm': 'video/webm', '.json': 'application/json', '.jsonl': 'application/x-ndjson'}
        self.send_header('Content-Type', types[path.suffix])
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
    parser.add_argument('--device', default='cpu')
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
