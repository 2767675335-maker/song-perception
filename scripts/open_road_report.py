#!/usr/bin/env python3
"""Open Song results as a real browser page through a local HTTP service."""
import argparse
from functools import partial
import http.server
import json
from pathlib import Path
import shutil
import subprocess
import sys
import time
import urllib.error
import urllib.request

ROOT = Path(__file__).resolve().parents[1]
REPORT_ROOT = ROOT/'outputs/road_training'
HOST, PORT = '127.0.0.1', 8765
BASE_URL = f'http://{HOST}:{PORT}'
RESULT_URL = BASE_URL+'/lane_detection_current/index.html'
DEMO_URL = BASE_URL+'/perception_demo/index.html'
PEDESTRIAN_REVIEW_URL = BASE_URL+'/pedestrian_nms_review/index.html'
PEDESTRIAN_SCORE_URL = BASE_URL+'/pedestrian_score_review/index.html'
HEALTH_PATH = '/__song_report_health__'
IDENTITY = {'service': 'song-local-road-report', 'root': str(REPORT_ROOT)}


class ReportHandler(http.server.SimpleHTTPRequestHandler):
    def do_GET(self):
        if self.path == HEALTH_PATH:
            data = json.dumps(IDENTITY).encode()
            self.send_response(200)
            self.send_header('Content-Type', 'application/json; charset=utf-8')
            self.send_header('Content-Length', str(len(data)))
            self.end_headers()
            self.wfile.write(data)
            return
        if self.path == '/':
            self.send_response(302)
            self.send_header('Location', '/lane_detection_current/index.html')
            self.end_headers()
            return
        target = Path(self.translate_path(self.path)).resolve()
        if REPORT_ROOT.resolve() not in target.parents:
            self.send_error(403, 'Outside report directory')
            return
        if target.is_file() and target.suffix.lower() not in {
            '.html', '.htm', '.png', '.jpg', '.jpeg', '.gif', '.svg',
            '.json', '.css', '.js', '.txt', '.csv', '.md', '.ico',
        }:
            self.send_error(403, 'Not a report asset')
            return
        super().do_GET()

    def list_directory(self, path):
        self.send_error(403, 'Directory listing disabled')
        return None

    def end_headers(self):
        self.send_header('Cache-Control', 'no-cache')
        super().end_headers()


def service_identity():
    # Do not send local requests through a user's configured company proxy.
    opener = urllib.request.build_opener(urllib.request.ProxyHandler({}))
    try:
        with opener.open(BASE_URL+HEALTH_PATH, timeout=.5) as response:
            data = response.read(8192)
            return json.loads(data)
    except (OSError, ValueError, urllib.error.URLError):
        return None


def start_service(log_path):
    identity = service_identity()
    if identity == IDENTITY:
        return
    if identity is not None:
        raise RuntimeError(f'{PORT}端口正在被其他服务使用，请检查该端口。')
    with log_path.open('a') as log:
        process = subprocess.Popen([sys.executable, str(Path(__file__).resolve()), '--serve'],
                                   stdin=subprocess.DEVNULL, stdout=log, stderr=log,
                                   start_new_session=True)
    for _ in range(30):
        if service_identity() == IDENTITY:
            return
        if process.poll() is not None:
            break
        time.sleep(.1)
    if process.poll() is None:
        process.terminate()
    raise RuntimeError(f'本地网页服务未启动，日志：{log_path}。请在桌面普通终端运行本脚本。')


def open_browser(log_path, url=RESULT_URL):
    commands = [('firefox', '--new-tab'), ('google-chrome', '--new-tab'), ('chromium', '--new-tab')]
    for executable, option in commands:
        browser = shutil.which(executable)
        if not browser:
            continue
        with log_path.open('a') as log:
            process = subprocess.Popen([browser, option, url], stdin=subprocess.DEVNULL,
                                       stdout=log, stderr=log, start_new_session=True)
        try:
            returncode = process.wait(timeout=3)
        except subprocess.TimeoutExpired:
            return  # Browser is still starting/running; command was dispatched.
        if returncode == 0:
            return
        raise RuntimeError(f'当前会话不能启动{executable}图形窗口；请在桌面终端运行。网页地址：{url}')
    raise RuntimeError(f'没有找到图形浏览器，请在浏览器地址栏打开：{url}')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--serve', action='store_true', help='Run local report service in foreground')
    parser.add_argument('--no-browser', action='store_true', help='Start service only')
    pages = parser.add_mutually_exclusive_group()
    pages.add_argument('--demo', action='store_true', help='Open the three-class perception demo')
    pages.add_argument('--pedestrian-review', action='store_true', help='Open the pedestrian filter comparison')
    pages.add_argument('--pedestrian-score-review', action='store_true', help='Open the near-pedestrian score comparison')
    args = parser.parse_args()
    if not (REPORT_ROOT/'lane_detection_current/index.html').is_file():
        raise SystemExit('当前结果页不存在。')
    url = DEMO_URL if args.demo else RESULT_URL
    if args.demo and not (REPORT_ROOT/'perception_demo/index.html').is_file():
        raise SystemExit('三类别演示页尚未生成。')
    if args.pedestrian_review:
        url = PEDESTRIAN_REVIEW_URL
        if not (REPORT_ROOT/'pedestrian_nms_review/index.html').is_file():
            raise SystemExit('行人补框复核页尚未生成。')
    if args.pedestrian_score_review:
        url = PEDESTRIAN_SCORE_URL
        if not (REPORT_ROOT/'pedestrian_score_review/index.html').is_file():
            raise SystemExit('近距离行人分数门槛复核页尚未生成。')
    if args.serve:
        handler = partial(ReportHandler, directory=str(REPORT_ROOT))
        try:
            with http.server.ThreadingHTTPServer((HOST, PORT), handler) as server:
                print(RESULT_URL, flush=True)
                server.serve_forever()
        except OSError as error:
            raise SystemExit(f'无法启动本地展示服务：{error}') from error
        return
    logs = ROOT/'outputs/report_viewer'
    logs.mkdir(parents=True, exist_ok=True)
    try:
        start_service(logs/'service.log')
        print(f'结果网址：{url}', flush=True)
        if not args.no_browser:
            open_browser(logs/'browser.log', url)
            print('已请求图形浏览器打开结果页。', flush=True)
    except (RuntimeError, OSError) as error:
        raise SystemExit(str(error)) from error


if __name__ == '__main__':
    main()
