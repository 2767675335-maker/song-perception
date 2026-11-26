#!/usr/bin/env python3
"""Monitor pip wheel downloads without touching the installer or download files."""
import argparse
from collections import deque
from pathlib import Path
import sys
import time


def duration(seconds):
    if seconds is None:
        return '计算中'
    seconds = max(0, int(seconds))
    return f'{seconds // 3600:02d}:{seconds // 60 % 60:02d}:{seconds % 60:02d}'


def candidates():
    files = []
    for pattern in ['pip-unpack-*', 'pip-download-*']:
        for folder in Path('/tmp').glob(pattern):
            try:
                for p in folder.rglob('*.whl'):
                    try:
                        st = p.stat()
                        files.append((st.st_mtime, p, st.st_size))
                    except OSError:
                        pass
            except OSError:
                pass
    return sorted(files, reverse=True)


def main():
    parser = argparse.ArgumentParser(description='独立查看当前 pip 下载进度，Ctrl+C仅停止监视')
    parser.add_argument('--interval', type=float, default=1)
    parser.add_argument('--once', action='store_true')
    args = parser.parse_args()
    if args.interval <= 0:
        parser.error('interval must be positive')
    samples = deque(maxlen=30)
    previous = None
    if sys.stdout.isatty():
        print('\033[?25l', end='', flush=True)
    try:
        while True:
            found = candidates()
            now = time.monotonic()
            if found:
                modified, path, size = found[0]
                if previous != path:
                    samples.clear()
                    previous = path
                samples.append((now, size))
                speed = (size - samples[0][1]) / (now - samples[0][0]) if len(samples) > 1 else 0
                # This size comes from the actual pip response shown in the install log.
                total = 908_300_000 if path.name.startswith('torch-2.5.1+cu124-cp310-cp310-linux_x86_64') else None
                age = time.time() - modified
                eta = (total - size) / speed if total and speed > 0 and age < 15 else None
                percent = min(100, size / total * 100) if total else None
                bar = ('█' * int(percent / 100 * 30)).ljust(30, '░') if percent is not None else '总大小未知'
                lines = [
                    'Song 下载进度监视（只读；Ctrl+C 只关闭此监视）',
                    f'文件：{path.name}',
                    f'进度：[{bar}]' + (f' {percent:.1f}%' if percent is not None else ''),
                    f'已下载：{size / 1e6:.1f} MB' + (f' / 约 {total / 1e6:.1f} MB' if total else ''),
                    f'近30次采样均速：{max(speed, 0) / 1e3:.1f} KB/s  预计剩余：{duration(eta)}',
                    f'最近写入：{max(0, age):.0f} 秒前  更新：{time.strftime("%H:%M:%S")}',
                    '安装原终端请保持运行。主包完成后，可能继续下载其他依赖。',
                ]
            else:
                samples.clear()
                previous = None
                lines = ['未发现 pip 临时 wheel 文件。可能尚未下载、正在安装或已完成。',
                         '此监视不会启动、暂停或停止安装。Ctrl+C退出监视。']
            if sys.stdout.isatty() and not args.once:
                print('\033[2J\033[H' + '\n'.join(lines), end='\n', flush=True)
            else:
                print('\n'.join(lines), flush=True)
            if args.once:
                return
            time.sleep(args.interval)
    except KeyboardInterrupt:
        print('\n进度监视已退出，原安装继续运行。')
    finally:
        if sys.stdout.isatty():
            print('\033[?25h', end='', flush=True)


if __name__ == '__main__':
    main()
