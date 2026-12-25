#!/usr/bin/env python3
"""Download a continuous frame window from a remote KITTI Raw ZIP via HTTP Range + CRC-32 verification.

Only fetches the calibration ZIP plus the requested image_02/*.png and velodyne_points/*.bin entries,
avoiding downloading the entire multi-GB raw archive. Designed for Windows Python using curl.exe (uses proxy).
"""
from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor, as_completed
import io
import json
from pathlib import Path
import struct
import subprocess
import time
import zipfile
import zlib

S3_BASE = 'https://s3.eu-central-1.amazonaws.com/avg-kitti/raw_data'
LFH_STRUCT = struct.Struct('<4s2B4HL2L2H')
LFH_SIG = b'PK\x03\x04'


def curl_head_content_length(url: str) -> int:
    out = subprocess.check_output(
        ['curl.exe', '-fsSIL', '--retry', '5', '--retry-all-errors', '--connect-timeout', '15', url],
        text=True,
    )
    cl = None
    for line in out.splitlines():
        if line.lower().startswith('content-length:'):
            cl = int(line.split(':', 1)[1].strip())
    if cl is None:
        raise RuntimeError(f'Missing Content-Length for {url}')
    return cl


def curl_fetch_range(url: str, start: int, end: int, retries: int = 6) -> bytes:
    last_err = None
    for attempt in range(1, retries + 1):
        try:
            data = subprocess.check_output(
                [
                    'curl.exe',
                    '-fsSL',
                    '--retry', '3',
                    '--retry-all-errors',
                    '--connect-timeout', '15',
                    '--max-time', '90',
                    '-r', f'{start}-{end}',
                    url,
                ],
            )
            want = end - start + 1
            if len(data) != want:
                raise RuntimeError(f'Short range read for {start}-{end}: got {len(data)}, want {want}')
            return data
        except Exception as exc:
            last_err = exc
            if attempt < retries:
                time.sleep(min(6.0, 1.0 * attempt))
    raise RuntimeError(f'Range fetch failed ({start}-{end}) after {retries} attempts: {last_err}')


class CurlRangeReader(io.RawIOBase):
    def __init__(self, url: str, size: int):
        self.url = url
        self.size = size
        self.pos = 0

    def seekable(self) -> bool:
        return True

    def readable(self) -> bool:
        return True

    def seek(self, offset: int, whence: int = io.SEEK_SET) -> int:
        if whence == io.SEEK_SET:
            self.pos = offset
        elif whence == io.SEEK_CUR:
            self.pos += offset
        elif whence == io.SEEK_END:
            self.pos = self.size + offset
        return self.pos

    def tell(self) -> int:
        return self.pos

    def readinto(self, b) -> int:
        if self.pos >= self.size or len(b) == 0:
            return 0
        end = min(self.size - 1, self.pos + len(b) - 1)
        data = curl_fetch_range(self.url, self.pos, end)
        n = len(data)
        b[:n] = data
        self.pos += n
        return n


def download_calib(date: str, out_dir: Path) -> None:
    date_dir = out_dir / date
    need = ('calib_cam_to_cam.txt', 'calib_velo_to_cam.txt', 'calib_imu_to_velo.txt')
    if all((date_dir / nm).is_file() for nm in need):
        print(f'[calib] Already present in {date_dir}', flush=True)
        return
    url = f'{S3_BASE}/{date}_calib.zip'
    tmp_zip = out_dir / f'{date}_calib.zip'
    out_dir.mkdir(parents=True, exist_ok=True)
    print(f'[calib] Downloading {url} ...', flush=True)
    subprocess.check_call(
        ['curl.exe', '-fsSL', '--retry', '6', '--retry-all-errors', '--connect-timeout', '15', '-o', str(tmp_zip), url]
    )
    with zipfile.ZipFile(tmp_zip) as zf:
        zf.extractall(out_dir)
    tmp_zip.unlink(missing_ok=True)
    for nm in need:
        if not (date_dir / nm).is_file():
            raise RuntimeError(f'Missing {nm} after extracting {date}_calib.zip')
    print(f'[calib] Extracted & verified {date_dir}', flush=True)


def fetch_zip_entry(url: str, total_size: int, zinfo: zipfile.ZipInfo, dst: Path) -> tuple[str, int, str]:
    if dst.is_file() and dst.stat().st_size == zinfo.file_size:
        raw_existing = dst.read_bytes()
        if (zlib.crc32(raw_existing) & 0xFFFFFFFF) == zinfo.CRC:
            return (zinfo.filename, zinfo.file_size, 'cached')

    # Conservative upper bound covering 30-byte LFH + filename + extra field + compressed payload
    est_end = min(
        total_size - 1,
        zinfo.header_offset + LFH_STRUCT.size + len(zinfo.filename.encode('utf-8')) + zinfo.compress_size + 256,
    )
    blob = curl_fetch_range(url, zinfo.header_offset, est_end)
    if len(blob) < LFH_STRUCT.size:
        raise RuntimeError(f'Truncated LFH for {zinfo.filename}')
    sig, _, _, _, _, _, _, _, _, _, fname_len, extra_len = LFH_STRUCT.unpack_from(blob, 0)
    if sig != LFH_SIG:
        raise RuntimeError(f'Bad LFH signature for {zinfo.filename}: {sig!r}')
    data_start = LFH_STRUCT.size + fname_len + extra_len
    data_end = data_start + zinfo.compress_size
    if data_end > len(blob):
        # Extra field was larger than 256B -> fetch exact remaining tail once
        abs_start = zinfo.header_offset + data_start
        abs_end = abs_start + zinfo.compress_size - 1
        comp = curl_fetch_range(url, abs_start, abs_end)
    else:
        comp = blob[data_start:data_end]

    if zinfo.compress_type == zipfile.ZIP_STORED:
        payload = comp
    elif zinfo.compress_type == zipfile.ZIP_DEFLATED:
        payload = zlib.decompress(comp, -zlib.MAX_WBITS)
    else:
        raise RuntimeError(f'Unsupported compression type {zinfo.compress_type} for {zinfo.filename}')

    if len(payload) != zinfo.file_size:
        raise RuntimeError(f'Size mismatch for {zinfo.filename}: got {len(payload)}, want {zinfo.file_size}')
    crc = zlib.crc32(payload) & 0xFFFFFFFF
    if crc != zinfo.CRC:
        raise RuntimeError(f'CRC-32 mismatch for {zinfo.filename}: got {crc:#010x}, want {zinfo.CRC:#010x}')

    dst.parent.mkdir(parents=True, exist_ok=True)
    tmp = dst.with_suffix(dst.suffix + '.tmp')
    tmp.write_bytes(payload)
    tmp.replace(dst)
    return (zinfo.filename, len(payload), 'downloaded')


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--date', default='2011_09_30')
    ap.add_argument('--drive', default='0027')
    ap.add_argument('--start-frame', type=int, default=0)
    ap.add_argument('--num-frames', type=int, default=150)
    ap.add_argument('--workers', type=int, default=12)
    ap.add_argument('--out-dir', type=Path, required=True)
    args = ap.parse_args()

    t0 = time.monotonic()
    sync_name = f'{args.date}_drive_{args.drive}_sync'
    drive_url = f'{S3_BASE}/{args.date}_drive_{args.drive}/{sync_name}.zip'

    download_calib(args.date, args.out_dir)

    print(f'[cd] Reading ZIP64 Central Directory for {drive_url} ...', flush=True)
    total_size = curl_head_content_length(drive_url)
    buf = io.BufferedReader(CurlRangeReader(drive_url, total_size), buffer_size=524288)
    with zipfile.ZipFile(buf) as zf:
        infos_by_name = {zi.filename: zi for zi in zf.infolist()}

    img_names = sorted(n for n in infos_by_name if '/image_02/data/' in n and n.endswith('.png'))
    bin_names = sorted(n for n in infos_by_name if '/velodyne_points/data/' in n and n.endswith('.bin'))
    img_map = {Path(n).stem: n for n in img_names}
    bin_map = {Path(n).stem: n for n in bin_names}
    common = sorted(set(img_map) & set(bin_map))
    sel_stems = common[args.start_frame : args.start_frame + args.num_frames]
    if not sel_stems:
        raise RuntimeError(f'No frames selected from {sync_name} (common={len(common)})')

    tasks: list[tuple[zipfile.ZipInfo, Path]] = []
    est_bytes = 0
    for st in sel_stems:
        for nm in (img_map[st], bin_map[st]):
            zi = infos_by_name[nm]
            tasks.append((zi, args.out_dir / nm))
            est_bytes += zi.compress_size

    print(
        f'[fetch] {sync_name}: {len(sel_stems)} frames ({sel_stems[0]}..{sel_stems[-1]}), '
        f'{len(tasks)} files, compressed ~{est_bytes / 1048576:.1f} MB (vs full {total_size / 1048576:.1f} MB)',
        flush=True,
    )

    done = 0
    cached = 0
    downloaded = 0
    total_bytes = 0
    with ThreadPoolExecutor(max_workers=max(1, int(args.workers))) as ex:
        futs = [ex.submit(fetch_zip_entry, drive_url, total_size, zi, dst) for zi, dst in tasks]
        for fut in as_completed(futs):
            _, nbytes, status = fut.result()
            done += 1
            total_bytes += nbytes
            if status == 'cached':
                cached += 1
            else:
                downloaded += 1
            if done % 50 == 0 or done == len(tasks):
                elapsed = max(0.01, time.monotonic() - t0)
                print(
                    f'  [progress] {done}/{len(tasks)} (dl={downloaded}, cached={cached}, '
                    f'{total_bytes / 1048576:.1f} MB payload, {elapsed:.1f}s)',
                    flush=True,
                )

    manifest = {
        'drive': sync_name,
        'url': drive_url,
        'archive_bytes': total_size,
        'selected_frames': len(sel_stems),
        'frame_range': [sel_stems[0], sel_stems[-1]],
        'files_verified_crc32': done,
        'downloaded': downloaded,
        'cached': cached,
        'payload_mb': round(total_bytes / 1048576, 2),
        'elapsed_s': round(time.monotonic() - t0, 1),
    }
    (args.out_dir / 'download_manifest.json').write_text(json.dumps(manifest, indent=2) + '\n', encoding='utf-8')
    print('[DONE]', json.dumps(manifest, indent=2), flush=True)


if __name__ == '__main__':
    main()
