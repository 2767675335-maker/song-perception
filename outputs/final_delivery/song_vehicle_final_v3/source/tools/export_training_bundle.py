#!/usr/bin/env python3
"""Export a Linux/WSL training tar with real data, SHA256 manifest and no links."""
from __future__ import annotations
import argparse
import hashlib
import io
import json
import tarfile
import time
from pathlib import Path
ROOT = Path(__file__).resolve().parents[1]


def selected_files(root):
    excluded = {'.git', '__pycache__', '.venv', '.pytest_cache', 'build', 'dist', '*.egg-info'}
    def walk(folder):
        for path in sorted(folder.iterdir()):
            rel = path.relative_to(root).as_posix()
            if path.name in excluded or path.name.endswith(('.egg-info', '.pyc', '.so', '.tar', '.tar.gz')):
                continue
            if rel in {'data/raw', 'data/cleaned', 'outputs', 'checkpoints',
                       'external/OpenPCDet/data', 'external/OpenPCDet/output'}:
                continue
            if rel.startswith('external/OpenPCDet/tools/cfgs/') and path.name.startswith('song_'):
                continue  # regenerate machine-local paths after extraction
            if path.is_dir():
                if path.is_symlink():
                    raise ValueError(f'Unexpected directory symlink: {path}')
                yield from walk(path)
            else:
                if not path.is_file():
                    raise FileNotFoundError(f'Missing/broken data file: {path}')
                yield path
    yield from walk(root)


class HashingReader:
    def __init__(self, handle):
        self.handle = handle
        self.digest = hashlib.sha256()
    def read(self, size=-1):
        chunk = self.handle.read(size)
        self.digest.update(chunk)
        return chunk


def export(root, destination):
    if destination.resolve().is_relative_to(root.resolve()):
        raise ValueError('Archive must be outside the project directory')
    if destination.exists():
        raise FileExistsError(destination)
    files = list(selected_files(root))
    size = sum(p.stat().st_size for p in files)
    print(f'Exporting {len(files)} files, {size / 2**30:.2f} GiB to {destination}', flush=True)
    manifest = []
    started = time.monotonic()
    destination.parent.mkdir(parents=True, exist_ok=True)
    try:
        with tarfile.open(destination, 'w', dereference=True) as archive:
            for i, path in enumerate(files, 1):
                rel = path.relative_to(root).as_posix()
                info = archive.gettarinfo(str(path), arcname='Song/' + rel)
                info.uid = info.gid = 0
                info.uname = info.gname = ''
                if not info.isfile():
                    raise ValueError(f'Non-regular archive entry: {rel}')
                with path.open('rb') as handle:
                    reader = HashingReader(handle)
                    archive.addfile(info, reader)
                manifest.append({'path': rel, 'size': info.size, 'sha256': reader.digest.hexdigest()})
                if i % 2000 == 0:
                    print(f'[{i}/{len(files)}] {time.monotonic()-started:.0f}s', flush=True)
            payload = json.dumps({'format': 1, 'files': manifest}, ensure_ascii=False, indent=2).encode()
            info = tarfile.TarInfo('Song/TRAINING_MANIFEST.json')
            info.size = len(payload)
            archive.addfile(info, io.BytesIO(payload))
    except BaseException:
        destination.unlink(missing_ok=True)
        raise
    digest = hashlib.sha256()
    with destination.open('rb') as handle:
        for chunk in iter(lambda: handle.read(8 * 1024 * 1024), b''):
            digest.update(chunk)
    checksum = destination.with_name(destination.name + '.sha256')
    checksum.write_text(f'{digest.hexdigest()}  {destination.name}\n')
    print(f'Done: {destination} ({destination.stat().st_size / 2**30:.2f} GiB)\nSHA256: {digest.hexdigest()}', flush=True)
    return manifest


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--output', type=Path, default=ROOT.parent / 'Song-Windows-Training.tar')
    export(ROOT, parser.parse_args().output)
