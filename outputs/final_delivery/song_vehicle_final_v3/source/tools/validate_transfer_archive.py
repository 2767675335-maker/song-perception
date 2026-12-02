#!/usr/bin/env python3
"""Validate archive contents against the embedded SHA256 manifest, no extraction."""
import argparse
import hashlib
import json
import tarfile
from pathlib import Path


def verify(path):
    entries = {}
    manifest = None
    with tarfile.open(path, 'r|') as archive:
        for i, member in enumerate(archive, 1):
            if not member.isfile() or not member.name.startswith('Song/') or '..' in Path(member.name).parts:
                raise ValueError(f'Unsafe/non-file entry: {member.name}')
            if member.name in entries:
                raise ValueError(f'Duplicate: {member.name}')
            handle = archive.extractfile(member)
            digest = hashlib.sha256()
            if member.name == 'Song/TRAINING_MANIFEST.json':
                manifest = json.load(handle)
                continue
            for chunk in iter(lambda: handle.read(8 * 1024 * 1024), b''):
                digest.update(chunk)
            entries[member.name] = (member.size, digest.hexdigest())
            if i % 5000 == 0:
                print(f'verified {i} files', flush=True)
    if manifest is None:
        raise ValueError('Missing manifest')
    expected = {'Song/' + e['path']: (e['size'], e['sha256']) for e in manifest['files']}
    if entries != expected:
        raise ValueError('Archive does not match manifest')
    counts = {}
    for name in ['image_2', 'velodyne', 'calib', 'label_2']:
        prefix = f'Song/data/processed/kitti_format/training/{name}/'
        counts[name] = sum(p.startswith(prefix) for p in entries)
    print(f'PASS: {len(entries)} regular files, all SHA256 match; data counts: {counts}', flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('archive', type=Path)
    verify(parser.parse_args().archive)
