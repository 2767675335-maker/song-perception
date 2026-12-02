#!/usr/bin/env python3
"""Verify every exported file after copying/extracting the training bundle."""
import argparse
import hashlib
import json
from pathlib import Path


def verify(root):
    manifest = json.loads((root / 'TRAINING_MANIFEST.json').read_text(encoding='utf-8'))
    errors = []
    for i, entry in enumerate(manifest['files'], 1):
        path = (root / entry['path']).resolve()
        if not path.is_relative_to(root.resolve()):
            raise ValueError('Manifest contains an unsafe path')
        if not path.is_file() or path.stat().st_size != entry['size']:
            errors.append(entry['path'] + ': missing or size mismatch')
            continue
        digest = hashlib.sha256()
        with path.open('rb') as handle:
            for chunk in iter(lambda: handle.read(8 * 1024 * 1024), b''):
                digest.update(chunk)
        if digest.hexdigest() != entry['sha256']:
            errors.append(entry['path'] + ': SHA256 mismatch')
        if i % 5000 == 0:
            print(f'checked {i}/{len(manifest["files"])}', flush=True)
    if errors:
        raise SystemExit('\n'.join(errors))
    print(f'PASS: {len(manifest["files"])} files verified')


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--root', type=Path, default=Path(__file__).resolve().parents[1])
    verify(parser.parse_args().root)
