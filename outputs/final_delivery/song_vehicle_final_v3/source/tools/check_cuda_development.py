#!/usr/bin/env python3
"""Check the local CUDA compiler installation without accessing the network."""
import argparse
import json
from pathlib import Path
import subprocess


def check(prefix):
    packages = {}
    for path in (prefix / 'conda-meta').glob('*.json'):
        record = json.loads(path.read_text())
        packages[record['name']] = record['version']
    for name in ['cuda-nvcc', 'cuda-cudart-dev', 'cuda-driver-dev', 'cuda-cccl']:
        version = packages.get(name, '')
        if not version.startswith('12.4.'):
            raise RuntimeError(f'{name}: expected 12.4.x, got {version or "missing"}')
    for relative in ['bin/nvcc', 'include/cuda.h', 'include/cuda_runtime.h']:
        if not (prefix / relative).is_file():
            raise RuntimeError(f'missing {prefix / relative}')
    result = subprocess.run([str(prefix / 'bin/nvcc'), '--version'], check=True, capture_output=True, text=True)
    if 'release 12.4,' not in result.stdout:
        raise RuntimeError('nvcc is not CUDA 12.4')
    print('[cuda] CUDA 12.4 compiler, headers and package records verified locally')


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--prefix', type=Path, required=True)
    try:
        check(parser.parse_args().prefix)
    except (RuntimeError, OSError, ValueError, subprocess.SubprocessError) as exc:
        print('[cuda]', exc)
        raise SystemExit(1)
