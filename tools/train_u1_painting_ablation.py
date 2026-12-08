#!/usr/bin/env python3
"""Train one arm of the U1 painting-representation ablation.

Both arms are identical except for how the cached uint8 value is expanded into
the four painting channels:

* ``onehot`` — class id becomes a one-hot vector, so every painted point reads
  1.0 for its class (this is the original U1 cache format).
* ``soft``   — the same cached byte also carries a 6-bit confidence, and the
  painted channel reads that confidence (see ``soft_painting_labels.py``).

Same 8.4.216 cache generation, same seed, same schedule, same augmentation, same
painting dropout, same PointPillars 0.12 m configuration. The expansion function
is the only difference, so the paired difference between the two arms isolates
the effect of painting confidence.

The training loop itself is not reimplemented: ``train_pointpainting_u1.main``
is reused verbatim and only its module-level expansion hook is swapped, which
keeps the two arms bit-identical everywhere else.

Usage:
    python tools/train_u1_painting_ablation.py --arm onehot --epochs 40
    python tools/train_u1_painting_ablation.py --arm soft --epochs 40
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
UPGRADE = ROOT / 'outputs/three_class/upgrade_v2'
ARMS = {
    'onehot': UPGRADE / 'u1_uint8_labels_84216',
    'soft': UPGRADE / 'u1_soft_labels_84216',
}


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--arm', choices=sorted(ARMS), required=True)
    ap.add_argument('--epochs', type=int, default=40)
    ap.add_argument('--out-dir', type=Path, default=None)
    ap.add_argument('--cache-root', type=Path, default=None)
    ap.add_argument('--batch-size', type=int, default=2)
    ap.add_argument('--max-lr', type=float, default=0.0015)
    ap.add_argument('--drop-prob', type=float, default=0.20)
    ap.add_argument('--workers', type=int, default=4)
    ap.add_argument('--seed', type=int, default=666)
    args = ap.parse_args()

    for p in (ROOT, ROOT / 'tools'):
        if str(p) not in sys.path:
            sys.path.insert(0, str(p))
    import train_pointpainting_u1 as u1

    cache_root = (args.cache_root or ARMS[args.arm]).resolve()
    out_dir = (args.out_dir or UPGRADE / f'ablation_painting_{args.arm}_{args.epochs}ep_seed{args.seed}').resolve()
    if not (cache_root / 'velodyne_u8').is_dir():
        raise SystemExit(f'painting cache missing: {cache_root}/velodyne_u8')

    expanded = 'one-hot (class -> 1.0)'
    if args.arm == 'soft':
        from soft_painting_labels import attach_soft_from_u8
        u1.attach_onehot_from_u8 = attach_soft_from_u8
        expanded = 'continuous (class -> cached confidence)'

    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / 'ablation.json').write_text(json.dumps({
        'schema': 'song_u1_painting_ablation_v1',
        'arm': args.arm, 'painting_expansion': expanded,
        'cache_root': str(cache_root.relative_to(ROOT)),
        'epochs': args.epochs, 'batch_size': args.batch_size, 'max_lr': args.max_lr,
        'painting_dropout': args.drop_prob, 'seed': args.seed,
        'base_config': 'configs/planb_pointpillar_012.yaml',
        'note': 'Both arms differ only in the expansion of the cached byte; the training loop is shared.',
        'started_at': time.strftime('%Y-%m-%d %H:%M:%S'),
    }, ensure_ascii=False, indent=2) + '\n', encoding='utf-8')

    print(f'[ablation] arm={args.arm} painting={expanded}', flush=True)
    print(f'[ablation] cache={cache_root}', flush=True)
    print(f'[ablation] out={out_dir}', flush=True)

    argv = ['--u8-root', str(cache_root), '--out-dir', str(out_dir),
            '--epochs', str(args.epochs), '--batch-size', str(args.batch_size),
            '--max-lr', str(args.max_lr), '--drop-prob', str(args.drop_prob),
            '--workers', str(args.workers), '--seed', str(args.seed)]
    u1.train(u1.parse_args(argv))


if __name__ == '__main__':
    main()
