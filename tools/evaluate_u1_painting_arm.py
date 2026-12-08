#!/usr/bin/env python3
"""Score either painting arm of the U1 ablation with the shared fusion evaluator.

The evaluator builds its dataset through ``train_pointpainting_u1.create_u1_dataset``,
which expands the cached byte with the one-hot table. For the soft arm that
expansion is wrong in a silent and destructive way: the table is indexed with
``np.clip(value, 0, 3)``, so a packed byte of, say, 105 (Car at confidence 0.65)
would be read as class 3 and every painted point would become a Cyclist. This
wrapper swaps in the packed expansion before delegating, so the two arms are
scored through one code path with the expansion they were trained with.

Usage:
    python tools/evaluate_u1_painting_arm.py --arm onehot --stage pure-val \
        --ckpt <arm>/ckpt/checkpoint_epoch_40.pth \
        --u8-root outputs/three_class/upgrade_v2/u1_uint8_labels_84216 \
        --out-dir <arm>/pure_val

    python tools/evaluate_u1_painting_arm.py --arm soft --stage all ... \
        --val-cam outputs/three_class/final_selection/yolov8s/val.json \
        --train-cam outputs/three_class/final_selection/yolov8s_train/train.json
"""
from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def main(argv: list[str] | None = None) -> None:
    for p in (ROOT, ROOT / 'tools'):
        if str(p) not in sys.path:
            sys.path.insert(0, str(p))
    import argparse

    ap = argparse.ArgumentParser(add_help=False)
    ap.add_argument('--arm', choices=('onehot', 'soft'), required=True)
    arm, rest = ap.parse_known_args(argv)

    import train_pointpainting_u1 as u1
    if arm.arm == 'soft':
        from soft_painting_labels import attach_soft_from_u8
        u1.attach_onehot_from_u8 = attach_soft_from_u8
        print('[paint] soft expansion active: cached byte -> class + confidence', flush=True)
    else:
        print('[paint] one-hot expansion active: cached class -> 1.0', flush=True)

    import evaluate_u1_val_fusion
    evaluate_u1_val_fusion.main(rest)


if __name__ == '__main__':
    main()
