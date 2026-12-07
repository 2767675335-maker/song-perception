#!/usr/bin/env python3
"""Portable OpenPCDet launcher. Run inside Linux/WSL2."""
from __future__ import annotations
import argparse
import os
import shlex
import subprocess
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT))
from src.utils.config_io import load_yaml, resolve_path


def main():
    parser = argparse.ArgumentParser(description='PointPillars 训练（Linux / WSL2）')
    parser.add_argument('--config', type=Path, default=PROJECT_ROOT / 'configs/train/pointpillars_train.yaml')
    parser.add_argument('--execute', action='store_true')
    parser.add_argument('--dry-run', action='store_true')
    parser.add_argument('--batch-size', type=int)
    parser.add_argument('--epochs', type=int)
    parser.add_argument('--workers', type=int)
    parser.add_argument('--resume', type=Path)
    parser.add_argument('--smoke', action='store_true', help='16 帧训练、8 帧验证、1 epoch 的独立冒烟实验')
    args = parser.parse_args()
    cfg = load_yaml(args.config)
    runtime = cfg['runtime']
    framework = PROJECT_ROOT / 'external/OpenPCDet'
    model = resolve_path(PROJECT_ROOT, cfg['paths']['model_config'])
    tag = cfg['launch']['extra_tag']
    if args.smoke:
        model = framework / 'tools/cfgs/custom_models/song_pointpillar_three_class_smoke.yaml'
        tag += '_smoke'
    batch = args.batch_size if args.batch_size is not None else (1 if args.smoke else runtime['batch_size'])
    epochs = args.epochs if args.epochs is not None else (1 if args.smoke else runtime['epochs'])
    workers = args.workers if args.workers is not None else (0 if args.smoke else runtime['workers'])
    if batch < 1 or epochs < 1 or workers < 0:
        parser.error('batch-size/epochs 必须为正数，workers 不能为负数')
    command = [sys.executable, 'train.py', '--cfg_file', model.relative_to(framework / 'tools').as_posix(),
               '--batch_size', str(batch), '--epochs', str(epochs), '--workers', str(workers),
               '--extra_tag', tag, '--fix_random_seed', '--ckpt_save_interval',
               str(1 if args.smoke else cfg['checkpoint']['save_every']), '--wo_gpu_stat']
    resume = args.resume or cfg['checkpoint'].get('resume_from')
    if resume:
        command += ['--ckpt', str(resolve_path(PROJECT_ROOT, str(resume)))]
    out = framework / 'output/custom_models' / model.stem / tag
    print('[output]', out, flush=True)
    print('[command]', shlex.join(command), flush=True)
    if args.dry_run or not args.execute:
        print('[dry-run] 未启动训练；迁移后先执行 bash scripts/prepare_training.sh')
        return
    if sys.platform == 'win32':
        parser.error('请在 WSL2 Ubuntu 中运行训练，详见 docs/windows_training.md')
    if out.exists() and not resume:
        parser.error(f'训练目录已存在，请指定 --resume 或在配置中使用新运行名: {out}')
    subprocess.run([sys.executable, str(PROJECT_ROOT / 'tools/setup_openpcdet.py')], check=True)
    if args.smoke:
        subprocess.run([sys.executable, str(PROJECT_ROOT / 'tools/prepare_smoke_test.py')], check=True)
    if not model.is_file():
        raise FileNotFoundError(f'{model}: 请先运行 bash scripts/prepare_training.sh')
    env = dict(os.environ, CUDA_VISIBLE_DEVICES=str(runtime['device']).split(':')[-1])
    subprocess.run(command, cwd=framework / 'tools', env=env, check=True)


if __name__ == '__main__':
    main()
