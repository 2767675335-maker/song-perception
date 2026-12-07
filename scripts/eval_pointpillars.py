#!/usr/bin/env python3
"""Evaluate an explicit checkpoint or the latest baseline epoch."""
from __future__ import annotations
import argparse
import os
import re
import shlex
import subprocess
import sys
import time
from pathlib import Path
PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT))
from src.utils.config_io import load_yaml, resolve_path


def main():
    parser = argparse.ArgumentParser(description='PointPillars KITTI 验证集评估')
    parser.add_argument('--config', type=Path, default=PROJECT_ROOT / 'configs/eval/pointpillars_eval.yaml')
    parser.add_argument('--checkpoint', type=Path)
    parser.add_argument('--execute', action='store_true')
    parser.add_argument('--dry-run', action='store_true')
    parser.add_argument('--workers', type=int)
    parser.add_argument('--train-tag', help='训练运行名，默认评估已验收的三类别模型')
    parser.add_argument('--eval-tag', help='评估子目录名；默认使用时间戳保护已有评估结果')
    args = parser.parse_args()
    cfg = load_yaml(args.config)
    workers = args.workers if args.workers is not None else cfg['runtime']['workers']
    if workers < 0 or cfg['runtime']['batch_size'] < 1:
        parser.error('workers 不能为负数，batch_size 必须为正数')
    split = cfg['evaluation'].get('split', 'val')
    if split != 'val':
        parser.error('本入口只支持带标签的 val；test 没有可用标签，不能报告 AP')
    eval_tag = args.eval_tag or time.strftime('eval_%Y%m%d-%H%M%S')
    if not re.fullmatch(r'[A-Za-z0-9_-]+', eval_tag):
        parser.error('eval-tag 只能包含字母、数字、下划线和连字符')
    framework = PROJECT_ROOT / 'external/OpenPCDet'
    model = resolve_path(PROJECT_ROOT, cfg['paths']['model_config'])
    tag = args.train_tag or cfg['launch']['extra_tag']
    if not re.fullmatch(r'[A-Za-z0-9_-]+', tag):
        parser.error('train-tag 只能包含字母、数字、下划线和连字符')
    output = framework / 'output/custom_models' / model.stem / tag
    ckpt = args.checkpoint or cfg['paths'].get('checkpoint')
    if ckpt:
        ckpt = resolve_path(PROJECT_ROOT, str(ckpt))
    else:
        candidates = list((output / 'ckpt').glob('checkpoint_epoch_*.pth'))
        ckpt = max(candidates, key=lambda p: int(re.search(r'epoch_(\d+)', p.name)[1])) if candidates else output / 'ckpt/checkpoint_epoch_80.pth'
    command = [sys.executable, 'test.py', '--cfg_file', model.relative_to(framework / 'tools').as_posix(),
               '--batch_size', str(cfg['runtime']['batch_size']), '--workers',
               str(workers),
               '--ckpt', str(ckpt), '--extra_tag', tag, '--eval_tag', eval_tag]
    if cfg['evaluation'].get('save_predictions', True):
        command += ['--save_to_file']
    command += ['--set', 'DATA_CONFIG.DATA_SPLIT.test', 'val', 'MODEL.POST_PROCESSING.SCORE_THRESH',
                str(cfg['evaluation'].get('score_thresh', 0.1))]
    print('[command]', shlex.join(command), flush=True)
    print('[output]', output / 'eval', flush=True)
    if args.dry_run or not args.execute:
        print('[dry-run] checkpoint exists:', ckpt.is_file())
        return
    if sys.platform == 'win32':
        parser.error('请在 WSL2 Ubuntu 中运行')
    if not model.is_file():
        parser.error('缺少模型配置，请先运行 scripts/prepare_training.sh')
    if not ckpt.is_file():
        raise FileNotFoundError(f'没有训练权重: {ckpt}；先训练或传入 --checkpoint')
    numbers = re.findall(r'\d+', ckpt.stem)
    epoch_id = numbers[-1] if numbers else 'no_number'
    destination = output / 'eval' / f'epoch_{epoch_id}' / split / eval_tag
    if destination.exists():
        raise FileExistsError(f'保留已有评估结果: {destination}；请使用新的 --eval-tag')
    env = dict(os.environ, CUDA_VISIBLE_DEVICES=str(cfg['runtime']['device']).split(':')[-1])
    subprocess.run(command, cwd=framework / 'tools', env=env, check=True)


if __name__ == '__main__':
    main()
