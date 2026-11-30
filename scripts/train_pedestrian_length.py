#!/usr/bin/env python3
"""Fine-tune matched PointPillars runs for pedestrian length or anchor assignment."""
import argparse
from copy import deepcopy
import fcntl
import hashlib
import json
from pathlib import Path
import shlex
import subprocess
import sys
import time

import yaml

from train_three_class import CLASSES, DATA, ROOT, verify

FRAMEWORK = ROOT/'external/OpenPCDet'
TOOLS = FRAMEWORK/'tools'
NAME = 'song_pointpillar_pedestrian_length'
CONFIG = Path('cfgs/custom_models')/f'{NAME}.yaml'
BASELINE = DATA/'configs/pointpillars.yaml'
CHECKPOINT = (FRAMEWORK/'output/custom_models/song_pointpillar_three_class'
              /'three_class_seed666/ckpt/checkpoint_epoch_80.pth')
OUTPUT = FRAMEWORK/'output/custom_models'/NAME
EPOCHS = 2
LEARNING_RATE = 0.0001
WEIGHTS = {'control_seed666': 1.0, 'pedestrian_length2_seed666': 2.0}


def config_data():
    config = yaml.safe_load(BASELINE.read_text())
    if config['CLASS_NAMES'] != CLASSES or config['MODEL']['DENSE_HEAD']['NAME'] != 'AnchorHeadSingle':
        raise ValueError('PointPillars three-class configuration differs from the expected baseline')
    config['MODEL']['DENSE_HEAD']['LOSS_CONFIG']['PEDESTRIAN_LENGTH_LOSS_WEIGHT'] = 1.0
    config['OPTIMIZATION']['LR'] = LEARNING_RATE
    config['OPTIMIZATION']['NUM_EPOCHS'] = EPOCHS
    return config


def command(config, tag, overrides):
    return [sys.executable, 'train.py', '--cfg_file', config.as_posix(), '--extra_tag', tag,
            '--pretrained_model', str(CHECKPOINT), '--batch_size', '1', '--workers', '0',
            '--fix_random_seed', '--ckpt_save_interval', '1', '--wo_gpu_stat', *overrides]


def experiment(anchor_assignment):
    config = config_data()
    if not anchor_assignment:
        return {
            tag: (CONFIG, config, ['--set', 'MODEL.DENSE_HEAD.LOSS_CONFIG.PEDESTRIAN_LENGTH_LOSS_WEIGHT', str(weight)])
            for tag, weight in WEIGHTS.items()
        }
    runs = {}
    for threshold in (.50, .45):
        variant = deepcopy(config)
        anchor = next(item for item in variant['MODEL']['DENSE_HEAD']['ANCHOR_GENERATOR_CONFIG']
                      if item['class_name'] == 'Pedestrian')
        if anchor['matched_threshold'] != .50:
            raise ValueError('The reference pedestrian anchor threshold changed')
        anchor['matched_threshold'] = threshold
        name = f'pedestrian_anchor{round(threshold * 100)}'
        runs[f'{name}_seed666'] = (CONFIG.with_stem(f'song_pointpillar_{name}'), variant, [])
    return runs


def evaluation_metrics(split, predictions):
    sys.path.insert(0, str(ROOT/'tools'))
    import numpy as np
    from evaluate_three_class_holdout import evaluate, load_split

    infos, rows, _, digest = load_split(split, predictions)
    metrics = evaluate(infos, rows, np.ones(3), {})
    return {'predictions_sha256': digest, 'moderate_ap_r40_percent': metrics}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--execute', action='store_true', help='Run the matched pair on CUDA')
    parser.add_argument('--resume', action='store_true', help='Reuse completed arms and resume an interrupted arm')
    parser.add_argument('--anchor-assignment', action='store_true',
                        help='Compare positive pedestrian anchor IoU 0.50 and 0.45')
    args = parser.parse_args()
    record = verify()
    if not CHECKPOINT.is_file():
        parser.error(f'缺少三类别第 80 轮权重 {CHECKPOINT}')
    runs = experiment(args.anchor_assignment)
    commands = {tag: command(config, tag, overrides) for tag, (config, _, overrides) in runs.items()}
    for cmd in commands.values():
        print('[plan]', shlex.join(cmd), flush=True)
    if not args.execute:
        print('[dry-run] 划分、数据和训练配置已核对', flush=True)
        return

    import torch
    if not torch.cuda.is_available():
        parser.error('当前环境无法访问 CUDA，请在可使用 NVIDIA GPU 的 song 环境运行')

    launch_root = ROOT/'outputs/three_class/launch'
    with (launch_root/'training.lock').open('a') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        configs = {}
        for tag, (relative, content, _) in runs.items():
            if not args.resume and (OUTPUT.with_name(relative.stem)/tag).exists():
                parser.error(f'已存在实验 {tag}，可使用 --resume 继续')
            encoded = yaml.safe_dump(content, sort_keys=False)
            config_path = TOOLS/relative
            if config_path.exists():
                if config_path.read_text() != encoded:
                    raise ValueError(f'现有实验配置内容不同 {config_path}')
            else:
                with config_path.open('x') as stream:
                    stream.write(encoded)
            configs[tag] = hashlib.sha256(config_path.read_bytes()).hexdigest()
        name = 'pedestrian_anchors' if args.anchor_assignment else 'pedestrian_length'
        launch = launch_root/f'{name}_{time.time_ns()}'
        launch.mkdir()
        plan = {'initial_checkpoint_sha256': hashlib.sha256(CHECKPOINT.read_bytes()).hexdigest(),
                'split_sha256': record['split_sha256'], 'epochs': EPOCHS,
                'learning_rate': LEARNING_RATE, 'gpu': torch.cuda.get_device_name(),
                'runs': {tag: {'command': cmd, 'config_sha256': configs[tag], 'status': 'planned'}
                         for tag, cmd in commands.items()}}
        if not args.anchor_assignment:
            plan['config_sha256'] = configs[next(iter(runs))]

        state = launch/'status.json'
        print('[log]', launch, flush=True)
        for tag, cmd in commands.items():
            entry = plan['runs'][tag]
            run_dir = OUTPUT.with_name(runs[tag][0].stem)/tag
            checkpoint = run_dir/'ckpt'/f'checkpoint_epoch_{EPOCHS}.pth'
            predictions = run_dir/'eval/eval_with_train'/f'epoch_{EPOCHS}/val/result.pkl'
            entry['status'] = 'running'
            state.write_text(json.dumps(plan, ensure_ascii=False, indent=2)+'\n')
            try:
                if not (checkpoint.is_file() and predictions.is_file()):
                    with (launch/f'{tag}.log').open('w', buffering=1) as log:
                        with subprocess.Popen(cmd, cwd=TOOLS, stdout=subprocess.PIPE,
                                              stderr=subprocess.STDOUT, text=True) as process:
                            try:
                                for line in process.stdout:
                                    print(line, end='', flush=True)
                                    log.write(line)
                                if process.wait():
                                    raise subprocess.CalledProcessError(process.returncode, cmd)
                            except BaseException:
                                if process.poll() is None:
                                    process.terminate()
                                raise
                if not checkpoint.is_file() or not predictions.is_file():
                    raise FileNotFoundError(f'训练输出不完整 {OUTPUT/tag}')
                validation = evaluation_metrics('val', predictions)
                entry.update(validation_predictions_sha256=validation['predictions_sha256'],
                             moderate_ap_r40_percent=validation['moderate_ap_r40_percent'])
                if args.anchor_assignment:
                    holdout = launch/f'{tag}_holdout'
                    holdout_command = [sys.executable, str(ROOT/'tools/run_three_class_holdout.py'),
                                       '--checkpoint', str(checkpoint), '--model-config', str(TOOLS/runs[tag][0]),
                                       '--device', 'cuda', '--split', 'holdout', '--output', str(holdout)]
                    print('[holdout]', shlex.join(holdout_command), flush=True)
                    subprocess.run(holdout_command, cwd=ROOT, check=True)
                    entry['holdout'] = evaluation_metrics('holdout', holdout/'result.pkl')
                entry.update(status='complete', checkpoint=str(checkpoint), predictions=str(predictions))
            except BaseException:
                entry['status'] = 'failed_or_interrupted'
                raise
            finally:
                state.write_text(json.dumps(plan, ensure_ascii=False, indent=2)+'\n')
        print('[done]', state, flush=True)


if __name__ == '__main__':
    main()
