#!/usr/bin/env python3
"""Isolated drive-split training launcher. Prints plan unless --execute is given."""
import argparse
import hashlib
import json
from pathlib import Path
import pickle
import shlex
import shutil
import subprocess
import sys

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / 'data/processed/kitti_sequence_seed666'


def verify_data():
    record = json.loads((DATA / 'experiment.json').read_text())
    if record['status'] != 'database_ready':
        raise ValueError('新训练集增强数据库尚未完成')
    ids = {}
    for split, expected in record['split_sha256'].items():
        path = DATA / 'ImageSets' / f'{split}.txt'
        if hashlib.sha256(path.read_bytes()).hexdigest() != expected:
            raise ValueError('划分与计划不一致')
        ids[split] = set(path.read_text().split())
        infos = pickle.loads((DATA / f'kitti_infos_{split}.pkl').read_bytes())
        if len(infos) != len(ids[split]) or {str(r['point_cloud']['lidar_idx']) for r in infos} != ids[split]:
            raise ValueError('逐帧info与新划分不一致')
    database_path = DATA / 'kitti_dbinfos_train.pkl'
    if hashlib.sha256(database_path.read_bytes()).hexdigest() != record['augmentation']['dbinfo_sha256']:
        raise ValueError('新增强数据库摘要不一致')
    database = pickle.loads(database_path.read_bytes())
    if any(str(row['image_idx']) not in ids['train'] or not (DATA / row['path']).is_file() for rows in database.values() for row in rows):
        raise ValueError('增强数据库包含非训练帧或缺失文件')
    return record


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('model', choices=['pointpillars', 'yolo'])
    parser.add_argument('--execute', action='store_true')
    args = parser.parse_args()
    verify_data()
    conda = shutil.which('conda') or str(Path.home() / 'miniconda3/bin/conda')
    framework = ROOT / 'external/OpenPCDet'
    if args.model == 'pointpillars':
        target = framework / 'tools/cfgs/custom_models/song_pointpillar_sequence.yaml'
        prepared = DATA / 'configs/pointpillars.yaml'
        if target.exists() and target.read_bytes() != prepared.read_bytes():
            parser.error('已有同名模型配置与准备版本不同，不覆盖')
        output = framework / 'output/custom_models/song_pointpillar_sequence/drive_seed666'
        command = [conda, 'run', '--no-capture-output', '-n', 'song', 'python', 'train.py',
                   '--cfg_file', 'cfgs/custom_models/song_pointpillar_sequence.yaml', '--extra_tag', 'drive_seed666',
                   '--batch_size', '1', '--workers', '0', '--epochs', '80', '--fix_random_seed',
                   '--ckpt_save_interval', '5', '--wo_gpu_stat']
        cwd = framework / 'tools'
    else:
        output = ROOT / 'outputs/yolo_sequence/yolov8n_drive_seed666'
        command = [conda, 'run', '--no-capture-output', '-n', 'song-yolo', 'python', 'scripts/train_yolo.py',
                   '--config', str(DATA / 'configs/yolo_train.yaml'), '--split-dir', str(DATA / 'ImageSets')]
        if args.execute:
            command += ['--execute']
        cwd = ROOT
    if output.exists():
        parser.error('独立训练输出已存在；不自动恢复或覆盖，请先检查状态')
    print('[output]', output, flush=True)
    print('[command]', shlex.join(command), flush=True)
    if not args.execute:
        print('[dry-run] 数据检查通过；未启动训练，未修改基线')
        return
    gpu = subprocess.run(['nvidia-smi', '--query-compute-apps=pid,process_name', '--format=csv,noheader'], capture_output=True, text=True)
    if gpu.returncode or gpu.stdout.strip():
        parser.error('GPU不可访问或有计算进程；未启动训练')
    if args.model == 'pointpillars' and not target.exists():
        shutil.copy2(prepared, target)
    subprocess.run(command, cwd=cwd, check=True)


if __name__ == '__main__':
    main()
