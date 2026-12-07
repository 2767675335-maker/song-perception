#!/usr/bin/env python3
"""Run isolated three-class models sequentially. Default checks only."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import pickle
import shutil
import signal
import subprocess
import sys
import time

ROOT=Path(__file__).resolve().parents[1]
DATA=ROOT/'data/processed/kitti_three_class_seed666'
CLASSES=['Car','Pedestrian','Cyclist']


def verify():
    record=json.loads((DATA/'experiment.json').read_text())
    sha=lambda p:hashlib.sha256(p.read_bytes()).hexdigest()
    if record['status']!='complete' or record['classes']!=CLASSES:raise ValueError('数据准备未完成')
    for name,h in record['config_sha256'].items():
        if sha(DATA/'configs'/name)!=h:raise ValueError('配置变化: '+name)
    sets={}
    for split,h in record['split_sha256'].items():
        path=DATA/f'ImageSets/{split}.txt';ids=path.read_text().split()
        if sha(path)!=h or len(ids)!=len(set(ids)):raise ValueError('划分变化')
        with (DATA/f'kitti_infos_{split}.pkl').open('rb') as f:infos=pickle.load(f)
        if len(infos)!=len(ids) or {str(i['point_cloud']['lidar_idx']) for i in infos}!=set(ids):raise ValueError('info不完整')
        sets[split]=set(ids)
    if sets['train']&sets['val'] or sets['train']&sets['holdout'] or sets['val']&sets['holdout']:raise ValueError('划分重叠')
    path=DATA/'kitti_dbinfos_train.pkl'
    if sha(path)!=record['dbinfo_sha256']:raise ValueError('增强索引摘要变化')
    with path.open('rb') as f:db=pickle.load(f)
    for name in CLASSES:
        if len(db[name])!=record['train_augmentation_counts'][name]:raise ValueError('增强类别数量异常')
        for r in db[name]:
            p=Path(r['path'])
            if r['image_idx'] not in sets['train'] or not p.is_file() or p.stat().st_size!=16*r['num_points_in_gt']:raise ValueError('增强点云来源或大小错误')
    for split in ['train','val']:
        for fid in sets[split]:
            for rel in [f'images/{split}/{fid}.png',f'labels/{split}/{fid}.txt']:
                if not (DATA/'yolo'/rel).is_file():raise ValueError('YOLO输入缺失: '+rel)
    return record


def yolo_worker():
    import yaml
    import torch
    from ultralytics import YOLO
    if not torch.cuda.is_available():raise RuntimeError('CUDA不可用')
    settings=yaml.safe_load((DATA/'configs/yolo.yaml').read_text())
    model=YOLO(settings.pop('model'))
    model.train(**settings)
    if model.names!={i:n for i,n in enumerate(CLASSES)}:raise RuntimeError('训练类别映射不符')


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('model',choices=['yolo','pointpillars','all'],nargs='?',default='all')
    parser.add_argument('--execute',action='store_true')
    parser.add_argument('--yolo-worker',action='store_true',help=argparse.SUPPRESS)
    args=parser.parse_args();record=verify()
    if args.yolo_worker:yolo_worker();return
    conda=shutil.which('conda') or str(Path.home()/'miniconda3/bin/conda')
    framework=ROOT/'external/OpenPCDet'
    target=framework/'tools/cfgs/custom_models/song_pointpillar_three_class.yaml'
    models=['yolo','pointpillars'] if args.model=='all' else [args.model]
    commands={
        'yolo':([conda,'run','--no-capture-output','-n','song-yolo','python',str(Path(__file__).resolve()),'yolo','--yolo-worker'],ROOT,ROOT/'outputs/three_class/yolo/yolov8n_3class_drive_seed666'),
        'pointpillars':([conda,'run','--no-capture-output','-n','song','python','train.py','--cfg_file','cfgs/custom_models/song_pointpillar_three_class.yaml','--extra_tag','three_class_seed666','--batch_size','1','--workers','0','--epochs','80','--fix_random_seed','--ckpt_save_interval','5','--wo_gpu_stat'],framework/'tools',framework/'output/custom_models/song_pointpillar_three_class/three_class_seed666')}
    for model in models:
        command,cwd,out=commands[model]
        if args.execute and out.exists():parser.error('已有训练输出，不自动覆盖或续训: '+str(out))
        print('[plan]',model,'80 epochs;',out,flush=True)
    print('[check] 三类别、划分、GT、增强点云及YOLO输入完整',flush=True)
    if not args.execute:
        print('[dry-run] 未开始训练');return
    import fcntl
    logs=ROOT/'outputs/three_class/launch';logs.mkdir(parents=True,exist_ok=True)
    with (logs/'training.lock').open('a') as lock:
        try:fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        except BlockingIOError:parser.error('三类别实验已经运行')
        gpu=subprocess.run(['nvidia-smi','--query-compute-apps=pid,process_name','--format=csv,noheader'],capture_output=True,text=True)
        if gpu.returncode or gpu.stdout.strip():parser.error('GPU不可访问或已有计算任务，请在普通GPU终端运行')
        if 'pointpillars' in models:
            if target.exists() and target.read_bytes()!=(DATA/'configs/pointpillars.yaml').read_bytes():parser.error('已有同名PP配置不同，不覆盖')
            if not target.exists():shutil.copy2(DATA/'configs/pointpillars.yaml',target)
        run=logs/str(time.time_ns());run.mkdir()
        for model in models:
            command,cwd,out=commands[model]
            status={'model':model,'status':'running','classes':CLASSES,'command':command,'output':str(out),'split_sha256':record['split_sha256']}
            state=run/(model+'.json');state.write_text(json.dumps(status,ensure_ascii=False,indent=2))
            with (run/(model+'.log')).open('w') as log:
                child=subprocess.Popen(command,cwd=cwd,stdout=subprocess.PIPE,stderr=subprocess.STDOUT,text=True,start_new_session=True)
                try:
                    for line in child.stdout:print(line,end='',flush=True);log.write(line);log.flush()
                    if child.wait():raise RuntimeError(model+'训练失败，见日志')
                    status['status']='process_completed_evaluation_review_pending'
                except BaseException as error:
                    if child.poll() is None:
                        os.killpg(child.pid,signal.SIGTERM)
                        try:child.wait(timeout=10)
                        except subprocess.TimeoutExpired:os.killpg(child.pid,signal.SIGKILL);child.wait()
                    status.update(status='interrupted_or_failed',error=str(error));raise
                finally:state.write_text(json.dumps(status,ensure_ascii=False,indent=2))
        print('[done] 两套进程完成；请核查80轮完整性和各类别评价，不自动使用公司测试数据')


if __name__=='__main__':main()
