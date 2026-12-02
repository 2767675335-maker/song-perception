#!/usr/bin/env python3
"""Validated center15 experiment launcher with logs and automatic comparison."""
import argparse
import datetime
import fcntl
import hashlib
import json
import os
from pathlib import Path
import re
import shlex
import subprocess
import sys
import yaml

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/'tools'))
from prepare_localization_experiment import build_variant


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def validate(plan, root=ROOT):
    baseline = Path(plan['baseline_config'])
    variant = Path(plan['variant_config'])
    if digest(baseline) != plan['baseline_config_sha256']:
        raise ValueError('归档基线配置已改变，停止以免混淆实验')
    original = yaml.safe_load(baseline.read_text())
    actual = yaml.safe_load(variant.read_text())
    if actual != build_variant(original):
        raise ValueError('实验配置并非只改中心残差权重，停止训练')
    base_yaml = Path(actual['DATA_CONFIG']['_BASE_CONFIG_'])
    if not base_yaml.is_file():
        raise FileNotFoundError(f'缺少基础数据配置: {base_yaml}')
    data_cfg = yaml.safe_load(base_yaml.read_text())
    dataset = Path(data_cfg['DATA_PATH'])
    for split in ['train','val']:
        path = root/'data/processed/kitti_format/ImageSets'/f'{split}.txt'
        if digest(path) != plan[f'{split}_split_sha256']:
            raise ValueError(f'{split}划分已改变，停止训练')
        if digest(dataset/'ImageSets'/f'{split}.txt') != digest(path):
            raise ValueError(f'OpenPCDet实际{split}划分与计划不一致')
        for info in data_cfg['INFO_PATH']['train' if split=='train' else 'test']:
            if not (dataset/info).is_file():
                raise FileNotFoundError(dataset/info)
    if not (dataset/'kitti_dbinfos_train.pkl').is_file():
        raise FileNotFoundError('缺少训练增强数据库索引')


def parse_ap(text):
    match = re.search(r'Car AP_R40@0\.70, 0\.70, 0\.70:\s*bbox[^\n]*\nbev\s+AP:([^\n]+)\n3d\s+AP:([^\n]+)',text)
    if not match:
        raise ValueError('未找到严格IoU=0.7 Car AP_R40，不能生成比较')
    return {key: dict(zip(['Easy','Moderate','Hard'],map(float,line.strip().split(','))))
            for key,line in zip(['BEV','3D'],match.groups())}


def main():
    parser=argparse.ArgumentParser(description='独立中心定位权重实验，训练后自动评估比较')
    parser.add_argument('--dry-run',action='store_true')
    parser.add_argument('--resume',type=Path,help='显式指定本实验目录下的断点；不自动恢复')
    args=parser.parse_args()
    plan=json.loads((ROOT/'outputs/experiment_plans/center15.json').read_text())
    validate(plan)
    output=Path(plan['output'])
    if args.resume:
        args.resume=args.resume.resolve()
        if not args.resume.is_file() or args.resume.parent != (output/'ckpt').resolve():
            parser.error('resume必须是本实验ckpt目录内已有的权重')
    elif output.exists():
        parser.error(f'实验目录已存在，拒绝自动恢复或覆盖: {output}；如需继续请显式传入 --resume')
    command=shlex.split(plan['train_command']);command[0]=sys.executable
    if args.resume:command+=['--ckpt',str(args.resume)]
    epoch80=output/'ckpt/checkpoint_epoch_80.pth'
    eval_tag=datetime.datetime.now().strftime('final_%Y%m%d-%H%M%S')
    evaluation=[sys.executable,'test.py','--cfg_file','cfgs/custom_models/song_pointpillar_center15.yaml',
        '--batch_size','1','--workers','0','--ckpt',str(epoch80),'--extra_tag','center15_seed666',
        '--eval_tag',eval_tag,'--save_to_file','--set','DATA_CONFIG.DATA_SPLIT.test','val',
        'MODEL.POST_PROCESSING.SCORE_THRESH','0.1']
    print('[check] 配置单项改动、划分、数据索引通过',flush=True)
    print('[train]',shlex.join(command),flush=True)
    print('[evaluate]',shlex.join(evaluation),flush=True)
    print('[output]',output,flush=True)
    if args.dry_run:
        print('[dry-run] 未启动训练，尚未检查GPU')
        return
    os.environ.setdefault('CUDA_VISIBLE_DEVICES','0')
    import torch
    if not torch.cuda.is_available():
        parser.error('CUDA不可用，训练未启动；请在普通桌面终端执行 scripts/train_center15.sh')
    launch=ROOT/'outputs/localization_launch'/datetime.datetime.now().strftime('%Y%m%d-%H%M%S-%f')
    launch.mkdir(parents=True)
    with (launch.parent/'center15.lock').open('a') as lock:
        try:fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        except BlockingIOError:parser.error('另一个center15启动进程正在运行')
        # Recheck after locking to close races between simultaneous launches.
        if output.exists() and not args.resume:
            parser.error('实验目录已被其他进程创建，停止')
        state={'status':'starting','gpu':torch.cuda.get_device_name(),'torch':torch.__version__,
               'output':str(output),'train_command':command,'eval_command':evaluation,
               'started_at':datetime.datetime.now().isoformat()}
        def save():
            (launch/'status.json').write_text(json.dumps(state,ensure_ascii=False,indent=2))
        save()
        print('[log]',launch/'console.log',flush=True)
        (launch/'plan.json').write_text(json.dumps(plan,ensure_ascii=False,indent=2))
        with (launch/'console.log').open('w',buffering=1) as log:
            def run(cmd):
                with subprocess.Popen(cmd,cwd=plan['working_directory'],stdout=subprocess.PIPE,
                    stderr=subprocess.STDOUT,text=True,bufsize=1) as process:
                    try:
                        for line in process.stdout:
                            print(line,end='',flush=True);log.write(line)
                        code=process.wait()
                    except BaseException:
                        process.terminate();process.wait();raise
                if code:raise subprocess.CalledProcessError(code,cmd)
            try:
                state['status']='training';save();run(command)
                state['status']='evaluating';save();run(evaluation)
                eval_dir=output/'eval/epoch_80/val'/eval_tag
                logs=list(eval_dir.glob('log_eval_*.txt'))
                if len(logs)!=1:raise ValueError('独立评估日志数量异常')
                new=parse_ap(logs[0].read_text())
                old_path=ROOT/'external/OpenPCDet/output/custom_models/song_pointpillar_car/thesis_pp_car/eval/epoch_80/val/val/log_eval_20261115-045944.txt'
                old=parse_ap(old_path.read_text())
                comparison={'baseline':old,'center15':new,
                    'delta_percentage_points':{m:{d:new[m][d]-old[m][d] for d in old[m]} for m in old},
                    'baseline_log':str(old_path),'variant_log':str(logs[0]),
                    'note':'Same random-frame validation split, one seed; model-development comparison, not independent test.'}
                (launch/'comparison.json').write_text(json.dumps(comparison,ensure_ascii=False,indent=2))
                rows=['# 中心定位权重对照结果','','同一验证集、固定第80轮，单位为百分比；变化为百分点。','','| 指标 | 基线 | center15 | 变化 |','| --- | --- | --- | --- |']
                for m in old:
                    for d in old[m]:rows.append(f'| {m} {d} | {old[m][d]:.4f} | {new[m][d]:.4f} | {new[m][d]-old[m][d]:+.4f} |')
                rows+=['','这是使用已参与诊断的随机帧验证集进行的单种子开发实验，不是独立泛化测试。不得仅选择改善的指标报告。']
                (launch/'comparison.md').write_text('\n'.join(rows))
                state.update(status='complete',comparison=str(launch/'comparison.md'))
                print('[done]',launch/'comparison.md',flush=True)
            except BaseException as error:
                state.update(status='interrupted' if isinstance(error,KeyboardInterrupt) else 'failed',error=str(error))
                raise
            finally:
                state['updated_at']=datetime.datetime.now().isoformat();save()


if __name__=='__main__':main()
