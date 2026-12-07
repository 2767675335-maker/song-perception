#!/usr/bin/env python3
"""独立YOLO训练入口，默认只打印计划，不使用GPU。"""
import argparse
import hashlib
import json
from pathlib import Path
import sys
import yaml

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from src.utils.detection_defaults import CLASSES, DATA


def validate_resume(model, checkpoint, output, settings):
    # 仅读取本项目自己生成的训练断点。
    saved=model.ckpt
    epoch=saved.get('epoch',-1)
    config=saved.get('train_args',{})
    if not 0<=epoch<settings['epochs']-1 or saved.get('optimizer') is None:
        raise ValueError('断点没有可恢复的训练状态，或训练已完成')
    if (config.get('epochs')!=settings['epochs'] or
        Path(config.get('data','')).resolve()!=Path(settings['data']).resolve() or
        Path(config.get('save_dir','')).resolve()!=output.resolve() or
        checkpoint.resolve()!=(output/'weights/last.pt').resolve() or
        model.names!=dict(enumerate(CLASSES))):
        raise ValueError('断点与本项目的三类别训练配置不一致')
    return epoch+2


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument('--execute',action='store_true')
    parser.add_argument('--resume',action='store_true',help='从正式实验的last.pt续训')
    parser.add_argument('--config',type=Path,default=DATA/'configs/yolo.yaml')
    parser.add_argument('--split-dir',type=Path,default=DATA/'ImageSets',help='核对三类别数据划分')
    parser.add_argument('--allow-concurrent',action='store_true',help='显式允许在3D实验训练期间争用GPU，不推荐')
    args=parser.parse_args()
    settings=yaml.safe_load(args.config.read_text())
    model=str((ROOT/settings.pop('model')).resolve());data=(ROOT/settings['data']).resolve()
    manifest=json.loads((data.parent.parent/'experiment.json').read_text())
    if manifest['status']!='complete' or manifest['classes']!=list(CLASSES):
        parser.error('三类别 YOLO 数据集尚未完成')
    dataset_names = yaml.safe_load(data.read_text()).get('names')
    if dataset_names != dict(enumerate(CLASSES)):
        parser.error('数据类别应为 Car、Pedestrian、Cyclist')
    for split in ['train','val']:
        path=args.split_dir/f'{split}.txt'
        if hashlib.sha256(path.read_bytes()).hexdigest()!=manifest['split_sha256'][split]:
            parser.error(f'{split}划分与数据转换时不一致')
    settings['data']=str(data);settings['project']=str(ROOT/settings['project'])
    output=Path(settings['project'])/settings['name']
    checkpoint=output/'weights/last.pt'
    if args.resume:
        if not checkpoint.is_file():parser.error(f'缺少续训断点: {checkpoint}')
        model=str(checkpoint)
    elif output.exists():parser.error(f'保留已有实验，请用 --resume 续训: {output}')
    print(json.dumps({'model':model,'settings':settings},ensure_ascii=False,indent=2))
    if not args.execute:
        print('[dry-run] 未导入Ultralytics，未启动GPU任务');return
    if not Path(model).is_file():parser.error('缺少本地预训练权重或续训断点')
    if not args.allow_concurrent:
        sys.path.insert(0, str(ROOT/'tools'))
        from benchmark_detection import check_busy
        check_busy()
    import torch
    if not torch.cuda.is_available():parser.error('CUDA不可用，请在独立YOLO环境和可访问GPU的普通终端执行')
    from ultralytics import YOLO
    model=YOLO(model)
    if args.resume:
        next_epoch=validate_resume(model,checkpoint,output,settings)
        print(f'[resume] 从第{next_epoch}/{settings["epochs"]}轮开始',flush=True)
        model.train(resume=True)
        if model.trainer.save_dir.resolve()!=output.resolve():
            raise RuntimeError('续训输出目录与原实验不符，停止自动评估')
    else:
        model.train(**settings,exist_ok=False)


if __name__=='__main__':main()
