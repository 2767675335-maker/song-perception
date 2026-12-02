#!/usr/bin/env python3
"""CPU检查独立环境、依赖、预训练模型，不启动CUDA计算。"""
import argparse
import hashlib
import importlib.metadata
import json
from pathlib import Path
import sys

ROOT=Path(__file__).resolve().parents[1]


def main():
    parser=argparse.ArgumentParser();parser.add_argument('--load-model',action='store_true',help='在CPU加载可信官方权重校验网络')
    args=parser.parse_args()
    if Path(sys.prefix).name!='song-yolo':parser.error('请先激活独立song-yolo环境')
    expected={'torch':'2.5.1+cu124','torchvision':'0.20.1+cu124','ultralytics':'8.3.0',
              'numpy':'1.26.4','opencv-python':'4.10.0.84','numba':'0.60.0','PyYAML':'6.0.2'}
    actual={};bad=[]
    for package,wanted in expected.items():
        try:version=importlib.metadata.version(package)
        except importlib.metadata.PackageNotFoundError:version='missing'
        actual[package]=version
        if version!=wanted:bad.append(package)
    if bad:raise SystemExit('依赖未完成或版本不符: '+json.dumps(actual,ensure_ascii=False))
    import torch,torchvision,ultralytics,numba,cv2,yaml
    weights=ROOT/'checkpoints/yolo_pretrained/yolov8n.pt'
    source=json.loads(weights.with_suffix('.json').read_text())
    if hashlib.sha256(weights.read_bytes()).hexdigest()!=source['sha256']:raise ValueError('预训练权重摘要异常')
    if args.load_model:
        from ultralytics import YOLO
        model=YOLO(str(weights));model.model.cpu()
        if len(model.names)!=80:raise ValueError('预期官方COCO 80类预训练权重')
    out=ROOT/'outputs/yolo_setup';out.mkdir(parents=True,exist_ok=True)
    record={'passed':True,'prefix':sys.prefix,'versions':actual,'weights_sha256':source['sha256'],
            'model_loaded_on_cpu':args.load_model,'gpu_training_verified':False}
    (out/'environment.json').write_text(json.dumps(record,ensure_ascii=False,indent=2));print(json.dumps(record,ensure_ascii=False,indent=2))


if __name__=='__main__':main()
