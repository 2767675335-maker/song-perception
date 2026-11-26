#!/usr/bin/env python3
"""GPU空闲时用独立16/8帧、1轮验证YOLO训练与推理，不改正式数据。"""
import argparse
import json
from pathlib import Path
import sys
import yaml

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from src.evaluation.benchmark import select_ids
from benchmark_detection import check_busy


def prepare_data(output):
    source=ROOT/'data/processed/yolo_car'
    counts={'train':16,'val':8};selection={}
    for split,count in counts.items():
        ids=(ROOT/'data/processed/kitti_format/ImageSets'/f'{split}.txt').read_text().split()
        selected=select_ids(ids,count);selection[split]=selected
        for directory in ['images','labels']:(output/directory/split).mkdir(parents=True,exist_ok=False)
        for sample in selected:
            for directory,extension in [('images','.png'),('labels','.txt')]:
                path=source/directory/split/(sample+extension)
                if not path.is_file():raise FileNotFoundError(path)
                (output/directory/split/path.name).symlink_to(path.resolve())
    (output/'dataset.yaml').write_text(yaml.safe_dump({'path':str(output.resolve()),'train':'images/train','val':'images/val','names':{0:'Car'}}))
    return selection


def main():
    parser=argparse.ArgumentParser();parser.add_argument('--output',type=Path,required=True)
    args=parser.parse_args();output=args.output.resolve()
    if output.exists():parser.error('不覆盖已有试跑')
    check_busy()
    import torch
    if not torch.cuda.is_available():parser.error('CUDA不可用')
    from ultralytics import YOLO
    selection=prepare_data(output/'data')
    record={'status':'training','selection':selection,'epochs':1,'purpose':'pipeline smoke only, not an accuracy experiment'}
    def save():(output/'status.json').write_text(json.dumps(record,ensure_ascii=False,indent=2))
    save()
    try:
        YOLO(str(ROOT/'checkpoints/yolo_pretrained/yolov8n.pt')).train(data=str(output/'data/dataset.yaml'),
            epochs=1,imgsz=640,batch=4,workers=0,device=0,amp=False,cache=False,seed=666,
            project=str(output),name='run',exist_ok=False,plots=False)
        # 检查单类权重能重新加载并推理；使用试跑数据，不能当作泛化结论。
        checkpoint=output/'run/weights/last.pt'
        result=YOLO(str(checkpoint)).predict(source=str(output/'data/images/val'),device=0,save=False,verbose=False)
        if len(result)!=8:raise RuntimeError('小样本预测帧数异常')
        if any(len(r.names)!=1 or r.names[0]!='Car' for r in result):raise RuntimeError('试跑类别异常')
        record.update(status='complete',predicted_frames=len(result))
    except BaseException as error:
        record.update(status='failed',error=str(error));raise
    finally:save()


if __name__=='__main__':main()
