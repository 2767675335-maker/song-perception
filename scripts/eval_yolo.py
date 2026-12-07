#!/usr/bin/env python3
"""评估YOLO二维指标并导出逐帧原图像素坐标预测。"""
import argparse
import datetime
import hashlib
import json
from pathlib import Path
import sys
import cv2

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from src.utils.detection_defaults import CLASSES, DATA, YOLO_IMAGE_SIZE, YOLO_WEIGHTS


def export_predictions(model, files, destination, imgsz=YOLO_IMAGE_SIZE):
    """一次读取一张图，避免Ultralytics路径列表同时打开全部PIL文件。"""
    count=0
    for path in files:
        image=cv2.imread(str(path))
        if image is None:raise ValueError(f'无法读取图像: {path}')
        results=model.predict(source=image,stream=False,imgsz=imgsz,batch=1,device=0,
                              half=False,conf=.001,iou=.7,max_det=300,save=False,verbose=False)
        if len(results)!=1:raise RuntimeError(f'{path}: 单帧预测返回数量异常')
        boxes=results[0].boxes
        objects=[{'class':CLASSES[int(cls)],'bbox_xyxy':bbox,'score':float(score)}
                 for bbox,score,cls in zip(boxes.xyxy.cpu().tolist(),boxes.conf.cpu().tolist(),boxes.cls.cpu().tolist(), strict=True)]
        sample=path.stem
        (destination/f'{sample}.json').write_text(json.dumps({'frame_id':sample,'objects':objects},ensure_ascii=False,indent=2))
        count+=1
        del image,results,boxes,objects
        if count%100==0 or count==len(files):print(f'[export] {count}/{len(files)}',flush=True)
    if {p.stem for p in destination.glob('*.json')}!={p.stem for p in files}:
        raise RuntimeError('预测导出帧覆盖不完整')
    return count


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument('--checkpoint',type=Path,default=YOLO_WEIGHTS)
    parser.add_argument('--imgsz',type=int,default=YOLO_IMAGE_SIZE)
    parser.add_argument('--execute',action='store_true')
    parser.add_argument('--output',type=Path)
    args=parser.parse_args()
    data=DATA/'yolo';manifest=json.loads((DATA/'experiment.json').read_text())
    if manifest['status']!='complete' or manifest['classes']!=list(CLASSES):
        parser.error('三类别数据准备未完成')
    if args.imgsz < 32 or args.imgsz % 32:
        parser.error('imgsz 必须为 32 的正整数倍')
    if not args.checkpoint.is_file():parser.error('模型权重不存在')
    output=(args.output or ROOT/'outputs/three_class/yolo_eval'/datetime.datetime.now().strftime('%Y%m%d-%H%M%S')).resolve()
    if output.exists():parser.error('不覆盖已有评估目录')
    print('[checkpoint]',args.checkpoint.resolve());print('[output]',output)
    if not args.execute:print('[dry-run] 未启动评估');return
    import torch
    if not torch.cuda.is_available():parser.error('CUDA不可用')
    from ultralytics import YOLO
    model=YOLO(str(args.checkpoint.resolve()))
    if model.names!=dict(enumerate(CLASSES)):parser.error('需要 Car、Pedestrian、Cyclist 三类别权重')
    output.mkdir(parents=True)
    metrics=model.val(data=str(data/'dataset.yaml'),split='val',imgsz=args.imgsz,batch=1,workers=0,
                      device=0,half=False,conf=.001,iou=.7,max_det=300,
                      project=str(output),name='standard_metrics',plots=True)
    # 单独推理导出，避免将Ultralytics规范化txt误作KITTI像素框。
    files=sorted((data/'images/val').glob('*.png'))
    record={'status':'exporting','checkpoint':str(args.checkpoint.resolve()),
        'sha256':hashlib.sha256(args.checkpoint.read_bytes()).hexdigest(),
        'standard_metrics':{k:float(v) for k,v in metrics.results_dict.items()},
        'protocol':'Ultralytics standard 2D metrics; no KITTI Van/DontCare/difficulty ignore rules',
        'prediction_conf_floor':.001,'nms_iou':.7,'max_det':300,'frames':len(files),
        'classes':CLASSES,'imgsz':args.imgsz,'split_sha256':manifest['split_sha256']['val']}
    (output/'manifest.json').write_text(json.dumps(record,ensure_ascii=False,indent=2))
    destination=output/'predictions';destination.mkdir()
    try:
        export_predictions(model,files,destination,args.imgsz)
    except BaseException as error:
        record.update(status='failed',error=str(error))
        (output/'manifest.json').write_text(json.dumps(record,ensure_ascii=False,indent=2))
        raise
    record['status']='complete';(output/'manifest.json').write_text(json.dumps(record,ensure_ascii=False,indent=2))
    print('[done]',output)


if __name__=='__main__':main()
