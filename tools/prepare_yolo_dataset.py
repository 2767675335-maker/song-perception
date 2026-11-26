#!/usr/bin/env python3
"""将本项目KITTI图像和Car二维框转换为YOLO格式，不改动原数据。"""
import argparse
from collections import Counter
import hashlib
import json
import math
from pathlib import Path
import shutil
import cv2
import yaml

ROOT = Path(__file__).resolve().parents[1]


def convert_label(text, width, height):
    labels = []
    counts = Counter()
    for line in text.splitlines():
        if not line.strip(): continue
        p = line.split()
        if len(p) < 15: raise ValueError('KITTI标签少于15列')
        counts[p[0]] += 1
        if p[0] != 'Car': continue
        x1,y1,x2,y2 = map(float,p[4:8])
        if not all(math.isfinite(v) for v in [x1,y1,x2,y2]): raise ValueError('非有限框坐标')
        x1,x2 = max(0,min(width,x1)),max(0,min(width,x2))
        y1,y2 = max(0,min(height,y1)),max(0,min(height,y2))
        if x2 <= x1 or y2 <= y1:
            counts['invalid_car_boxes'] += 1
            continue
        labels.append(f'0 {(x1+x2)/(2*width):.9f} {(y1+y2)/(2*height):.9f} {(x2-x1)/width:.9f} {(y2-y1)/height:.9f}')
    return labels, counts


def prepare(source, destination, copy_images=False):
    source,destination = Path(source).resolve(),Path(destination).resolve()
    if destination.exists(): raise FileExistsError(f'不覆盖已有目录: {destination}')
    ids = {s:(source/'ImageSets'/f'{s}.txt').read_text().split() for s in ['train','val']}
    for split,values in ids.items():
        if not values or len(values)!=len(set(values)): raise ValueError(f'{split}为空或有重复ID')
        if any(len(v)!=6 or not v.isdigit() for v in values): raise ValueError('样本ID必须为6位数字')
    if set(ids['train']) & set(ids['val']): raise ValueError('训练/验证划分重叠')
    # 转换与完整性检查通过后才开始写入，失败时保留明确的未完成状态。
    records=[];totals={}
    for split,values in ids.items():
        counts=Counter()
        for sample in values:
            image=source/'training/image_2'/f'{sample}.png'
            pixels=cv2.imread(str(image))
            if pixels is None: raise ValueError(f'无法读取图像: {image}')
            height,width=pixels.shape[:2]
            labels,stats=convert_label((source/'training/label_2'/f'{sample}.txt').read_text(),width,height)
            counts.update(stats);counts['exported_car_boxes']+=len(labels)
            counts['empty_car_images']+=not labels
            records.append((split,sample,image,labels))
        totals[split]={'frames':len(values),'counts':dict(counts)}
    destination.mkdir(parents=True)
    manifest={'status':'writing','source':str(source),'image_mode':'copy' if copy_images else 'symlink',
        'classes':{0:'Car'},'splits':totals,
        'policy':'All positive-area clipped Car boxes, no KITTI difficulty filtering. Van/other classes/DontCare have no YOLO target. Standard YOLO metrics do NOT implement KITTI ignore rules.',
        'split_sha256':{s:hashlib.sha256((source/'ImageSets'/f'{s}.txt').read_bytes()).hexdigest() for s in ids}}
    target=destination/'manifest.json';target.write_text(json.dumps(manifest,ensure_ascii=False,indent=2))
    for split in ids:
        (destination/'images'/split).mkdir(parents=True)
        (destination/'labels'/split).mkdir(parents=True)
    for split,sample,image,labels in records:
        output=destination/'images'/split/image.name
        if copy_images: shutil.copy2(image,output)
        else: output.symlink_to(image.resolve())
        (destination/'labels'/split/f'{sample}.txt').write_text('\n'.join(labels)+ ('\n' if labels else ''))
    (destination/'dataset.yaml').write_text(yaml.safe_dump({'path':str(destination),'train':'images/train','val':'images/val','names':{0:'Car'}},sort_keys=False))
    manifest['status']='complete';target.write_text(json.dumps(manifest,ensure_ascii=False,indent=2))
    print(json.dumps(manifest,ensure_ascii=False,indent=2))
    return manifest


if __name__=='__main__':
    parser=argparse.ArgumentParser(description='沿用现有帧划分，转换KITTI Car二维框')
    parser.add_argument('--source',type=Path,default=ROOT/'data/processed/kitti_format')
    parser.add_argument('--output',type=Path,default=ROOT/'data/processed/yolo_car')
    parser.add_argument('--copy-images',action='store_true',help='复制真实图片，适合迁移；默认软链接节省磁盘')
    args=parser.parse_args();prepare(args.source,args.output,args.copy_images)
