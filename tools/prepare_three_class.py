#!/usr/bin/env python3
"""Prepare isolated KITTI three-class datasets/configs using existing drive split."""
from collections import Counter
import hashlib
import json
from pathlib import Path
import pickle
import shutil

import numpy as np
from PIL import Image
import yaml

ROOT = Path(__file__).resolve().parents[1]
SOURCE = ROOT / 'data/processed/kitti_sequence_seed666'
DEST = ROOT / 'data/processed/kitti_three_class_seed666'
CLASSES = ['Car', 'Pedestrian', 'Cyclist']


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def main():
    if DEST.exists():
        raise FileExistsError(f'不覆盖已有目录: {DEST}')
    original = json.loads((SOURCE / 'experiment.json').read_text())
    splits, infos, db = {}, {}, {name: [] for name in CLASSES}
    for split, expected in original['split_sha256'].items():
        file = SOURCE / f'ImageSets/{split}.txt'
        if sha(file) != expected:
            raise ValueError('原划分摘要不符')
        ids = file.read_text().split()
        with (SOURCE / f'kitti_infos_{split}.pkl').open('rb') as handle:
            rows = pickle.load(handle)  # Trusted project-generated GT metadata.
        if len(ids) != len(set(ids)) or len(rows) != len(ids) or {str(r['point_cloud']['lidar_idx']) for r in rows} != set(ids):
            raise ValueError('GT info帧不完整')
        splits[split], infos[split] = ids, rows
    if any(set(splits[a]) & set(splits[b]) for a,b in [('train','val'),('train','holdout'),('val','holdout')]):
        raise ValueError('划分有重叠')
    # Original builder wrote all object bins, but indexed only Car. Reindex
    # existing train-only bins; use their byte counts, not FOV point counts.
    for row in infos['train']:
        fid = str(row['point_cloud']['lidar_idx']); a = row['annos']
        for i, name in enumerate(a['name']):
            if name not in CLASSES:
                continue
            file = SOURCE / f'gt_database/{fid}_{name}_{i}.bin'
            if not file.is_file() or file.stat().st_size % 16:
                raise ValueError(f'训练增强点云缺失或损坏: {file}')
            db[name].append({'name':name, 'path':str(file.resolve()), 'image_idx':fid,
                'gt_idx':i, 'box3d_lidar':a['gt_boxes_lidar'][i],
                'num_points_in_gt':file.stat().st_size//16, 'difficulty':a['difficulty'][i],
                'bbox':a['bbox'][i], 'score':a['score'][i]})
    DEST.mkdir(parents=True); (DEST/'ImageSets').mkdir(); (DEST/'configs').mkdir()
    (DEST/'training').symlink_to((SOURCE/'training').resolve(), target_is_directory=True)
    for split in splits:
        shutil.copy2(SOURCE/f'ImageSets/{split}.txt',DEST/f'ImageSets/{split}.txt')
        shutil.copy2(SOURCE/f'kitti_infos_{split}.pkl',DEST/f'kitti_infos_{split}.pkl')
    with (DEST/'kitti_dbinfos_train.pkl').open('wb') as f:
        pickle.dump(db,f)
    yolo = DEST/'yolo'; records = {}; counts = {}
    for split in ['train','val']:
        totals = Counter(); records[split] = []
        for fid in splits[split]:
            image = SOURCE/f'training/image_2/{fid}.png'
            with Image.open(image) as im:
                width,height = im.size
            lines = []
            for text in (SOURCE/f'training/label_2/{fid}.txt').read_text().splitlines():
                fields=text.split()
                if not fields or fields[0] not in CLASSES:
                    continue
                box=np.asarray(list(map(float,fields[4:8])))
                if not np.isfinite(box).all():
                    raise ValueError('非有限标签')
                x1,x2=np.clip(box[[0,2]],0,width); y1,y2=np.clip(box[[1,3]],0,height)
                if x2<=x1 or y2<=y1:
                    totals['invalid_boxes']+=1;continue
                values=[(x1+x2)/(2*width),(y1+y2)/(2*height),(x2-x1)/width,(y2-y1)/height]
                lines.append(str(CLASSES.index(fields[0]))+' '+' '.join(f'{v:.9f}' for v in values))
                totals[fields[0]]+=1
            totals['empty_images']+=not lines
            records[split].append((fid,image,lines))
        counts[split]={'frames':len(splits[split]),'counts':dict(totals)}
    for split in records:
        (yolo/f'images/{split}').mkdir(parents=True);(yolo/f'labels/{split}').mkdir(parents=True)
        for fid,image,lines in records[split]:
            (yolo/f'images/{split}/{fid}.png').symlink_to(image.resolve())
            (yolo/f'labels/{split}/{fid}.txt').write_text('\n'.join(lines)+ ('\n' if lines else ''))
    dump=lambda path,obj:path.write_text(yaml.safe_dump(obj,allow_unicode=True,sort_keys=False))
    dump(yolo/'dataset.yaml',{'path':str(yolo),'train':'images/train','val':'images/val','names':dict(enumerate(CLASSES))})
    dataset=yaml.safe_load((SOURCE/'configs/sequence_dataset.yaml').read_text())
    dataset.update(DATA_PATH=str(DEST),CLASS_NAMES=CLASSES)
    sampler=dataset['DATA_AUGMENTOR']['AUG_CONFIG_LIST'][0]
    sampler['PREPARE']['filter_by_min_points']=[f'{name}:5' for name in CLASSES]
    sampler['SAMPLE_GROUPS']=[f'{name}:15' for name in CLASSES]
    dump(DEST/'configs/dataset.yaml',dataset)
    cfg=yaml.safe_load((ROOT/'external/OpenPCDet/tools/cfgs/custom_models/song_pointpillar_sequence.yaml').read_text())
    official=yaml.safe_load((ROOT/'external/OpenPCDet/tools/cfgs/kitti_models/pointpillar.yaml').read_text())
    cfg['CLASS_NAMES']=CLASSES;cfg['DATA_CONFIG']={'_BASE_CONFIG_':str(DEST/'configs/dataset.yaml')}
    cfg['MODEL']['DENSE_HEAD']['ANCHOR_GENERATOR_CONFIG']=official['MODEL']['DENSE_HEAD']['ANCHOR_GENERATOR_CONFIG']
    dump(DEST/'configs/pointpillars.yaml',cfg)
    dump(DEST/'configs/yolo.yaml',{'model':str(ROOT/'checkpoints/yolo_pretrained/yolov8n.pt'),
        'data':str(yolo/'dataset.yaml'),'epochs':80,'patience':100,'imgsz':768,'batch':4,'workers':0,
        'device':0,'seed':666,'deterministic':True,'amp':False,'cache':False,
        'project':str(ROOT/'outputs/three_class/yolo'),'name':'yolov8n_3class_drive_seed666','exist_ok':False})
    manifest={'status':'complete','classes':CLASSES,'class_id_yolo':dict(enumerate(CLASSES)),
        'class_id_pointpillars':{i+1:name for i,name in enumerate(CLASSES)},
        'split_sha256':original['split_sha256'],'yolo_counts':counts,
        'train_augmentation_counts':{name:len(db[name]) for name in CLASSES},
        'augmentation':'Train-only existing centered point bins, absolute read-only references, no recrop; point counts from file bytes.',
        'dbinfo_sha256':sha(DEST/'kitti_dbinfos_train.pkl'),
        'config_sha256':{p.name:sha(p) for p in (DEST/'configs').glob('*.yaml')},
        'evaluation':'Per-class KITTI R40: Car IoU0.7, Pedestrian/Cyclist0.5; standard YOLO mAP separately. Holdout already explored with Car, not external blind test.',
        'company_data':'Not used for training or model selection; separate actual-scene test copy.'}
    (DEST/'experiment.json').write_text(json.dumps(manifest,ensure_ascii=False,indent=2)+'\n')
    print(json.dumps(manifest,ensure_ascii=False,indent=2))


if __name__=='__main__':main()
