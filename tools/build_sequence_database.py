#!/usr/bin/env python3
"""Build only the new train augmentation database; never run training."""
import argparse
import hashlib
import json
from pathlib import Path
import pickle
import sys

ROOT = Path(__file__).resolve().parents[1]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--data', type=Path, default=ROOT / 'data/processed/kitti_sequence_seed666')
    parser.add_argument('--execute', action='store_true')
    args = parser.parse_args()
    data = args.data.resolve()
    record = json.loads((data / 'experiment.json').read_text())
    for split, expected in record['split_sha256'].items():
        if hashlib.sha256((data / 'ImageSets' / f'{split}.txt').read_bytes()).hexdigest() != expected:
            parser.error('划分与冻结计划不一致')
    if (data / 'gt_database').exists() or (data / 'kitti_dbinfos_train.pkl').exists():
        parser.error('数据库目录已存在，不覆盖；如上次中断请先检查该目录')
    print('[plan] create new train-only gt_database:', data)
    if not args.execute:
        print('[dry-run] 未创建增强数据库，未启动训练')
        return
    sys.path.insert(0, str(ROOT / 'external/OpenPCDet'))
    import yaml
    from easydict import EasyDict
    from pcdet.datasets.kitti.kitti_dataset import KittiDataset
    cfg = EasyDict(yaml.safe_load((data / 'configs/sequence_dataset.yaml').read_text()))
    dataset = KittiDataset(dataset_cfg=cfg, class_names=['Car'], root_path=data, training=False)
    dataset.set_split('train')
    dataset.create_groundtruth_database(data / 'kitti_infos_train.pkl', used_classes=['Car'], split='train')
    database = pickle.loads((data / 'kitti_dbinfos_train.pkl').read_bytes())
    train = set((data / 'ImageSets/train.txt').read_text().split())
    entries = [item for items in database.values() for item in items]
    if not entries or any(str(item['image_idx']) not in train or not (data / item['path']).is_file() for item in entries):
        raise ValueError('增强数据库来源或文件检查失败')
    record.update(status='database_ready', augmentation={'entries': len(entries), 'train_only': True,
                  'dbinfo_sha256': hashlib.sha256((data / 'kitti_dbinfos_train.pkl').read_bytes()).hexdigest()})
    (data / 'experiment.json').write_text(json.dumps(record, ensure_ascii=False, indent=2))
    print('[PASS] 新增强数据库仅来自新train；未启动训练')


if __name__ == '__main__':
    main()
