#!/usr/bin/env python3
"""Audit KITTI object split against official raw-drive mapping; no dataset changes."""
import argparse
import bisect
import csv
import hashlib
import json
from pathlib import Path
import re

ROOT = Path(__file__).resolve().parents[1]


def load_mapping(folder):
    rows = [line.split() for line in (folder / 'train_mapping.txt').read_text().splitlines() if line.strip()]
    order = [int(value) for value in re.split(r'[,\s]+', (folder / 'train_rand.txt').read_text().strip()) if value]
    if len(rows) != 7481 or sorted(order) != list(range(1, 7482)):
        raise ValueError('需要完整7481行映射及1-based排列，不能直接按行号关联检测帧')
    mapping = {}
    for index, raw_index in enumerate(order):
        row = rows[raw_index - 1]
        if len(row) != 3 or not row[1].startswith(row[0] + '_drive_') or not row[2].isdigit():
            raise ValueError('原始序列映射格式无效')
        mapping[f'{index:06d}'] = {'date': row[0], 'drive': row[1], 'raw_frame': int(row[2])}
    # Published devkit example independently catches reversed/off-by-one mapping.
    if mapping['000000'] != {'date': '2011_09_28', 'drive': '2011_09_28_drive_0106_sync', 'raw_frame': 48}:
        raise ValueError('与开发包README的000000映射示例不符')
    if len({(r['drive'], r['raw_frame']) for r in mapping.values()}) != len(mapping):
        raise ValueError('原始序列帧映射重复')
    return mapping


def audit(mapping, train, val):
    if (len(set(train)) != len(train) or len(set(val)) != len(val)
            or set(train) & set(val) or set(train) | set(val) != set(mapping)):
        raise ValueError('现有划分必须无重复、无交叉并完整覆盖7481帧')
    grouped = {}
    for split, ids in [('train', train), ('val', val)]:
        for sample in ids:
            row = mapping[sample]
            grouped.setdefault(row['drive'], {'train': [], 'val': []})[split].append(row['raw_frame'])
    shared = sorted(drive for drive, counts in grouped.items() if counts['train'] and counts['val'])
    gaps = []
    for drive in grouped.values():
        ordered = sorted(drive['train'])
        for frame in drive['val']:
            position = bisect.bisect_left(ordered, frame)
            near = ordered[max(0, position - 1):position + 1]
            gaps.append(min(abs(frame - value) for value in near) if near else None)
    import statistics
    finite = [value for value in gaps if value is not None]
    return {'train_frames': len(train), 'val_frames': len(val), 'total_drives': len(grouped),
            'train_drives': sum(bool(r['train']) for r in grouped.values()),
            'val_drives': sum(bool(r['val']) for r in grouped.values()),
            'shared_drives': shared,
            'val_frames_in_shared_drives': len(finite),
            'val_frames_in_unseen_drives': len(gaps) - len(finite),
            'nearest_train_raw_frame_gap_median': statistics.median(finite) if finite else None,
            'val_frames_near_train': {str(limit): sum(g is not None and g <= limit for g in gaps) for limit in [1, 5, 10, 30]},
            'drives': [{'drive': drive, 'train': len(counts['train']), 'val': len(counts['val'])} for drive, counts in sorted(grouped.items())]}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--mapping', type=Path, default=Path('/home/sti/下载/kitti/training/devkit_object/mapping'))
    parser.add_argument('--split', type=Path, default=ROOT / 'data/processed/kitti_format/ImageSets')
    parser.add_argument('--output', type=Path, default=ROOT / 'outputs/sequence_audit/current_split')
    args = parser.parse_args()
    if args.output.exists():
        parser.error('不覆盖已有审计目录，请指定新 --output')
    mapping = load_mapping(args.mapping)
    splits = {name: (args.split / f'{name}.txt').read_text().split() for name in ['train', 'val']}
    report = audit(mapping, **splits)
    sources = [args.mapping / name for name in ['train_mapping.txt', 'train_rand.txt']]
    sources += [args.split / f'{name}.txt' for name in splits]
    report.update(status='complete', mapping_protocol='object ID i -> train_rand[i] (1-based) -> train_mapping[index-1]; checked against devkit README example',
                  source_sha256={str(p.resolve()): hashlib.sha256(p.read_bytes()).hexdigest() for p in sources},
                  note='Same raw drive is sequence overlap, not duplicate frame IDs. Raw-frame gap is index distance, not measured time or proof of scene identity. No model was retrained or re-evaluated.')
    args.output.mkdir(parents=True)
    (args.output / 'report.json').write_text(json.dumps(report, ensure_ascii=False, indent=2))
    train_ids = set(splits['train'])
    with (args.output / 'frame_mapping.csv').open('w', newline='') as stream:
        writer = csv.DictWriter(stream, fieldnames=['object_id', 'split', 'date', 'drive', 'raw_frame'])
        writer.writeheader()
        for sample, row in sorted(mapping.items()):
            writer.writerow({'object_id': sample, 'split': 'train' if sample in train_ids else 'val', **row})
    lines = ['# KITTI 原始采集序列划分审计', '',
             f"训练{report['train_frames']}帧、验证{report['val_frames']}帧；共{report['total_drives']}条原始drive。",
             f"训练覆盖{report['train_drives']}条，验证覆盖{report['val_drives']}条，共享{len(report['shared_drives'])}条。",
             f"验证集中{report['val_frames_in_shared_drives']}帧来自训练集已有drive，{report['val_frames_in_unseen_drives']}帧来自未见drive。", '',
             '| 与同drive最近训练帧的原始帧号差 | 验证帧数 |', '| --- | ---: |']
    lines += [f'| ≤{limit} | {count} |' for limit, count in report['val_frames_near_train'].items()]
    lines += ['', f"同drive最近训练帧的原始帧号差中位数：{report['nearest_train_raw_frame_gap_median']}。不是实测时间间隔。", '',
              '映射使用本地官方KITTI开发包train_rand（1-based）和train_mapping，已核对README的000000示例；CSV保留逐帧关联，JSON保留来源SHA256。', '',
              '当前帧ID无交叉并不等于序列独立。共享drive说明序列隔离不成立；不会自动使已有AP计算无效，但限制其作为未见场景泛化证据的力度。不能据此量化AP高估多少。', '',
              '若做序列隔离实验，需要先固定新分组划分和选择规则，重新生成训练专用增强数据库，再从初始权重训练两套模型。旧模型已经训练过这些drive，不能直接重分后声称独立测试。此次未更改数据、划分、权重或成绩。']
    (args.output / 'report.md').write_text('\n'.join(lines) + '\n')
    print('\n'.join(lines[:6]))
    print('[report]', args.output / 'report.md')


if __name__ == '__main__':
    main()
