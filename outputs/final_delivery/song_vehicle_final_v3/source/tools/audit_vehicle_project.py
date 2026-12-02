#!/usr/bin/env python3
"""Audit local trusted training metadata and saved predictions without CUDA."""
import argparse
import hashlib
import json
import pickle
import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def audit(root):
    run = root / 'external/OpenPCDet/output/custom_models/song_pointpillar_car/thesis_pp_car'
    data = root / 'external/OpenPCDet/data/kitti'
    checks = []
    def check(name, passed, detail):
        checks.append(dict(name=name, passed=bool(passed), detail=detail))
    # Only use metadata generated locally by this project, never untrusted pickle files.
    infos = {}
    for split in ['train', 'val']:
        with (data / f'kitti_infos_{split}.pkl').open('rb') as f:
            values = pickle.load(f)
        ids = [str(v['point_cloud']['lidar_idx']).zfill(6) for v in values]
        infos[split] = set(ids)
        text_ids = (data / 'ImageSets' / f'{split}.txt').read_text().split()
        check(f'{split}_indices', len(ids) == len(set(ids)) and len(text_ids) == len(set(text_ids)) and set(ids) == set(text_ids),
              {'info_frames': len(ids), 'split_frames': len(text_ids)})
    overlap = infos['train'] & infos['val']
    check('train_val_disjoint', not overlap, {'overlap_frames': sorted(overlap)})
    with (data / 'kitti_dbinfos_train.pkl').open('rb') as f:
        database = pickle.load(f)
    source_ids = {str(v['image_idx']).zfill(6) for entries in database.values() for v in entries}
    check('augmentation_train_only', source_ids <= infos['train'] and not source_ids & infos['val'],
          {'source_frames': len(source_ids), 'outside_train': sorted(source_ids-infos['train']),
           'val_overlap': sorted(source_ids & infos['val'])})
    evaluation = run / 'eval/epoch_80/val/val'
    predictions = evaluation / 'final_result/data'
    predicted_ids = {p.stem for p in predictions.glob('*.txt')}
    check('prediction_coverage', predicted_ids == infos['val'],
          {'files': len(predicted_ids), 'missing': sorted(infos['val']-predicted_ids),
           'unexpected': sorted(predicted_ids-infos['val'])})
    bad = []
    for p in sorted(predictions.glob('*.txt')):
        for line in p.read_text().splitlines():
            if not line.strip(): continue
            fields = line.split()
            try:
                import math
                numbers = list(map(float, fields[1:]))
                valid = (len(fields) == 16 and fields[0] == 'Car' and all(math.isfinite(x) for x in numbers)
                         and min(map(float, fields[8:11])) > 0 and 0 <= float(fields[15]) <= 1)
            except ValueError:
                valid = False
            if not valid: bad.append(p.name); break
    check('prediction_format', not bad, {'invalid_files': bad})
    log = evaluation / 'log_eval_20261115-045944.txt'
    match = re.search(r'Car AP_R40@0\.70, 0\.70, 0\.70:\s*bbox[^\n]*\nbev[^\n]*\n3d\s+AP:([\d.]+), ([\d.]+), ([\d.]+)', log.read_text())
    check('strict_car_ap_r40_present', match is not None, {'log': str(log)})
    checkpoint = run / 'ckpt/checkpoint_epoch_80.pth'
    check('checkpoint_present', checkpoint.is_file(), str(checkpoint))
    digest = hashlib.sha256(checkpoint.read_bytes()).hexdigest() if checkpoint.is_file() else None
    return {'passed': all(c['passed'] for c in checks), 'checks': checks,
            'checkpoint': str(checkpoint), 'checkpoint_sha256': digest,
            'car_3d_ap_r40_iou07': dict(zip(['Easy', 'Moderate', 'Hard'], map(float, match.groups()))) if match else None,
            'limitations': ['Random frame split; scene/sequence independence not established.',
                            'This checks saved artifacts, not a rerun of GPU inference or AP.',
                            'No per-epoch validation curve; no claim of best epoch or no overfitting.']}


def main():
    parser = argparse.ArgumentParser(description='核对当前第80轮汽车检测基线的本地数据与结果')
    parser.add_argument('--root', type=Path, default=ROOT)
    parser.add_argument('--output', type=Path, default=ROOT / 'outputs/project_audit/audit.json')
    args = parser.parse_args()
    result = audit(args.root.resolve())
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(result, ensure_ascii=False, indent=2))
    for c in result['checks']:
        print('[PASS]' if c['passed'] else '[FAIL]', c['name'], c['detail'])
    print('[report]', args.output)
    sys.exit(0 if result['passed'] else 1)


if __name__ == '__main__':
    main()
