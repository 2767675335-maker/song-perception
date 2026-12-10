#!/usr/bin/env python3
"""Re-evaluate a U1-family PointPainting checkpoint on the 1,218-frame Validation split.

Used to separate evaluation-side differences (inference precision, painting cache)
from training-side differences when comparing U1 (Windows, 80 ep) with the Linux
painting ablation arms (40 ep). Never touches the holdout split.

Usage:
    python tools/reeval_u1_painting_ckpt.py --ckpt <path> --u8-root <cache> \
        --expansion onehot|soft --precision fp32|amp --out <json>
"""
from __future__ import annotations

import argparse
import hashlib
import json
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open('rb') as f:
        for chunk in iter(lambda: f.read(1 << 20), b''):
            h.update(chunk)
    return h.hexdigest()


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--ckpt', type=Path, required=True)
    ap.add_argument('--u8-root', type=Path, required=True)
    ap.add_argument('--expansion', choices=['onehot', 'soft'], default='onehot')
    ap.add_argument('--precision', choices=['fp32', 'amp'], default='fp32')
    ap.add_argument('--out', type=Path, required=True)
    ap.add_argument('--data-root', type=Path, default=ROOT / 'data/processed/kitti_three_class_seed666')
    ap.add_argument('--base-yaml', type=Path, default=ROOT / 'configs/planb_pointpillar_012.yaml')
    ap.add_argument('--save-dets', action='store_true', help='also write det_annos to <out>.dets.pkl')
    args = ap.parse_args()

    for p in (ROOT / 'tools', ROOT / 'external/OpenPCDet'):
        if str(p) not in sys.path:
            sys.path.insert(0, str(p))
    import torch
    from easydict import EasyDict
    from torch.utils.data import DataLoader
    from pcdet.models import build_network, load_data_to_gpu
    from pcdet.utils.common_utils import create_logger
    import train_pointpainting_u1 as u1

    if args.expansion == 'soft':
        from soft_painting_labels import attach_soft_from_u8
        u1.attach_onehot_from_u8 = attach_soft_from_u8

    logger = create_logger()
    ds_cfg, model_cfg = u1.build_u1_configs(args.base_yaml, args.data_root)
    val_ds = u1.create_u1_dataset(ds_cfg, args.data_root, args.u8_root, False, logger, 0.0)
    assert len(val_ds) == 1218, len(val_ds)
    loader = DataLoader(val_ds, batch_size=2, num_workers=2, shuffle=False, collate_fn=val_ds.collate_batch)
    model = build_network(model_cfg=EasyDict(model_cfg), num_class=len(u1.CLASSES), dataset=val_ds).cuda()
    ck = torch.load(str(args.ckpt), map_location='cuda', weights_only=False)
    model.load_state_dict(ck['model_state'], strict=True)
    model.eval()

    t0 = time.time()
    det_annos = []
    with torch.inference_mode():
        for batch in loader:
            load_data_to_gpu(batch)
            with torch.amp.autocast('cuda', enabled=args.precision == 'amp'):
                pred_dicts, _ = model(batch)
            det_annos.extend(val_ds.generate_prediction_dicts(batch, pred_dicts, u1.CLASSES))
    result_str, rd = val_ds.evaluation(det_annos, u1.CLASSES, eval_metric='kitti')
    keys = {f'{c}_{m}_{d}': f'{c}_{m}/{d}_R40' for c in ('Car', 'Pedestrian', 'Cyclist')
            for m in ('3d', 'bev') for d in ('easy', 'moderate', 'hard')}
    out = {
        'schema': 'song_u1_ckpt_reeval_v1', 'split': 'val', 'frames': len(val_ds),
        'ckpt': str(args.ckpt.resolve().relative_to(ROOT)), 'ckpt_sha256': sha256(args.ckpt),
        'ckpt_epoch': int(ck.get('epoch', -1)),
        'u8_root': str(args.u8_root.resolve().relative_to(ROOT)), 'expansion': args.expansion,
        'precision': args.precision, 'metric': 'KITTI AP_R40 (%)',
        'ap_r40': {k: round(float(rd[v]), 4) for k, v in keys.items() if v in rd},
        'num_dets': int(sum(len(a['name']) for a in det_annos)),
        'num_ped_dets': int(sum(int((a['name'] == 'Pedestrian').sum()) for a in det_annos)),
        'elapsed_s': round(time.time() - t0, 1),
    }
    m = out['ap_r40']
    out['mAP_3d_moderate'] = round((m['Car_3d_moderate'] + m['Pedestrian_3d_moderate'] + m['Cyclist_3d_moderate']) / 3, 4)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(out, ensure_ascii=False, indent=2) + '\n', encoding='utf-8')
    if args.save_dets:
        import pickle
        with args.out.with_suffix('.dets.pkl').open('wb') as f:
            pickle.dump(det_annos, f)
    args.out.with_suffix('.txt').write_text(result_str, encoding='utf-8')
    print(json.dumps({k: out[k] for k in ('ckpt', 'precision', 'mAP_3d_moderate')}, ensure_ascii=False),
          'Ped3d_mod', m['Pedestrian_3d_moderate'], flush=True)


if __name__ == '__main__':
    main()
