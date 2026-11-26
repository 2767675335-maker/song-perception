#!/usr/bin/env python3
"""Prepare (never launch) a separate single-change center-loss experiment."""
import copy
import hashlib
import json
from pathlib import Path
import shlex
import yaml

ROOT = Path(__file__).resolve().parents[1]


def build_variant(baseline):
    variant = copy.deepcopy(baseline)
    weights = variant['MODEL']['DENSE_HEAD']['LOSS_CONFIG']['LOSS_WEIGHTS']['code_weights']
    if weights != [1.0]*7:
        raise ValueError('预期原始7项编码权重均为1，拒绝叠加未知改动')
    variant['MODEL']['DENSE_HEAD']['LOSS_CONFIG']['LOSS_WEIGHTS']['code_weights'] = [1.5,1.5,1.5,1.,1.,1.,1.]
    return variant


def main():
    framework = ROOT/'external/OpenPCDet'
    baseline = framework/'output/custom_models/song_pointpillar_car/thesis_pp_car/song_pointpillar_car.yaml'
    target = framework/'tools/cfgs/custom_models/song_pointpillar_center15.yaml'
    output = framework/'output/custom_models/song_pointpillar_center15/center15_seed666'
    if target.exists() or output.exists():
        raise SystemExit('独立配置或实验目录已存在，保留原文件，不覆盖。')
    cfg = yaml.safe_load(baseline.read_text())
    variant = build_variant(cfg)
    target.write_text(yaml.safe_dump(variant,sort_keys=False))
    command = ['python', 'train.py',
        '--cfg_file', 'cfgs/custom_models/song_pointpillar_center15.yaml',
        '--extra_tag', 'center15_seed666', '--batch_size','1','--workers','0','--epochs','80',
        '--fix_random_seed','--ckpt_save_interval','5','--wo_gpu_stat']
    # This is a reviewable plan, not an automatically scheduled training job.
    manifest = {'status':'prepared_not_started','baseline_config':str(baseline),
        'baseline_config_sha256':hashlib.sha256(baseline.read_bytes()).hexdigest(),
        'variant_config':str(target),'output':str(output),'working_directory':str(framework/'tools'),
        'change':'box residual x/y/z code weights 1 -> 1.5; all other config fields unchanged',
        'initialization':'from scratch, no checkpoint resume', 'environment':'activate song before running the command',
        'train_command':shlex.join(command),
        'limitations':'Hypothesis only, no expected improvement guaranteed. Loss targets are encoded normalized residuals. Same random frame split; not independent test. About 35h baseline runtime, variant not timed.'}
    directory = ROOT/'outputs/experiment_plans';directory.mkdir(exist_ok=True,parents=True)
    for split in ['train','val']:
        path=ROOT/'data/processed/kitti_format/ImageSets'/f'{split}.txt'
        manifest[f'{split}_split_sha256']=hashlib.sha256(path.read_bytes()).hexdigest()
    (directory/'center15.json').write_text(json.dumps(manifest,ensure_ascii=False,indent=2))
    print(json.dumps(manifest,ensure_ascii=False,indent=2))


if __name__=='__main__':main()
