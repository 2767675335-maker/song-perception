#!/usr/bin/env python3
"""Generate 3-way Validation comparison table (Plan B vs U1 vs SECOND, Val-only, NO Holdout)
with explicit documentation of the 5 confounded factors between U1 and SECOND.
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
DEFAULT_UP_DIR = ROOT / 'outputs/three_class/upgrade_v2'
DEFAULT_U1_DIR = DEFAULT_UP_DIR / 'u1_pointpainting_pp012_bs2_amp_seed666'
DEFAULT_SEC_DIR = DEFAULT_UP_DIR / 'pointpainting_second_bs4_amp_seed666'
DEFAULT_OUT_MD = DEFAULT_UP_DIR / 'val_comparison_planb_u1_second.md'
DEFAULT_OUT_JSON = DEFAULT_UP_DIR / 'val_comparison_planb_u1_second.json'


def measure_u1_latency(data_root: Path, u8_root: Path, u1_dir: Path, base_yaml: Path) -> dict:
    """Measure single-frame Val 3D latency (FP32 and AMP FP16) on CUDA."""
    import torch
    from easydict import EasyDict
    for p in (ROOT / 'tools', ROOT / 'external/OpenPCDet'):
        if str(p) not in sys.path:
            sys.path.insert(0, str(p))
    from pcdet.models import build_network, load_data_to_gpu
    from pcdet.utils.common_utils import create_logger
    from train_pointpainting_u1 import CLASSES, build_u1_configs, create_u1_dataset

    logger = create_logger()
    ds_cfg, model_cfg = build_u1_configs(base_yaml, data_root)
    val_ds = create_u1_dataset(ds_cfg, data_root, u8_root, False, logger, paint_drop_prob=0.0)
    model = build_network(model_cfg=EasyDict(model_cfg), num_class=len(CLASSES), dataset=val_ds).cuda()
    ck = torch.load(str(u1_dir / 'ckpt/checkpoint_epoch_80.pth'), map_location='cuda', weights_only=False)
    model.load_state_dict(ck['model_state'], strict=True)
    model.eval()
    out = {}
    with torch.inference_mode():
        for mode, use_amp in (('fp32', False), ('amp_fp16', True)):
            times = []
            for idx in range(60):
                batch = val_ds.collate_batch([val_ds[idx]])
                torch.cuda.synchronize()
                t0 = time.perf_counter()
                load_data_to_gpu(batch)
                with torch.amp.autocast('cuda', enabled=use_amp):
                    _ = model(batch)
                torch.cuda.synchronize()
                dt = (time.perf_counter() - t0) * 1000.0
                if idx >= 10:
                    times.append(dt)
            out[mode] = {'mean_ms': round(float(np.mean(times)), 2), 'p50_ms': round(float(np.percentile(times, 50)), 2)}
    return out


def build_comparison_payload(
    u1_status: dict,
    u1_hist: list[dict],
    sec_status: dict,
    sec_hist: list[dict],
    u1_prep: dict,
    u1_lat: dict,
    sec_lat: dict,
) -> dict:
    """Assemble pure-Python 3-way Val comparison payload with 5-confounder notice."""
    u1_v = u1_status['latest']['val']
    sec_v = sec_status['latest']['val']
    u1_peak_mb = max(float(r['peak_vram_mb']) for r in u1_hist)
    sec_peak_mb = max(float(r['peak_vram_mb']) for r in sec_hist)
    u1_best_ped = max((float(r['val']['Ped_3d_mod']) for r in u1_hist if 'val' in r), default=0.0)
    sec_best_ped = max((float(r['val']['Ped_3d_mod']) for r in sec_hist if 'val' in r), default=0.0)
    disk_mb = float(u1_prep.get('total_disk_mb', 859.12))

    return {
        'scope': 'Val-ONLY (1,218 frames, KITTI Moderate AP_R40). Holdout NOT evaluated. No late fusion applied.',
        'models': {
            'plan_b_pp012_pure3d': {
                'name': '方案 B：PointPillars 0.12 m（纯 3D 基准）',
                'Val_Car_3d': 79.81, 'Val_Car_bev': 90.46,
                'Val_Ped_3d': 46.79, 'Val_Ped_3d_unified_eval': 46.68, 'Val_Ped_bev': 53.42,
                'Val_Cyc_3d': 68.59, 'Val_Cyc_bev': 70.14, 'Val_mAP_3d': 65.06,
                'train_hours': 16.43, 'batch_size': 2, 'max_lr': 0.0015,
                'paint_format': '无涂色（4 维纯点云）',
                'single_frame_3d_ms': '69.93 ms (FP32 含双 NMS)',
            },
            'u1_pointpainting_pp012': {
                'name': 'U1：PointPainting (uint8) + PointPillars 0.12 m',
                'Val_Car_3d': round(u1_v['Car_3d_mod'], 2), 'Val_Car_bev': round(u1_v['Car_bev_mod'], 2),
                'Val_Ped_3d': round(u1_v['Ped_3d_mod'], 2), 'Val_Ped_3d_peak_milestone': round(u1_best_ped, 2),
                'Val_Ped_bev': round(u1_v['Ped_bev_mod'], 2),
                'Val_Cyc_3d': round(u1_v['Cyc_3d_mod'], 2), 'Val_Cyc_bev': round(u1_v['Cyc_bev_mod'], 2),
                'Val_mAP_3d': round(u1_v['mAP_3d_mod'], 2),
                'train_hours': u1_status['elapsed_hours'], 'peak_vram_mb': round(u1_peak_mb, 1),
                'batch_size': 2, 'max_lr': 0.0015,
                'paint_format': f'COCO YOLOv8s-seg (conf=0.15) 离散 uint8 one-hot (仅 car=2)，{disk_mb:.0f} MB',
                'paint_aug': '20% 整帧涂色丢弃（无置信度微扰）',
                'single_frame_3d_ms': u1_lat,
            },
            'second_pointpainting': {
                'name': 'SECOND 版：PointPainting (float32) + SECOND (3D 稀疏卷积)',
                'Val_Car_3d': round(sec_v['Car_3d_mod'], 2), 'Val_Car_bev': round(sec_v['Car_bev_mod'], 2),
                'Val_Ped_3d': round(sec_v['Ped_3d_mod'], 2), 'Val_Ped_3d_peak_milestone': round(sec_best_ped, 2),
                'Val_Ped_bev': round(sec_v['Ped_bev_mod'], 2),
                'Val_Cyc_3d': round(sec_v['Cyc_3d_mod'], 2), 'Val_Cyc_bev': round(sec_v['Cyc_bev_mod'], 2),
                'Val_mAP_3d': round(sec_v['mAP_3d_mod'], 2),
                'train_hours': sec_status['elapsed_hours'], 'peak_vram_mb': round(sec_peak_mb, 1),
                'batch_size': 4, 'max_lr': 0.003,
                'paint_format': 'COCO YOLOv8s-seg (conf=0.15) 8 维连续 float32 置信度（含 car+bus+truck），4.6 GB',
                'paint_aug': '20% 整帧涂色丢弃 + 30% 置信度微扰 U(0.80, 1.05)',
                'single_frame_3d_ms': sec_lat,
            },
        },
        'confounder_notice': (
            'U1 与 SECOND 版在涂色格式（离散 uint8 one-hot vs 连续 float32 置信度）、'
            '汽车映射（仅 car vs car+bus+truck）、batch size（2 vs 4）、学习率（1.5e-3 vs 3e-3）、'
            '扰动增强（仅丢弃 vs 丢弃+微扰）五项上均存在差异；因此 U1 与 SECOND 版之间的精度差异'
            '不能归结为三维主干差异。唯有方案 B vs U1 为严格受控的 PointPainting 单变量消融。'
        ),
    }


def render_comparison_markdown(table_data: dict, prep_total_mb: float = 859.0) -> str:
    """Render Markdown comparison report from table_data."""
    u1 = table_data['models']['u1_pointpainting_pp012']
    sec = table_data['models']['second_pointpainting']
    u1_lat, sec_lat = u1['single_frame_3d_ms'], sec['single_frame_3d_ms']
    return f"""# 验证集三方纯 3D 对比表：方案 B vs U1 vs SECOND 版（1,218 帧，未评留出集、未接入融合）

> **评测口径**：KITTI 验证集 `1,218` 帧（按行驶序列隔离），Moderate `AP_R40`（%），全部第 80 轮权重（`seed=666`）。**留出集全程未评估**。

## 1. 核心验证集精度与效率对照

| 方案 | Car 3D / BEV | Ped 3D / BEV *(里程碑峰值)* | Cyc 3D / BEV | 三类 3D mAP | 峰值显存 | 80 轮时长 | 单帧纯 3D 推理 (FP32 / AMP) |
|---|---:|---:|---:|---:|---:|---:|---:|
| **方案 B** (`PointPillars 0.12 m` 纯 3D) | 79.81 / 90.46 | 46.79 *(统一评 46.68)* / 53.42 | 68.59 / 70.14 | 65.06 | ~2,600 MB | 16.43 h | 69.93 ms *(含双 NMS)* |
| **U1** (`PointPainting uint8 + PP 0.12 m`) | **{u1['Val_Car_3d']:.2f} / {u1['Val_Car_bev']:.2f}** | **{u1['Val_Ped_3d']:.2f}** *(峰 {u1['Val_Ped_3d_peak_milestone']:.2f})* / {u1['Val_Ped_bev']:.2f} | **{u1['Val_Cyc_3d']:.2f} / {u1['Val_Cyc_bev']:.2f}** | **{u1['Val_mAP_3d']:.2f}** | {u1['peak_vram_mb']:.0f} MB | {u1['train_hours']:.2f} h | {u1_lat['fp32']['mean_ms']:.2f} / {u1_lat['amp_fp16']['mean_ms']:.2f} ms |
| **SECOND 版** (`PointPainting f32 + SECOND`) | **{sec['Val_Car_3d']:.2f} / {sec['Val_Car_bev']:.2f}** | **{sec['Val_Ped_3d']:.2f}** *(峰 {sec['Val_Ped_3d_peak_milestone']:.2f})* / {sec['Val_Ped_bev']:.2f} | **{sec['Val_Cyc_3d']:.2f} / {sec['Val_Cyc_bev']:.2f}** | **{sec['Val_mAP_3d']:.2f}** | {sec['peak_vram_mb']:.0f} MB | {sec['train_hours']:.2f} h | {sec_lat['fp32']['mean_ms']:.2f} / {sec_lat['amp_fp16']['mean_ms']:.2f} ms |

*(注：PointPainting 版本端到端推理另含 COCO `YOLOv8s-seg` 涂色约 `32.18 ms/帧`。)*

## 2. 受控关系与混杂因素声明（重要）

| 配置维度 | 方案 B（纯 3D 基准） | U1（严格对照方案 B） | SECOND 版（非受控对照） |
|---|---|---|---|
| **涂色模型** | 无 | COCO 预训练 `YOLOv8s-seg` (`conf=0.15`) | COCO 预训练 `YOLOv8s-seg` (`conf=0.15`) |
| **涂色格式与存储** | 4 维纯点云 | 离散 `uint8` 类别号 → 内存 4 维 one-hot (`{prep_total_mb:.0f} MB`) | 8 维连续 `float32` 置信度 (`4.6 GB`) |
| **汽车类别映射** | 无 | 仅 COCO `car (2)` | COCO `car (2) + bus (5) + truck (7)` |
| **Batch size** | `2` (`AMP`) | `2` (`AMP`) | `4` (`AMP`) |
| **学习率 (OneCycle max_lr)** | `1.5e-3` | `1.5e-3` | `3.0e-3` |
| **涂色扰动增强** | 无 | `20%` 整帧涂色丢弃 | `20%` 整帧涂色丢弃 + `30%` 置信度微扰 `U(0.80, 1.05)` |

> **严谨性说明**：**方案 B vs U1** 除 PointPainting（`uint8` one-hot + `20%` 涂色丢弃）外所有超参完全一致，属于严格受控的单变量消融；**U1 与 SECOND 版**在涂色格式、汽车映射、batch size、学习率、扰动增强 5 项上均存在差异，因此 **U1 对比 SECOND 版的结果不能归结为三维主干差异**。
"""


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--u1-dir', type=Path, default=DEFAULT_U1_DIR)
    ap.add_argument('--second-dir', type=Path, default=DEFAULT_SEC_DIR)
    ap.add_argument('--u1-manifest', type=Path, default=DEFAULT_UP_DIR / 'u1_uint8_prep_manifest.json')
    ap.add_argument('--second-audit', type=Path, default=DEFAULT_UP_DIR / 'u1_cyclist_mapping_audit.json')
    ap.add_argument('--out-md', type=Path, default=DEFAULT_OUT_MD)
    ap.add_argument('--out-json', type=Path, default=DEFAULT_OUT_JSON)
    ap.add_argument('--measure-latency', action='store_true')
    ap.add_argument('--data-root', type=Path, default=ROOT / 'data/processed/kitti_three_class_seed666')
    ap.add_argument('--u8-root', type=Path, default=DEFAULT_UP_DIR / 'u1_uint8_labels')
    ap.add_argument('--base-yaml', type=Path, default=ROOT / 'configs/planb_pointpillar_012.yaml')
    return ap.parse_args(argv)


def main(argv: list[str] | None = None):
    args = parse_args(argv)
    u1_status = json.loads((args.u1_dir / 'status.json').read_text(encoding='utf-8'))
    u1_hist = json.loads((args.u1_dir / 'metrics_history.json').read_text(encoding='utf-8'))
    sec_status = json.loads((args.second_dir / 'status.json').read_text(encoding='utf-8'))
    sec_hist = json.loads((args.second_dir / 'metrics_history.json').read_text(encoding='utf-8'))
    u1_prep = json.loads(args.u1_manifest.read_text(encoding='utf-8'))
    sec_lat = json.loads(args.second_audit.read_text(encoding='utf-8'))['second_ep80_single_frame_val_latency_ms']
    if args.measure_latency:
        u1_lat = measure_u1_latency(args.data_root, args.u8_root, args.u1_dir, args.base_yaml)
    elif args.out_json.is_file():
        u1_lat = json.loads(args.out_json.read_text(encoding='utf-8'))['models']['u1_pointpainting_pp012']['single_frame_3d_ms']
    else:
        u1_lat = {'fp32': {'mean_ms': 0.0, 'p50_ms': 0.0}, 'amp_fp16': {'mean_ms': 0.0, 'p50_ms': 0.0}}

    payload = build_comparison_payload(u1_status, u1_hist, sec_status, sec_hist, u1_prep, u1_lat, sec_lat)
    args.out_json.parent.mkdir(parents=True, exist_ok=True)
    args.out_json.write_text(json.dumps(payload, ensure_ascii=False, indent=2) + '\n', encoding='utf-8')
    args.out_md.parent.mkdir(parents=True, exist_ok=True)
    args.out_md.write_text(render_comparison_markdown(payload, float(u1_prep.get('total_disk_mb', 859.0))), encoding='utf-8')
    print(f'[COMPARISON DONE] {args.out_md}', flush=True)


if __name__ == '__main__':
    main()
