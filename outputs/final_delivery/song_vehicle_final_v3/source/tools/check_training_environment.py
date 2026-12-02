#!/usr/bin/env python3
"""Fail early on missing training dependencies or incompatible CUDA extensions."""
from __future__ import annotations
import importlib
import json
import platform
import sys
from pathlib import Path
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'external/OpenPCDet'))


def main():
    report = {'python': sys.version, 'platform': platform.platform(), 'errors': []}
    for name in ['numpy', 'yaml', 'numba', 'SharedArray', 'easydict', 'tensorboardX', 'spconv',
                 'torch', 'torchvision', 'pcdet.ops.iou3d_nms.iou3d_nms_cuda',
                 'pcdet.ops.roiaware_pool3d.roiaware_pool3d_cuda',
                 'pcdet.ops.roipoint_pool3d.roipoint_pool3d_cuda',
                 'pcdet.ops.pointnet2.pointnet2_stack.pointnet2_stack_cuda',
                 'pcdet.ops.pointnet2.pointnet2_batch.pointnet2_batch_cuda',
                 'pcdet.ops.bev_pool.bev_pool_ext', 'pcdet.ops.ingroup_inds.ingroup_inds_cuda',
                 'pcdet.models', 'pcdet.datasets']:
        try:
            module = importlib.import_module(name)
            report[name] = getattr(module, '__version__', 'import OK')
        except Exception as exc:
            report['errors'].append(f'{name}: {type(exc).__name__}: {exc}')
    try:
        import torch
        report['cuda_build'] = torch.version.cuda
        if not torch.cuda.is_available():
            raise RuntimeError('torch.cuda.is_available() = False')
        report['gpu'] = torch.cuda.get_device_name(0)
        report['vram_GiB'] = round(torch.cuda.get_device_properties(0).total_memory / 2**30, 2)
        from pcdet.ops.iou3d_nms.iou3d_nms_utils import boxes_iou3d_gpu
        box = torch.tensor([[0., 0., 0., 4., 2., 2., 0.]], device='cuda')
        result = boxes_iou3d_gpu(box, box)
        assert torch.allclose(result, torch.ones_like(result), atol=1e-4)
        report['cuda_extension_execution'] = 'IoU kernel OK'
    except Exception as exc:
        report['errors'].append(f'GPU execution: {type(exc).__name__}: {exc}')
    destination = ROOT / 'outputs/environment-check.json'
    destination.parent.mkdir(parents=True, exist_ok=True)
    destination.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding='utf-8')
    print(json.dumps(report, ensure_ascii=False, indent=2))
    raise SystemExit(1 if report['errors'] else 0)


if __name__ == '__main__':
    main()
