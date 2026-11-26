#!/usr/bin/env python3
"""核对同机同帧测速条件，生成总耗时与显存对照表。"""
import argparse
import json
from pathlib import Path


def validate(reports):
    if len(reports)!=2 or {r['model'] for r in reports}!={'yolo','pointpillars'}:
        raise ValueError('需要YOLO与PointPillars各一份报告')
    keys=['gpu','torch','cuda','sample_ids','split_sha256','warmup','repeats','batch','precision',
          'torch_cpu_threads','cudnn_benchmark','tf32','score_threshold','timing']
    for report in reports:
        if report['status']!='complete':raise ValueError('测速未完成')
        if any(report[k]!=reports[0][k] for k in keys):raise ValueError('测速条件不一致')
        expected=len(report['sample_ids'])*report['repeats']
        if report['summary']['measurements']!=expected:raise ValueError('测速记录数量异常')
    return reports


if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('reports',type=Path,nargs=2)
    parser.add_argument('--output',type=Path,required=True)
    args=parser.parse_args()
    if args.output.exists():parser.error('不覆盖已有比较')
    reports=validate([json.loads(p.read_text()) for p in args.reports])
    lines=['# 同机单帧检测测速对比','','预热后、同一验证帧、FP32、batch1，比较实际实现的串行完整处理路径。','',
        '| 模型 | 总耗时均值ms | 中位数ms | P95 ms | 串行FPS | PyTorch峰值已分配MiB |',
        '| --- | --- | --- | --- | --- | --- |']
    for r in reports:
        s=r['summary'];t=s['pipeline_seconds']
        lines.append(f'| {r["model"]} | {t["mean_ms"]:.3f} | {t["median_ms"]:.3f} | {t["p95_ms"]:.3f} | {s["serial_pipeline_fps"]:.2f} | {s["peak_allocated_mib"]:.1f} |')
    lines+=['',f'显卡：{reports[0]["gpu"]}；预热{reports[0]["warmup"]}次，每个模型测{reports[0]["summary"]["measurements"]}次。',
        '', '总耗时含输入读取、预处理、传GPU、网络、NMS及结果转CPU对象；不含输出写盘、绘图、传感器采集及模型加载。缓存未清空。',
        '', 'PointPillars读取相机图像用于FOV裁剪；YOLO固定640×640 letterbox。两条路径的数据与计算量不同。',
        '', 'PointPillars compute含NMS，YOLO compute不含NMS，不能将内部compute阶段作为相同边界直接比较。显存仅为PyTorch已分配量，不是整卡占用。',
        '', '该结果只描述当前硬件和代码路径，不代表框架最佳性能、实时驾驶系统时延或检测精度。']
    args.output.parent.mkdir(parents=True,exist_ok=True)
    args.output.write_text('\n'.join(lines));print(args.output)
