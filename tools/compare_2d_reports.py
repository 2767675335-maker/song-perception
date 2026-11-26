#!/usr/bin/env python3
"""只比较同一验证集、GT索引、协议和分数下限的统一二维结果。"""
import argparse
import json
from pathlib import Path


def compare(reports):
    if len(reports)<2:raise ValueError('至少需要两份报告')
    keys=['metric','frames','score_floor','split_sha256','gt_infos_sha256','evaluator_sha256']
    for report in reports:
        if report.get('reference_check',{}).get('passed') is False:
            raise ValueError('报告未通过其参考日志核对，停止比较')
        if any(report.get(k)!=reports[0].get(k) for k in keys):
            raise ValueError('评价条件不同，不能合并比较')
    return reports


if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('reports',type=Path,nargs='+')
    parser.add_argument('--output',type=Path,required=True)
    args=parser.parse_args()
    if args.output.exists():parser.error('不覆盖已有报告')
    reports=compare([json.loads(p.read_text()) for p in args.reports])
    rows=['# 统一KITTI二维检测对比','','Car / 二维IoU=0.7 / AP_R40，单位%。','',
          '| 模型 | Easy | Moderate | Hard |','| --- | --- | --- | --- |']
    for r in reports:
        a=r['ap_percent'];name=r['model'].replace('|','/').replace('\n',' ')
        rows.append(f'| {name} | {a["Easy"]:.4f} | {a["Moderate"]:.4f} | {a["Hard"]:.4f} |')
    rows+=['','已核对同一GT、帧划分、评价代码与分数下限；不意味着训练初始化、框定义或传感器信息完全等价。',
           '', '该表不是3D检测性能比较，也不是独立场景测试。']
    args.output.parent.mkdir(parents=True,exist_ok=True)
    args.output.write_text('\n'.join(rows));print(args.output)
