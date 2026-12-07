#!/usr/bin/env python3
"""Compare fresh LiDAR JSON boxes with trusted saved KITTI evaluation results."""
import argparse
import json
import pickle
from pathlib import Path
import sys
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from src.utils.detection_defaults import POINTPILLARS_VAL


def compare(objects, reference, threshold, box_tol=.02, score_tol=.002):
    mask = reference['score'] >= threshold
    boxes = reference['boxes_lidar'][mask]
    scores = reference['score'][mask]
    if len(objects) != len(boxes):
        return False, f'框数不一致: new={len(objects)}, reference={len(boxes)}'
    if not len(boxes):
        return True, '两者均无达到阈值的框'
    new = np.array([o['box_lidar'] for o in objects])
    ns = np.array([o['score'] for o in objects])
    if new.shape != boxes.shape or not np.isfinite(new).all() or not np.isfinite(ns).all():
        return False, '新预测形状错误或存在非有限数值'
    diff = np.abs(new[:, None, :] - boxes[None, :, :])
    diff[:, :, 6] = np.abs((new[:, None, 6]-boxes[None, :, 6]+np.pi) % (2*np.pi)-np.pi)
    edges = ((diff.max(axis=2) <= box_tol) & (np.abs(ns[:, None]-scores[None, :]) <= score_tol))
    edges &= np.asarray([obj['class'] for obj in objects])[:, None] == reference['name'][mask][None, :]
    # Bipartite matching handles reordered outputs without assuming score order.
    matched = {}
    def assign(i, seen):
        for j in np.flatnonzero(edges[i]):
            j = int(j)
            if j in seen: continue
            seen.add(j)
            if j not in matched or assign(matched[j], seen):
                matched[j] = i
                return True
        return False
    passed = all(assign(i, set()) for i in range(len(objects)))
    return passed, f'匹配 {len(matched)}/{len(objects)}；框容差{box_tol}（米/弧度），分数容差{score_tol}'


def main():
    parser = argparse.ArgumentParser(description='新推理与第80轮已保存结果逐帧比较（不重算AP）')
    parser.add_argument('--predictions', type=Path, required=True)
    parser.add_argument('--reference', type=Path, default=POINTPILLARS_VAL)
    args = parser.parse_args()
    manifest = json.loads((args.predictions / 'manifest.json').read_text())
    if manifest['status'] != 'complete' or not manifest['camera_fov_filter_applied']:
        parser.error('需要完成且执行了相机视野裁剪的推理结果')
    with args.reference.open('rb') as f:
        reference = {str(r['frame_id']): r for r in pickle.load(f)}
    rows = []
    for frame in manifest['frames']:
        sample = frame['frame_id']
        result = json.loads((args.predictions / frame['file']).read_text())
        if sample not in reference:
            passed, message = False, '不在验证集参考结果中'
        else:
            passed, message = compare(result['objects'], reference[sample], manifest['score_threshold'])
        rows.append({'frame_id': sample, 'passed': passed, 'detail': message,
                     'forward_seconds': result['forward_seconds'],
                     'peak_torch_allocated_mib': result.get('peak_torch_allocated_mib')})
        print('[PASS]' if passed else '[FAIL]', sample, message)
    complete = bool(rows) and all(r['passed'] for r in rows)
    report = {'passed': complete, 'reference': str(args.reference.resolve()), 'frames': rows,
              'note': '验证当前样本的推理一致性，不代表独立泛化测试；计时含首帧冷启动。'}
    target = args.predictions / 'verification.json'
    target.write_text(json.dumps(report, ensure_ascii=False, indent=2))
    print('[report]', target)
    raise SystemExit(0 if complete else 1)


if __name__ == '__main__': main()
