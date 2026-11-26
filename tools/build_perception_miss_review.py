#!/usr/bin/env python3
"""Render representative residual KITTI misses from a completed audit."""
import argparse
import html
import json
from pathlib import Path
from tempfile import TemporaryDirectory

import cv2
import numpy as np

from build_perception_demo import DATA, REPORTS, save_image


CLASSES = {'Car': '汽车', 'Pedestrian': '行人', 'Cyclist': '骑行者'}
REASONS = {'qualified_but_filtered': '现有候选达到三维 IoU 门槛，但被筛选挡掉',
           'partial_overlap': '现有候选部分重叠，三维 IoU 未达标',
           'no_close_eligible_candidate': '未找到接近标注的可评估候选',
           'qualified_but_unassigned': '达标候选未分配给这个目标'}


def render(case):
    image = cv2.imread(str(DATA/'training/image_2'/f"{case['frame']}.png"))
    if image is None:
        raise OSError(f"Could not read KITTI frame {case['frame']}")
    raw = image.copy()
    for field, color in (('label_box', (100, 240, 105)), ('candidate_box', (0, 165, 255))):
        box = case[field]
        if box is not None:
            x1, y1, x2, y2 = np.rint(box).astype(int)
            cv2.rectangle(image, (x1, y1), (x2, y2), color, 2, cv2.LINE_AA)
    return raw, image


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--audit', type=Path, required=True)
    parser.add_argument('--output', type=Path, default=REPORTS/'perception_miss_review')
    args = parser.parse_args()
    output = args.output.resolve()
    if output.parent != REPORTS or output.exists():
        parser.error('Use a new child directory of the report root')
    report = json.loads(args.audit.read_text())
    cards = []
    with TemporaryDirectory(dir=REPORTS) as folder:
        stage = Path(folder)/'report'
        stage.mkdir()
        table = ''.join(
            f'<tr><th scope="row">{title}</th><td>{report["counts"][name]["FN"]}</td>'
            + ''.join(f'<td>{report["miss_reasons"][name].get(reason, 0)}</td>' for reason in REASONS)
            + '</tr>'
            for name, title in CLASSES.items())
        for name, title in CLASSES.items():
            for reason, message in REASONS.items():
                group = [case for case in report['cases'] if case['class'] == name and case['reason'] == reason]
                if not group:
                    continue
                # Show the middle-depth example within each class and reason.
                case = sorted(group, key=lambda row: (row['depth_m'], row['frame'], row['target_index']))[len(group)//2]
                stem = f"{case['frame']}-{name}-{case['target_index']}"
                raw, overlay = render(case)
                save_image(stage/f'{stem}-original.jpg', raw)
                save_image(stage/f'{stem}.jpg', overlay)
                cards.append(f'<section><h2>{title} · {html.escape(case["frame"])}</h2><p>{message}。'
                             f'相机深度 {case["depth_m"]:.1f} 米，最佳三维 IoU {case["best_saved_3d_iou"]:.2f}。</p>'
                             '<div class="pair">'
                             f'<figure><figcaption>原图</figcaption><img src="{stem}-original.jpg" alt="KITTI 原图" loading="lazy"></figure>'
                             f'<figure><figcaption>标注与候选框投影</figcaption><img src="{stem}.jpg" alt="框位置对照" loading="lazy"></figure>'
                             '</div></section>')
        heading = """<!doctype html><html lang="zh-CN"><meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1"><title>三维漏检复核</title>
<style>
*{box-sizing:border-box}body{margin:auto;max-width:1400px;padding:32px 24px;background:#0a111b;color:#eff5ff;font:16px/1.6 Inter,"Noto Sans CJK SC",system-ui,sans-serif}
a{color:#79d9fc}h1{margin:14px 0}h2{font-size:19px;margin:0}p{color:#b9c9da}section{margin-top:18px;background:#101c2b;border:1px solid #2a3e55;padding:16px;border-radius:10px}
.scroll{overflow:auto}table{border-collapse:collapse;width:100%;background:#101c2b}td,th{padding:9px 12px;border-bottom:1px solid #2a3e55;text-align:left;white-space:nowrap}
.pair{display:grid;grid-template-columns:1fr 1fr;gap:14px}figure{margin:0}img{width:100%;height:auto;display:block;margin-top:5px;border-radius:5px}.truth{color:#69f064}.candidate{color:#ffa500}
@media(max-width:820px){.pair{grid-template-columns:1fr}}
</style>
<a href="../perception_demo/index.html">返回感知演示</a><h1>三维漏检复核</h1>"""
        page = heading + f'<p>综合筛选 · {report["frames"]} 帧 KITTI 留出集 · Moderate</p>'
        page += ('<div class="scroll"><table><thead><tr><th>类别</th><th>漏检合计</th>'
                 '<th>达标但被筛掉</th><th>部分重叠</th><th>缺少接近候选</th><th>达标但未分配</th>'
                 '</tr></thead><tbody>'+table+'</tbody></table></div>')
        page += ('<p><span class="truth">绿框为标注</span>，<span class="candidate">橙框为最佳可评估候选的相机投影</span>。'
                 '分组依据三维 IoU。每组选一个相机深度居中的样例。</p>')
        (stage/'index.html').write_text(page+''.join(cards)+'</html>', encoding='utf-8')
        stage.rename(output)
    print(output)


if __name__ == '__main__':
    main()
