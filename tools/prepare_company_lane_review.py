#!/usr/bin/env python3
"""Copy only previously previewed images into a self-contained local review page."""
import hashlib
import json
from pathlib import Path
import argparse

ROOT = Path(__file__).resolve().parents[1]
SOURCE = Path('/media/robosense/geely_data_0/0826_EM4_EMX/2026-08-26-17-24-44')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--execute', action='store_true')
    a = parser.parse_args()
    source = SOURCE.resolve()
    preview = ROOT/'outputs/company_lane_test/direction_preview'
    out = (ROOT/'outputs/company_lane_test/manual_review').resolve()
    if source == out or source in out.parents or ROOT.resolve() not in out.parents:
        raise SystemExit('Unsafe output path')
    if out.exists():
        raise SystemExit('Refusing overwrite')
    manifest = json.loads((preview/'manifest.json').read_text())
    print('[plan] copy 13 previewed image files into Song; generate offline review page')
    if not a.execute:
        return
    (out/'images').mkdir(parents=True)
    frames = []
    for row in manifest['frames']:
        record = json.loads((preview/(row['frame']+'.json')).read_text())
        path = (source/record['camera_path']).resolve()
        if source not in path.parents:
            raise ValueError('Image outside source')
        raw = path.read_bytes()
        assert hashlib.sha256(raw).hexdigest() == record['camera_sha256']
        image = 'images/'+row['frame']+path.suffix
        (out/image).write_bytes(raw)
        arrows = [dict(a, review_status='pending') for a in record['arrow_instances']]
        frames.append({k:record[k] for k in ('frame','image_size','source_frame_sha256','camera_sha256')} |
                      {'image':image,'arrows':arrows,'manual':[]})
        assert hashlib.sha256(path.read_bytes()).hexdigest() == record['camera_sha256']
    data = {'schema':'song_company_lane_review_seed_v1','direction_order':['straight','left','right','u_turn'], 'frames':frames}
    (out/'review_data.js').write_text('window.REVIEW_DATA = '+json.dumps(data,ensure_ascii=False)+';\n')
    (out/'seed.json').write_text(json.dumps(data,ensure_ascii=False,indent=2)+'\n')
    (out/'index.html').write_bytes((ROOT/'tools/company_lane_review.html').read_bytes())
    (out/'README.md').write_text('''# 小样本标签复核工具

打开index.html，无需服务器；使用Song内13张原图副本。原始公司目录不修改。

箭头初始全部待复核，可拖动顶点、更改方向、确认或排除。支持手画车道折线与ignore多边形；点击完成绘制保存对象，关闭前导出JSON。标签只保存在页面内存与导出文件，不会自动写回项目或源目录。

未确认箭头不导出为已复核标签。未标注像素始终ignore；导出不是完整分割训练集。车道折线的绘制代表可见几何中心线，不是涂装像素mask。图像预处理/投影仍待核实；工具不自动更改相机内参或伪造正确标签。全量数据与掉头样本尚未准备完成。
''')
    print('[output]',out/'index.html')


if __name__ == '__main__':
    main()
