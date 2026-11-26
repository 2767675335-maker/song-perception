#!/usr/bin/env python3
"""Enable explicit classification negatives on synthetic input padding."""
import hashlib
import json
from pathlib import Path
import shutil

import yaml

ROOT = Path(__file__).resolve().parents[1]


def main():
    source = ROOT/'data/processed/company_arrow_yolo_surroundings_640_v6'
    output = ROOT/'data/processed/company_arrow_yolo_padding_640_v7'
    if output.exists():
        raise SystemExit('Use a new dataset export')
    manifest = json.loads((source/'manifest.json').read_text())
    if manifest['imgsz'] != 640 or manifest['training_images'] != 23:
        raise ValueError('Unexpected pre-letterboxed dataset')
    for row in manifest['images']:
        if row['source_clip'] == manifest['held_out_clip']:
            raise ValueError('Diagnostic image entered training')
        for cx, cy, width, height in [list(map(float, line.split()[1:])) for line in (source/row['labels']).read_text().splitlines()]:
            if (cy-height/2)*640 < 140-1e-4 or (cy+height/2)*640 > 500+1e-4:
                raise ValueError('Target overlaps padding')
    shutil.copytree(source, output, ignore=shutil.ignore_patterns('*.cache'))
    manifest['parent_manifest_sha256'] = hashlib.sha256((source/'manifest.json').read_bytes()).hexdigest()
    manifest['classification_padding_content_bounds'] = [0, 140, 640, 500]
    manifest['padding_classification_rationale'] = 'Synthetic top/bottom pixels contain no real image targets. Train their classification negatives while preserving semantic masks.'
    (output/'manifest.json').write_text(json.dumps(manifest, ensure_ascii=False, indent=2)+'\n')
    (output/'data.yaml').write_text(yaml.safe_dump({'path': str(output), 'train': 'images/train',
                                                 'val': 'images/train', 'names': {0: 'Arrow'}}, sort_keys=False))
    (output/'README.md').write_text('''# 填充区检测分类负监督实验

23图20框沿用周边背景数据。原图内容位于640输入的[0,140,640,500]，上下人工填充值区域提供分类负监督。输入图像、框和语义背景mask逐字节保留。内容中的未知区域仍由原mask控制，官方正样本分配保留。

该修复针对从人工填充区产生、解码后延伸进原图的大框。白色车道虚线误检另需在真实画面中核对。本次修复沿用已有训练划分，开发诊断图仅用于检查。
''')
    for path in source.rglob('*'):
        relative = path.relative_to(source)
        if path.is_file() and path.suffix != '.cache' and relative.name not in {'manifest.json', 'README.md', 'data.yaml'}:
            if path.read_bytes() != (output/relative).read_bytes():
                raise ValueError('Training asset changed during export')
    print('Exported 23 images / 20 boxes with explicit padding-negative classification metadata')


if __name__ == '__main__':
    main()
