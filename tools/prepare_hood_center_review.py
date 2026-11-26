#!/usr/bin/env python3
"""Record separate locator-only negatives, leaving semantic ignore intact."""
import hashlib
import json

import cv2

from diagnose_arrow_crops import ROOT


def main():
    root=ROOT/'data/processed/company_lane_pilot_v7'
    out=ROOT/'outputs/company_lane_test/hood_center_review_v1'
    if out.exists():raise SystemExit('Refusing overwrite')
    rows=json.loads((root/'manifest.json').read_text())['frames'];records=[];cards=[]
    out.mkdir(parents=True)
    for row in rows:
        p=root/row['folder']/'image.jpg';raw=p.read_bytes()
        im=cv2.imread(str(p));assert im.shape[:2]==(540,960)
        mask=cv2.imread(str(root/row['folder']/'arrow_instances.png'),cv2.IMREAD_UNCHANGED)
        assert not mask[510:540].any()
        name=row['folder']+'.jpg';assert cv2.imwrite(str(out/name),im[510:540])
        records.append({'frame':row['folder'],'image_sha256':hashlib.sha256(raw).hexdigest(),
                        'image_size':[960,540],'rectangles_half_open':[[0,510,960,540]],
                        'annotation_source':'assistant_visual_review_not_independently_verified',
                        'scope':'No road-arrow center on visible ego hood, windshield and wiper; center locator only.'})
        cards.append(f'<h2>{row["folder"]}</h2><img src="{name}">')
    report={'schema':'song_center_background_review_v1','records':records,'reviewed_pixels':432000,
            'semantic_lane_arrow_ignore_files_modified':False,'inference_roi_restriction':False,
            'source_access':'Song local copies only','independently_verified':False}
    (out/'review.json').write_text(json.dumps(report,ensure_ascii=False,indent=2)+'\n')
    (out/'index.html').write_text('''<!doctype html><html lang="zh-CN"><meta charset="utf-8"><title>车头中心负样本审核</title>
<style>body{max-width:1100px;margin:30px auto;font:18px sans-serif}img{max-width:100%}</style><h1>车头区域：定位器单独背景监督</h1>
<p>15帧底部510至540行，逐图为本车车头、挡风玻璃或雨刷，不含路面箭头中心。仅为中心定位器提供单独的显式负样本，不改变原有语义车道/箭头mask及ignore。推理仍看全图，不裁掉车头。</p>
<p>助手复核草案，尚未独立验收。公司源目录不操作，只读Song副本。</p>'''+''.join(cards)+'</html>')
    print(out/'review.json')


if __name__=='__main__':main()
