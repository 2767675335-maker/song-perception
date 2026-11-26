#!/usr/bin/env python3
"""Create one sparse image-coordinate draft from an existing Song image copy."""
import hashlib
import json
from pathlib import Path

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[1]


def main():
    source = ROOT / 'outputs/company_lane_test/uturn_sample_selection'
    out = ROOT / 'outputs/company_lane_test/uturn_review_v1'
    name = '2026-08-26-16-44-44_frame_001595.jpeg'
    metadata = next(r for r in json.loads((source / 'samples.json').read_text()) if r['image'] == name)
    raw = (source / name).read_bytes()
    digest = hashlib.sha256(raw).hexdigest()
    assert digest == metadata['source_image_sha256'], 'Copy differs from recorded source hash'
    im = cv2.imdecode(np.frombuffer(raw, np.uint8), cv2.IMREAD_COLOR)
    h, w = im.shape[:2]
    # Vertices traced visually on the 3x detail crop, origin (880, 680).
    detail = np.array([(340,49),(520,135),(465,140),(632,368),(535,375),
                       (434,198),(380,194),(291,196),(244,209),(241,235),
                       (324,231),(262,397),(90,242),(157,236),(158,214),
                       (169,201),(191,193),(229,185),(290,180),(415,179),
                       (395,145),(325,145)], dtype=np.float64)
    points = detail / 3 + [880, 680]
    assert np.isfinite(points).all()
    assert ((points >= 0) & (points < [w, h])).all()
    # Check non-neighbouring edges for proper intersections.
    def cross(a, b, c):
        v, u = b-a, c-a
        return v[0]*u[1]-v[1]*u[0]
    n = len(points)
    for i in range(n):
        for j in range(i+1, n):
            if j == i+1 or (i == 0 and j == n-1):
                continue
            a,b,c,d = points[i],points[(i+1)%n],points[j],points[(j+1)%n]
            assert not (cross(a,b,c)*cross(a,b,d)<0 and cross(c,d,a)*cross(c,d,b)<0), 'Crossing contour'
    poly = np.rint(points).astype(np.int32)
    area = float(abs(cv2.contourArea(points.astype(np.float32))))
    assert area > 100 and points[:,1].max() < 830
    mask = np.full((h,w), 255, np.uint8)
    cv2.fillPoly(mask, [poly], 1)
    out.mkdir(parents=True, exist_ok=True)
    (out / name).write_bytes(raw)
    assert cv2.imwrite(str(out / 'arrow_region.png'), mask)
    overlay = im.copy()
    cv2.polylines(overlay, [poly], True, (20,255,20), 2, cv2.LINE_AA)
    cv2.putText(overlay, 'VISUAL DRAFT: straight + u_turn', (30,50), cv2.FONT_HERSHEY_SIMPLEX, 1, (20,255,20), 2)
    assert cv2.imwrite(str(out / 'overlay.jpg'), overlay)
    crop = overlay[680:830,880:1110]
    assert cv2.imwrite(str(out / 'detail.jpg'), cv2.resize(crop, (920,600)))
    annotation = {
        'schema': 'song_arrow_visual_draft_v1',
        'review_status': 'assistant_visual_draft_not_independently_verified',
        'image': name, 'image_size': [w,h], 'camera': 'CAM_FRONT',
        'source': metadata,
        'direction_order': ['straight','left','right','u_turn'],
        'arrows': [{'element_id':'manual_uturn_001595', 'global_element_id':'12751291',
                    'group_id':'2026-08-26-16-44-44:12751291',
                    'source_symbol_type':9, 'directions':['straight','u_turn'],
                    'direction_vector':[1,0,0,1], 'polygon':points.tolist(),
                    'source_field':'assistant_image_visual_review', 'area_pixels':area}],
        'mask_values': {'1':'sparse positive draft','255':'unknown; ignore in loss'},
        'eligible_for_training': False, 'training_started':False,
        'limitations': ['One image of one mapped arrow; no independent validation set.',
                       'Only this arrow was traced; other objects and pixels remain unknown.',
                       'Pure u-turn subtype 8 not yet visually corrected.',
                       'No confirmed image undistortion or global projection correction.']}
    (out/'annotations.json').write_text(json.dumps(annotation,ensure_ascii=False,indent=2)+'\n')
    report = {'status':'PASS', 'image_sha256':digest, 'polygon_vertices':n,
              'polygon_area_pixels':area, 'mask_counts':{str(v):int((mask==v).sum()) for v in np.unique(mask)},
              'direction_vector':[1,0,0,1], 'self_intersection':False,
              'training_started':False, 'source_access':'Existing Song copies only; no company source file opened or written.'}
    (out/'verification.json').write_text(json.dumps(report,ensure_ascii=False,indent=2)+'\n')
    (out/'index.html').write_text('''<!doctype html><html lang="zh-CN"><meta charset="utf-8">
<title>掉头箭头视觉草案</title><style>body{max-width:1200px;margin:30px auto;font:18px sans-serif}img{max-width:100%}</style>
<h1>直行＋掉头箭头：新增视觉草案</h1>
<p>片段 2026-08-26-16-44-44，帧 001595，前视相机。绿色为助手按可见图像补画的轮廓，不是模型预测。方向向量 [1,0,0,1]。</p>
<p>目前只有一个箭头、一张图；尚未独立复核，不能据此报告掉头检测准确率。没有启动训练。纯掉头箭头尚未完成图像轮廓复核。</p>
<h2>轮廓细节</h2><img src="detail.jpg" alt="箭头轮廓局部放大">
<h2>整幅核对</h2><img src="overlay.jpg" alt="图像轮廓草案">
<p><a href="'''+name+'''">原始图像副本</a> · <a href="annotations.json">坐标与来源</a> · <a href="verification.json">结构检查</a></p>
<p>mask 的 1 为箭头正样本草案，255 为未知/忽略，没有自动生成背景负样本。所有产物仅写 Song，不修改公司原文件。</p></html>''')
    print(json.dumps(report,ensure_ascii=False,indent=2))
    print(out/'index.html')


if __name__ == '__main__':
    main()
