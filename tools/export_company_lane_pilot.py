#!/usr/bin/env python3
"""Export sparse geometry supervision for inspection, with unknown pixels ignored."""
import argparse
import hashlib
import importlib.util
import json
from pathlib import Path

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[1]


def export(review_path, output, width=960, line_width=5):
    bundle = ROOT/'outputs/company_lane_test/manual_review'
    allowed = (ROOT/'data/processed').resolve()
    output = output.resolve()
    if allowed not in output.parents or output.exists():
        raise ValueError('Use a new output directory inside Song/data/processed')
    if width < 64 or line_width < 1:
        raise ValueError('Invalid export resolution or line width')
    raw = review_path.read_bytes()
    review = json.loads(raw)
    spec = importlib.util.spec_from_file_location('review_validation', ROOT/'tools/validate_company_lane_review.py')
    validation = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(validation)
    validation.validate(review,json.loads((bundle/'seed.json').read_text()),bundle)
    output.mkdir(parents=True)
    records = []
    for row in review['frames']:
        native_w,native_h = row['image_size']
        height = round(native_h*width/native_w)
        scale = np.array([width/native_w,height/native_h])
        def scaled(points):
            pts = np.rint(np.asarray(points)*scale).astype(np.int32)
            pts[:,0] = np.clip(pts[:,0],0,width-1)
            pts[:,1] = np.clip(pts[:,1],0,height-1)
            return pts
        # 255=unknown/ignored. No negative pixel labels are inferred from missing annotations.
        lane = np.full((height,width),255,np.uint8)
        arrow = np.full((height,width),255,np.uint8)
        instance = np.zeros((height,width),np.uint16)
        ignore = np.zeros((height,width),np.uint8)
        targets = []
        for obj in row['manual']:
            if obj['kind']=='ignore':
                cv2.fillPoly(ignore,[scaled(obj['points'])],255)
        for obj in row['manual']:
            if obj['kind']=='lane':
                cv2.polylines(lane,[scaled(obj['points'])],False,1,line_width,cv2.LINE_8)
        for index,item in enumerate(row['arrows'],1):
            polygon = scaled(item['polygon_uv'])
            cv2.fillPoly(arrow,[polygon],1)
            cv2.fillPoly(instance,[polygon],index)
            targets.append({'instance_id':index,'element_id':item['element_id'],
                            'directions':item['directions'],'direction_targets':item['direction_targets'],
                            'annotation_source':item.get('annotation_source','manual_image_review'),
                            'source_field':item['source_field'],'source_symbol_type':item['source_symbol_type']})
        lane[ignore>0]=255
        arrow[ignore>0]=255
        instance[ignore>0]=0
        for target in targets:
            target['visible_export_pixels']=int((instance==target['instance_id']).sum())
        name = Path(row['frame']).stem
        folder = output/name
        folder.mkdir()
        image_raw = (bundle/row['image']).read_bytes()
        if hashlib.sha256(image_raw).hexdigest()!=row['camera_sha256']:
            raise ValueError('Local image copy changed')
        image = cv2.imdecode(np.frombuffer(image_raw,np.uint8),cv2.IMREAD_COLOR)
        image = cv2.resize(image,(width,height),interpolation=cv2.INTER_AREA)
        for filename,content in [('image.jpg',image),('lane_geometry.png',lane),
                                 ('arrow_region.png',arrow),('arrow_instances.png',instance),('ignore.png',ignore)]:
            if not cv2.imwrite(str(folder/filename),content):
                raise OSError(f'Failed writing {filename}')
        (folder/'arrow_directions.json').write_text(json.dumps({'direction_order':review['direction_order'],'instances':targets},ensure_ascii=False,indent=2)+'\n')
        stats={'frame':row['frame'],'folder':name,'image_size':[width,height],
               'lane_positive_pixels':int((lane==1).sum()),'arrow_positive_pixels':int((arrow==1).sum()),
               'explicit_ignore_pixels':int((ignore>0).sum()),'known_background_pixels':0,
               'arrow_instances':len(targets),'source_frame_sha256':row['source_frame_sha256'],
               'source_image_sha256':row['camera_sha256']}
        records.append(stats)
        # Verify saved encoding, instance masks and ignore precedence, not merely file existence.
        saved = cv2.imread(str(folder/'arrow_instances.png'),cv2.IMREAD_UNCHANGED)
        assert saved.dtype==np.uint16 and np.array_equal(saved,instance)
        assert set(np.unique(lane))<={1,255} and set(np.unique(arrow))<={1,255}
        assert np.all(lane[ignore>0]==255) and np.all(arrow[ignore>0]==255)
        assert np.all(saved[ignore>0]==0)
        print(f'[export] {name}: lane={stats["lane_positive_pixels"]}px, arrows={len(targets)}',flush=True)
    manifest={'schema':'song_sparse_road_pilot_v1','status':'exported_for_inspection_only','training_ready':False,
              'input_review_sha256':hashlib.sha256(raw).hexdigest(),'direction_order':review['direction_order'],
              'lane_target':'visible geometric centerline with fixed raster width; not painted-pixel segmentation',
              'lane_width_px':line_width,'mask_values':{'positive':1,'unknown_or_ignore':255,'background':'absent'},
              'instance_encoding':'uint16; positive IDs correspond to arrow_directions.json; zero means unknown/ignore, NOT background',
              'split':'unassigned; same-trip/static-object overlap makes random-frame split unsuitable',
              'frames':records,'blockers':['No verified negative/background supervision.','Visual draft labels need independent quality review.',
                                        'No u-turn samples.','No independent training/validation drives assigned.'],
              'source_directory_access':'none; uses only Song copies'}
    (output/'manifest.json').write_text(json.dumps(manifest,ensure_ascii=False,indent=2)+'\n')
    (output/'README.md').write_text('''# 道路元素小样本监督格式

13帧，仅用于检查数据转换与接口，不是可正式训练的数据集。每帧提供960×540图像、lane_geometry.png几何中心线监督、arrow_region.png箭头区域、16位实例ID图与每实例四方向属性。

lane_geometry与arrow_region中1为正标签，255为未知/忽略；没有0背景标签。ignore.png为明确忽略区域；arrow_instances.png中0也表示未知，不能当作背景。仅在完整箭头实例内，方向向量的0才表示该实例不允许对应方向。禁止将未知区域自动当负样本。

车道中心线宽度是导出设定，不是白色涂装真实宽度。ignore优先于正标签。当前只是视觉草案，并未完成密集标注或独立人工验收；无掉头样本、无跨行程划分，不能从该导出报告识别准确率。

原图来自Song内副本，源公司目录未读取或修改。各文件编码/ignore优先级/实例格式已经实际检查，训练未启动。
''')
    return manifest


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--input',type=Path,default=ROOT/'outputs/company_lane_test/sample_review_v3/song_lane_review.json')
    parser.add_argument('--output',type=Path,default=ROOT/'data/processed/company_lane_pilot_v1')
    parser.add_argument('--width',type=int,default=960)
    parser.add_argument('--line-width',type=int,default=5)
    parser.add_argument('--execute',action='store_true')
    a=parser.parse_args()
    if not a.execute:
        print('[plan] sparse supervision export only; no training, no background inference');return
    try:manifest=export(a.input,a.output,a.width,a.line_width)
    except (ValueError, OSError) as e:raise SystemExit(str(e)) from e
    print('[done]',a.output,'frames=',len(manifest['frames']),'training_ready=False')


if __name__=='__main__':main()
