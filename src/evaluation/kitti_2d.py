"""仅加载OpenPCDet原KITTI二维评估函数，不导入CUDA旋转框模块。"""
import ast
from pathlib import Path
import numba
import numpy as np

ROOT = Path(__file__).resolve().parents[2]
FUNCTIONS = ['get_thresholds','clean_data','image_box_overlap','compute_statistics_jit',
             'get_split_parts','fused_compute_statistics','calculate_iou_partly',
             '_prepare_data','eval_class','get_mAP_R40']


def official_functions():
    path=ROOT/'external/OpenPCDet/pcdet/datasets/kitti/kitti_object_eval_python/eval.py'
    tree=ast.parse(path.read_text())
    nodes=[n for n in tree.body if isinstance(n,ast.FunctionDef) and n.name in FUNCTIONS]
    if {n.name for n in nodes} != set(FUNCTIONS):raise RuntimeError('评估源码函数集合不完整')
    context={'np':np,'numba':numba}
    # 保留原函数和JIT装饰器；未选取任何BEV/3D函数，也不执行源码顶层导入。
    exec(compile(ast.Module(body=nodes,type_ignores=[]),str(path),'exec'),context)
    return context


def annotation(names, boxes, scores=None, occluded=None, truncated=None):
    n=len(names)
    result={'name':np.asarray(names,dtype=str),'bbox':np.asarray(boxes,dtype=np.float64).reshape(-1,4),
            'alpha':np.zeros(n,dtype=np.float64),
            'occluded':np.asarray(occluded if occluded is not None else np.zeros(n),dtype=np.int64),
            'truncated':np.asarray(truncated if truncated is not None else np.zeros(n),dtype=np.float64)}
    if scores is not None:result['score']=np.asarray(scores,dtype=np.float64)
    if len(result['bbox'])!=n:raise ValueError('框与类别数量不一致')
    if not np.isfinite(result['bbox']).all():raise ValueError('框包含NaN/Inf')
    if 'score' in result:
        if len(result['score'])!=n or not np.isfinite(result['score']).all() or np.any((result['score']<0)|(result['score']>1)):
            raise ValueError('分数数量错误或不在[0,1]')
        if np.any(result['bbox'][:,2:] <= result['bbox'][:,:2]):raise ValueError('预测框须有正面积')
    return result


def select_yolo_objects(objects, threshold, classes=('Car',)):
    """校验原始输出，容许仅在阈值以下的边界裁剪零面积框。"""
    selected=[]
    for obj in objects:
        box=np.asarray(obj['bbox_xyxy'],dtype=float)
        score=float(obj['score'])
        if (obj['class'] not in classes or box.shape!=(4,) or not np.isfinite(box).all()
                or not np.isfinite(score) or not 0<=score<=1):
            raise ValueError('YOLO框类别、坐标或分数非法')
        if np.any(box[2:]<box[:2]):raise ValueError('YOLO预测框坐标倒置')
        if score>=threshold:
            if np.any(box[2:]==box[:2]):raise ValueError('达到阈值的预测框须有正面积')
            selected.append(obj)
    return selected


def read_kitti(path, prediction=False, score_floor=.1):
    rows=[]
    for line in Path(path).read_text().splitlines():
        if not line.strip():continue
        p=line.split()
        if len(p)<(16 if prediction else 15):raise ValueError(f'KITTI标签列数不足: {path}')
        if prediction:
            score=float(p[15])
            if not np.isfinite(score) or not 0<=score<=1:raise ValueError('预测分数非法')
            if score<score_floor:continue
        rows.append(p)
    return annotation([p[0] for p in rows],[[float(x) for x in p[4:8]] for p in rows],
                      [float(p[15]) for p in rows] if prediction else None,
                      [int(p[2]) for p in rows],[float(p[1]) for p in rows])


def evaluate(gt, predictions):
    if not gt or len(gt)!=len(predictions):raise ValueError('GT与预测须为同帧的非空列表')
    functions=official_functions()
    curves=functions['eval_class'](gt,predictions,[0],[0,1,2],0,
                                   np.full((1,3,1),.7,dtype=np.float64),False,num_parts=min(100,len(gt)))
    ap=functions['get_mAP_R40'](curves['precision'])[0,:,0]
    return {difficulty:float(value) for difficulty,value in zip(['Easy','Moderate','Hard'],ap)},curves
