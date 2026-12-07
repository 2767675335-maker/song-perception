#!/usr/bin/env python3
"""在相同验证帧上规范测速PointPillars或YOLO；默认不启动GPU。"""
import argparse
import csv
import datetime
import fcntl
import hashlib
import importlib.metadata
import json
import os
from pathlib import Path
import subprocess
import sys
import yaml

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from src.evaluation.benchmark import measure,select_ids,summarize
from src.utils.pointcloud_io import load_points
from src.utils.kitti_input import load_frame
from src.utils.detection_defaults import CLASSES, DATA, POINTPILLARS_CONFIG, POINTPILLARS_WEIGHTS, YOLO_IMAGE_SIZE, YOLO_WEIGHTS


class GPUAdapter:
    def synchronize(self):self.torch.cuda.synchronize()
    def reset_peak(self):self.torch.cuda.reset_peak_memory_stats()
    def peak_mib(self):return self.torch.cuda.max_memory_allocated()/1024**2


class PointPillars(GPUAdapter):
    def __init__(self,torch,args):
        self.torch=torch;self.data=args.dataset/'training'
        sys.path.insert(0,str(ROOT/'external/OpenPCDet'))
        from pcdet.config import cfg,cfg_from_yaml_file
        from pcdet.datasets import DatasetTemplate
        from pcdet.models import build_network,load_data_to_gpu
        from pcdet.utils import common_utils
        os.chdir(ROOT/'external/OpenPCDet/tools')
        cfg_from_yaml_file(str(args.model_config),cfg)
        if tuple(cfg.CLASS_NAMES) != CLASSES:
            raise ValueError('需要汽车、行人、骑行者的 PointPillars 配置')
        if not cfg.DATA_CONFIG.get('FOV_POINTS_ONLY',False):raise ValueError('本测速协议要求KITTI相机视野裁剪')
        cfg.MODEL.POST_PROCESSING.SCORE_THRESH=args.score_thresh
        self.cfg=cfg;self.transfer=load_data_to_gpu
        self.dataset=DatasetTemplate(cfg.DATA_CONFIG,cfg.CLASS_NAMES,False,self.data,common_utils.create_logger())
        self.model=build_network(cfg.MODEL,len(CLASSES),self.dataset)
        self.model.load_params_from_file(str(args.checkpoint),logger=common_utils.create_logger(),to_cpu=True)
        self.model.cuda().eval()
        def plain(v):
            if isinstance(v,dict):return {k:plain(x) for k,x in v.items()}
            if isinstance(v,(list,tuple)):return [plain(x) for x in v]
            if isinstance(v,Path):return str(v)
            return v
        self.settings={'effective_config':plain(cfg),'compute_scope':'network forward + GPU NMS',
                       'prepare_scope':'LiDAR read + image/calibration read + camera FOV crop + feature/voxel processing + H2D',
                       'finish_scope':'boxes/scores/labels D2H + Python object conversion'}

    def prepare(self,sample):
        points=load_points(self.data/'velodyne'/f'{sample}.bin')
        points=load_frame(points,sample,self.data)
        batch=self.dataset.collate_batch([self.dataset.prepare_data({'points':points,'frame_id':sample})])
        self.transfer(batch)
        return batch

    def forward(self,batch):return self.model(batch)[0][0]

    def finish(self,result,batch):
        boxes=result['pred_boxes'].cpu().tolist();scores=result['pred_scores'].cpu().tolist();labels=result['pred_labels'].cpu().tolist()
        return [{'class':CLASSES[l-1],'box_lidar':b,'score':s,'label':l} for b,s,l in zip(boxes,scores,labels,strict=True)]


class Yolo(GPUAdapter):
    def __init__(self,torch,args):
        self.torch=torch;self.data=args.dataset/'training/image_2'
        # 固定Ultralytics版本，避免内部predictor阶段边界随版本变化。
        version=importlib.metadata.version('ultralytics')
        if version!='8.3.0':raise ValueError(f'该测速适配器需要Ultralytics 8.3.0，实际为{version}')
        from ultralytics.models.yolo.detect.predict import DetectionPredictor
        from ultralytics.data.augment import LetterBox
        class SquarePredictor(DetectionPredictor):
            def pre_transform(self,images):
                # Ultralytics 8.3.0 的默认实现没有读取 rect。这里固定输入尺寸。
                transform=LetterBox(self.imgsz,auto=False,stride=self.model.stride)
                return [transform(image=image) for image in images]
        self.predictor=SquarePredictor(overrides={'model':str(args.checkpoint),'device':'0','half':False,
            'imgsz':YOLO_IMAGE_SIZE,'conf':args.score_thresh,'iou':.7,'max_det':300,'batch':1,'save':False,'verbose':False,
            'rect':False,'augment':False})
        self.predictor.setup_model(model=str(args.checkpoint),verbose=False)
        self.predictor.imgsz=[YOLO_IMAGE_SIZE,YOLO_IMAGE_SIZE]
        if self.predictor.model.names != dict(enumerate(CLASSES)):
            raise ValueError('需要在 Song 三类别数据上训练的 YOLO 权重')
        self.settings={'ultralytics':version,'imgsz':self.predictor.imgsz,'letterbox_auto':False,'nms_iou':.7,'max_det':300,
                       'compute_scope':'network inference only; NMS is in finish phase',
                       'prepare_scope':'image read + letterbox + normalization + H2D',
                       'finish_scope':'NMS + coordinate rescale + boxes/scores D2H + Python object conversion',
                       'fusion':'Ultralytics backend default fusion; not modified for benchmark'}

    def prepare(self,sample):
        import cv2
        image=cv2.imread(str(self.data/f'{sample}.png'))
        if image is None:raise ValueError(f'无法读取{sample}')
        self.predictor.batch=([str(self.data/f'{sample}.png')], [image], [''])
        return self.predictor.preprocess([image]),image

    def forward(self,batch):return self.predictor.inference(batch[0])

    def finish(self,result,batch):
        result=self.predictor.postprocess(result,batch[0],[batch[1]])[0]
        boxes=result.boxes.xyxy.cpu().tolist();scores=result.boxes.conf.cpu().tolist()
        labels=result.boxes.cls.cpu().tolist()
        return [{'class':CLASSES[int(label)],'bbox_xyxy':box,'score':score}
                for box,score,label in zip(boxes,scores,labels,strict=True)]


def check_busy():
    lockpath=ROOT/'outputs/three_class/launch/training.lock'
    if lockpath.exists():
        with lockpath.open('a') as lock:
            try:fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
            except BlockingIOError:raise RuntimeError('3D实验仍运行，等待其结束再测速')
    # 额外检测不经过本项目启动器的CUDA计算进程。
    result=subprocess.run(['nvidia-smi','--query-compute-apps=pid,process_name','--format=csv,noheader'],capture_output=True,text=True)
    if result.returncode:raise RuntimeError('无法查询GPU计算进程，未启动GPU任务；请在可访问显卡的普通桌面终端运行')
    lines=[s.strip() for s in result.stdout.splitlines() if s.strip()]
    if lines:raise RuntimeError('GPU已有计算任务，未启动新的GPU任务: '+'; '.join(lines))


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument('--model',choices=['pointpillars','yolo'],required=True)
    parser.add_argument('--checkpoint',type=Path,help='默认使用当前三类别模型权重')
    parser.add_argument('--model-config',type=Path,default=POINTPILLARS_CONFIG)
    parser.add_argument('--dataset',type=Path,default=DATA)
    parser.add_argument('--count',type=int,default=100)
    parser.add_argument('--warmup',type=int,default=10)
    parser.add_argument('--repeats',type=int,default=3)
    parser.add_argument('--score-thresh',type=float,default=.1)
    parser.add_argument('--execute',action='store_true')
    parser.add_argument('--output',type=Path)
    args=parser.parse_args()
    if min(args.count,args.warmup,args.repeats)<1 or not 0<=args.score_thresh<=1:parser.error('参数超出范围')
    args.checkpoint = args.checkpoint or (POINTPILLARS_WEIGHTS if args.model == 'pointpillars' else YOLO_WEIGHTS)
    args.dataset=args.dataset.resolve();args.checkpoint=args.checkpoint.resolve();args.model_config=args.model_config.resolve()
    if not args.checkpoint.is_file():parser.error('缺少模型权重')
    if args.model=='pointpillars' and not args.model_config.is_file():parser.error('缺少模型配置')
    split=args.dataset/'ImageSets/val.txt';ids=select_ids(split.read_text().split(),args.count)
    for sample in ids:
        needed=[args.dataset/'training/image_2'/f'{sample}.png']
        if args.model=='pointpillars':needed += [args.dataset/'training/velodyne'/f'{sample}.bin',args.dataset/'training/calib'/f'{sample}.txt']
        if any(not p.is_file() for p in needed):parser.error(f'{sample}输入缺失')
    out=(args.output or ROOT/'outputs/benchmarks'/f'{args.model}_{datetime.datetime.now():%Y%m%d-%H%M%S-%f}').resolve()
    if out.exists():parser.error('不覆盖已有测速结果')
    print(f'[plan] {args.model}: {len(ids)} frames × {args.repeats} repeats; warmup {args.warmup}; batch1 FP32',flush=True)
    if not args.execute:print('[dry-run] 未导入模型或启动GPU');return
    check_busy()
    os.environ['CUDA_VISIBLE_DEVICES']='0'
    import torch
    if not torch.cuda.is_available():parser.error('CUDA不可用')
    torch.set_num_threads(1)
    torch.backends.cudnn.benchmark=False
    torch.backends.cuda.matmul.allow_tf32=False
    torch.backends.cudnn.allow_tf32=False
    # 测速工具间锁防止同时启动两个benchmark；不声称对所有外部进程独占GPU。
    (ROOT/'outputs/benchmarks').mkdir(parents=True,exist_ok=True)
    with (ROOT/'outputs/benchmarks/benchmark.lock').open('a') as lock:
        try:fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        except BlockingIOError:parser.error('另一个测速进程正在运行')
        out.mkdir(parents=True)
        report={'status':'initializing','model':args.model,'checkpoint':str(args.checkpoint),
            'checkpoint_sha256':hashlib.sha256(args.checkpoint.read_bytes()).hexdigest(),
            'gpu':torch.cuda.get_device_name(0),'torch':torch.__version__,'cuda':torch.version.cuda,
            'sample_ids':ids,'split_sha256':hashlib.sha256(split.read_bytes()).hexdigest(),
            'warmup':args.warmup,'repeats':args.repeats,'batch':1,'precision':'FP32','torch_cpu_threads':1,
            'cudnn_benchmark':False,'tf32':False,'score_threshold':args.score_thresh,
            'timing':'Host perf_counter with CUDA synchronization after each phase; model loading excluded; file cache not cleared; serial no overlap.',
            'limitations':'Compute boundaries differ across frameworks: PointPillars includes NMS, YOLO compute excludes NMS. Compare pipeline as implemented, not compute-only FPS. Pipeline excludes JSON serialization, output disk writes, visualization, sensor acquisition and model loading. GPU allocated memory is not whole-process/whole-device usage.'}
        def save():(out/'report.json').write_text(json.dumps(report,ensure_ascii=False,indent=2))
        save()
        try:
            adapter=(PointPillars if args.model=='pointpillars' else Yolo)(torch,args)
            report['settings']=adapter.settings;report['status']='measuring';save()
            with torch.inference_mode():
                rows=measure(adapter,ids,args.warmup,args.repeats,
                    lambda row:print(f'[measure] repeat={row["repeat"]} {row["frame_id"]} pipeline={row["pipeline_seconds"]*1000:.2f}ms',flush=True))
            with (out/'measurements.csv').open('w',newline='') as handle:
                writer=csv.DictWriter(handle,fieldnames=rows[0]);writer.writeheader();writer.writerows(rows)
            report.update(status='complete',summary=summarize(rows));save()
            s=report['summary'];lines=['# 单帧串行测速','','| 阶段 | 均值ms | 中位数ms | P95 ms |','| --- | --- | --- | --- |']
            for key in ['prepare_seconds','compute_seconds','finish_seconds','pipeline_seconds']:
                r=s[key];lines.append(f'| {key} | {r["mean_ms"]:.3f} | {r["median_ms"]:.3f} | {r["p95_ms"]:.3f} |')
            lines+=['',f'串行处理FPS：{s["serial_pipeline_fps"]:.2f}；PyTorch峰值已分配显存：{s["peak_allocated_mib"]:.1f}MiB。', '', report['limitations']]
            (out/'report.md').write_text('\n'.join(lines))
        except BaseException as error:
            report.update(status='interrupted' if isinstance(error,KeyboardInterrupt) else 'failed',error=str(error));save();raise
    print('[output]',out)


if __name__=='__main__':main()
