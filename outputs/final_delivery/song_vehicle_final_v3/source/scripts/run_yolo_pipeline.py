#!/usr/bin/env python3
"""串联小样本试跑、训练、评估、统一协议比较与可视化；默认dry-run。"""
import argparse
import datetime
import fcntl
import json
from pathlib import Path
import shlex
import subprocess
import sys
import yaml

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/'tools'))
from benchmark_detection import check_busy


def commands(output,checkpoint=None,resume=False):
    python=sys.executable
    evaluated=output/'yolo_eval';unified=output/'yolo_unified';baseline=output/'pointpillars_unified'
    cfg=yaml.safe_load((ROOT/'configs/yolo/yolov8n_car.yaml').read_text())
    weights=checkpoint or ROOT/cfg['project']/cfg['name']/'weights/last.pt'
    run=[]
    if resume:
        run.append(('training',[python,'scripts/train_yolo.py','--execute','--resume']))
    elif checkpoint is None:
        run += [('smoke',[python,'tools/yolo_smoke_test.py','--output',str(output/'smoke')]),
                ('training',[python,'scripts/train_yolo.py','--execute'])]
    reference=ROOT/'external/OpenPCDet/output/custom_models/song_pointpillar_car/thesis_pp_car/eval/epoch_80/val/val/log_eval_20261115-045944.txt'
    run += [('exporting',[python,'scripts/eval_yolo.py','--checkpoint',str(weights),'--output',str(evaluated),'--execute']),
        ('baseline_evaluation',[python,'tools/evaluate_2d.py','--reference-log',str(reference),'--output',str(baseline)]),
        ('yolo_evaluation',[python,'tools/evaluate_2d.py','--format','yolo-json','--predictions',str(evaluated/'predictions'),
             '--name','YOLOv8n last checkpoint','--output',str(unified)]),
        ('comparing',[python,'tools/compare_2d_reports.py',str(baseline/'report.json'),str(unified/'report.json'),'--output',str(output/'comparison.md')]),
        ('visualizing',[python,'tools/visualize_2d_comparison.py','--yolo-predictions',str(evaluated/'predictions'),
             '--yolo-name','YOLOv8n last checkpoint','--output',str(output/'visual_comparison')])]
    return run


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument('--execute',action='store_true')
    mode=parser.add_mutually_exclusive_group()
    mode.add_argument('--checkpoint',type=Path,help='已训练的Car权重；仅执行后续评估，不重新训练')
    mode.add_argument('--resume',action='store_true',help='从正式训练的last.pt恢复，然后自动评估')
    parser.add_argument('--output',type=Path)
    args=parser.parse_args()
    if args.checkpoint:
        args.checkpoint=args.checkpoint.resolve()
        if not args.checkpoint.is_file():parser.error('指定权重不存在')
    output=(args.output or ROOT/'outputs/yolo_pipeline'/datetime.datetime.now().strftime('%Y%m%d-%H%M%S-%f')).resolve()
    if output.exists():parser.error('不覆盖已有流程目录')
    plan=commands(output,args.checkpoint,args.resume)
    for stage,command in plan:print(f'[{stage}]',shlex.join(command),flush=True)
    if not args.execute:print('[dry-run] 未启动下载、模型加载或GPU任务');return
    # 先验证环境，再查询忙碌状态；此过程不下载依赖、不计算CUDA。
    subprocess.run([sys.executable,'tools/check_yolo_environment.py','--load-model'],cwd=ROOT,check=True)
    check_busy()
    cfg=yaml.safe_load((ROOT/'configs/yolo/yolov8n_car.yaml').read_text())
    if args.checkpoint is None and not args.resume and (ROOT/cfg['project']/cfg['name']).exists():
        parser.error('正式YOLO实验目录已存在；用 --resume 续训，或用 --checkpoint 仅评估')
    output.parent.mkdir(parents=True,exist_ok=True)
    with (output.parent/'pipeline.lock').open('a') as lock:
        try:fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        except BlockingIOError:parser.error('另一个YOLO流程正在运行')
        output.mkdir()
        status={'status':'starting','commands':plan,'started_at':datetime.datetime.now().isoformat()}
        def save():(output/'status.json').write_text(json.dumps(status,ensure_ascii=False,indent=2))
        save()
        with (output/'console.log').open('w',buffering=1) as log:
            try:
                for stage,command in plan:
                    status['status']=stage;save()
                    print('[stage]',stage,flush=True)
                    with subprocess.Popen(command,cwd=ROOT,stdout=subprocess.PIPE,stderr=subprocess.STDOUT,text=True,bufsize=1) as process:
                        try:
                            for line in process.stdout:print(line,end='',flush=True);log.write(line)
                            code=process.wait()
                        except BaseException:
                            process.terminate();process.wait();raise
                    if code:raise subprocess.CalledProcessError(code,command)
                status.update(status='complete',comparison=str(output/'comparison.md'),visualization=str(output/'visual_comparison/index.html'))
            except BaseException as error:
                status.update(status='interrupted' if isinstance(error,KeyboardInterrupt) else 'failed',error=str(error));raise
            finally:
                status['updated_at']=datetime.datetime.now().isoformat();save()
    print('[done]',output)


if __name__=='__main__':main()
