#!/usr/bin/env python3
"""下载固定发行版的官方YOLOv8n权重，记录来源和本地摘要，不加载GPU。"""
import argparse
import hashlib
import json
from pathlib import Path
import shutil
import urllib.request
import urllib.error

ROOT=Path(__file__).resolve().parents[1]
URL='https://github.com/ultralytics/assets/releases/download/v8.3.0/yolov8n.pt'


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument('--source',type=Path,help='可使用手动下载的本地官方权重')
    args=parser.parse_args()
    out=ROOT/'checkpoints/yolo_pretrained/yolov8n.pt';out.parent.mkdir(parents=True,exist_ok=True)
    meta=out.with_suffix('.json')
    if out.exists():
        if not meta.is_file():raise SystemExit('已有权重缺少来源记录，保留文件，请人工核对')
        record=json.loads(meta.read_text())
        if hashlib.sha256(out.read_bytes()).hexdigest()!=record['sha256']:raise SystemExit('权重摘要与来源记录不一致')
        print('[existing]',out);return
    partial=out.with_suffix('.pt.part')
    try:
        if args.source:shutil.copyfile(args.source,partial)
        else:
            request=urllib.request.Request(URL,headers={'User-Agent':'Song-YOLO-Setup'})
            with urllib.request.urlopen(request,timeout=30) as response,partial.open('wb') as handle:
                total=int(response.headers.get('Content-Length',0));received=0
                while True:
                    block=response.read(1024*1024)
                    if not block:break
                    handle.write(block);received+=len(block)
                    print(f'[download] {received/1024**2:.1f} MiB'+(f' / {total/1024**2:.1f} MiB' if total else ''),flush=True)
        if partial.stat().st_size<1024*1024:raise ValueError('权重文件异常小，未保留为正式文件')
        # 摘要用于本地完整性追溯，不声称是官方签名或远程校验。
        record={'source':str(args.source.resolve()) if args.source else URL,'sha256':hashlib.sha256(partial.read_bytes()).hexdigest(),
                'bytes':partial.stat().st_size,'trust_note':'官方URL来源/人工提供；本地摘要不等同于官方签名。后续CPU加载校验模型架构。'}
        meta.write_text(json.dumps(record,ensure_ascii=False,indent=2));partial.replace(out)
    except BaseException:
        partial.unlink(missing_ok=True);raise
    print('[weights]',out)


if __name__=='__main__':
    try:main()
    except (urllib.error.URLError,TimeoutError) as error:
        raise SystemExit(f'权重下载未完成：{error}。请在可联网的普通终端执行setup_yolo.sh，或通过--source提供本地官方权重。')
