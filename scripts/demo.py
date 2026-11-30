#!/usr/bin/env python3
"""Unified entry for saved previews and trained Car inference."""
import argparse
import hashlib
import json
from pathlib import Path
import shutil
import subprocess
import sys
import time
import webbrowser

ROOT = Path(__file__).resolve().parents[1]
PP_RUN = ROOT / 'external/OpenPCDet/output/custom_models/song_pointpillar_car/thesis_pp_car'
YOLO = ROOT / 'outputs/yolo/yolov8n_car_seed666/weights/last.pt'


def main():
    parser = argparse.ArgumentParser(description='车辆检测统一入口：离线展示或新数据推理，不启动训练')
    parser.add_argument('mode', choices=['preview', 'pointpillars', 'yolo'])
    parser.add_argument('--input', type=Path, help='点云 bin/npy 或图像文件/目录')
    parser.add_argument('--output', type=Path)
    parser.add_argument('--score-thresh', type=float, default=.5)
    parser.add_argument('--dry-run', action='store_true', help='检查输入和命令，不运行模型或打开浏览器')
    parser.add_argument('--worker', action='store_true', help=argparse.SUPPRESS)
    args = parser.parse_args()
    if not 0 <= args.score_thresh <= 1:
        parser.error('阈值必须在 [0,1]')
    if args.mode == 'preview':
        delivery = ROOT / 'outputs/final_delivery'
        page = delivery / 'song_vehicle_final_v3/index.html'
        if not page.is_file():
            page = delivery / 'song_vehicle_final/index.html'
        if not page.is_file():
            parser.error('请先执行 python tools/export_final_delivery.py')
        print(page)
        if not args.dry_run:
            webbrowser.open(page.as_uri())
        return
    if args.input is None or not args.input.exists():
        parser.error('请提供存在的 --input 文件或目录')
    source = args.input.resolve()
    output = (args.output or ROOT / 'outputs/demo' / f'{args.mode}_{time.time_ns()}').resolve()
    if output.exists():
        parser.error('输出目录已存在，请指定新目录以保留已有结果')
    if args.mode == 'yolo' and args.worker:
        from ultralytics import YOLO as Detector
        model = Detector(str(YOLO))
        if model.names != {0: 'Car'}:
            parser.error('需要 Car 单类别权重')
        output.mkdir(parents=True, exist_ok=False)
        predictions = output / 'predictions'
        predictions.mkdir()
        manifest = {'status': 'running', 'checkpoint': str(YOLO),
                    'checkpoint_sha256': hashlib.sha256(YOLO.read_bytes()).hexdigest(),
                    'score_threshold': args.score_thresh, 'frames': [],
                    'coordinate_system': 'original image pixels, xyxy',
                    'note': 'Fresh inference, not AP evaluation or a speed benchmark.'}
        def save_manifest():
            (output / 'manifest.json').write_text(json.dumps(manifest, ensure_ascii=False, indent=2))
        save_manifest()
        # Stream results so directories do not accumulate every image in memory.
        try:
            for result in model.predict(source=str(source), stream=True, device=0,
                                    imgsz=640, conf=args.score_thresh, iou=.7,
                                    max_det=300, half=False, save=True, save_txt=True,
                                    save_conf=True, project=str(output.parent),
                                    name=output.name, exist_ok=True):
                sample = Path(result.path).stem
                target = predictions / f'{sample}.json'
                if target.exists():
                    raise ValueError(f'重复帧ID，不覆盖结果: {sample}')
                objects = [{'class': 'Car', 'score': float(score), 'bbox_xyxy': box}
                           for box, score in zip(result.boxes.xyxy.cpu().tolist(), result.boxes.conf.cpu().tolist())]
                target.write_text(json.dumps({'frame_id': sample, 'objects': objects}, ensure_ascii=False, indent=2))
                manifest['frames'].append({'frame_id': sample, 'file': str(target.relative_to(output)), 'detections': len(objects)})
                save_manifest()
                print(f'[result] {result.path}: {len(objects)} Cars', flush=True)
            if not manifest['frames']:
                raise ValueError('未处理任何图像')
            manifest['status'] = 'complete'
        except BaseException as error:
            manifest.update(status='failed', error=type(error).__name__ + ': ' + str(error))
            raise
        finally:
            save_manifest()
        print('[output]', output)
        return
    conda = shutil.which('conda')
    if not conda:
        candidate = Path.home() / 'miniconda3/bin/conda'
        if candidate.is_file():
            conda = str(candidate)
    if not conda:
        parser.error('未找到 conda，请从已初始化 conda 的终端执行')
    if args.mode == 'pointpillars':
        command = [conda, 'run', '--no-capture-output', '-n', 'song', 'python',
                   str(ROOT / 'scripts/predict_pointcloud.py'), '--input', str(source),
                   '--checkpoint', str(PP_RUN / 'ckpt/checkpoint_epoch_80.pth'),
                   '--model-config', str(PP_RUN / 'song_pointpillar_car.yaml'),
                   '--output', str(output), '--score-thresh', str(args.score_thresh)]
        training = ROOT / 'data/processed/kitti_format/training'
        logical_input = args.input.absolute()
        if (source == (training / 'velodyne').resolve()
                or logical_input.parent.resolve() == (training / 'velodyne').resolve()):
            command += ['--kitti-training-dir', str(training)]
        if args.dry_run:
            command += ['--dry-run']
    else:
        if not YOLO.is_file():
            parser.error(f'缺少权重: {YOLO}')
        command = [conda, 'run', '--no-capture-output', '-n', 'song-yolo', 'python',
                   str(Path(__file__).resolve()), 'yolo', '--worker', '--input', str(source),
                   '--output', str(output), '--score-thresh', str(args.score_thresh)]
        if args.dry_run:
            print('[dry-run] 图像路径和权重存在；未验证图像解码或 GPU 推理')
            print(command)
            return
    subprocess.run(command, cwd=ROOT, check=True)


if __name__ == '__main__':
    main()
