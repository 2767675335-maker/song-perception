#!/usr/bin/env python3
"""Unified entry for the browser demo and trained three-class inference."""
import argparse
import hashlib
import json
from pathlib import Path
import shutil
import subprocess
import sys
import time

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from src.utils.detection_defaults import CLASSES, DATA, POINTPILLARS_CONFIG, POINTPILLARS_WEIGHTS, YOLO_IMAGE_SIZE, YOLO_WEIGHTS


def main():
    parser = argparse.ArgumentParser(description='汽车、行人和骑行者的浏览器演示与推理入口')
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
        page = ROOT / 'outputs/road_training/perception_demo/index.html'
        if not page.is_file():
            parser.error('缺少三类别演示页，请先运行 tools/build_perception_demo.py')
        print(page)
        if not args.dry_run:
            subprocess.run([sys.executable, str(ROOT / 'scripts/open_road_report.py'), '--demo'],
                           cwd=ROOT, check=True)
        return
    if args.input is None or not args.input.exists():
        parser.error('请提供存在的 --input 文件或目录')
    source = args.input.resolve()
    output = (args.output or ROOT / 'outputs/demo' / f'{args.mode}_{time.time_ns()}').resolve()
    if output.exists():
        parser.error('输出目录已存在，请指定新目录以保留已有结果')
    if args.mode == 'yolo' and args.worker:
        from ultralytics import YOLO as Detector
        model = Detector(str(YOLO_WEIGHTS))
        if model.names != dict(enumerate(CLASSES)):
            parser.error('权重类别应为 Car、Pedestrian、Cyclist')
        output.mkdir(parents=True, exist_ok=False)
        predictions = output / 'predictions'
        predictions.mkdir()
        manifest = {'status': 'running', 'checkpoint': str(YOLO_WEIGHTS),
                    'checkpoint_sha256': hashlib.sha256(YOLO_WEIGHTS.read_bytes()).hexdigest(),
                    'score_threshold': args.score_thresh, 'frames': [],
                    'classes': CLASSES, 'imgsz': YOLO_IMAGE_SIZE,
                    'coordinate_system': 'original image pixels, xyxy',
                    'note': 'Fresh inference, not AP evaluation or a speed benchmark.'}
        def save_manifest():
            (output / 'manifest.json').write_text(json.dumps(manifest, ensure_ascii=False, indent=2))
        save_manifest()
        # Stream results so directories do not accumulate every image in memory.
        try:
            for result in model.predict(source=str(source), stream=True, device=0,
                                    imgsz=YOLO_IMAGE_SIZE, conf=args.score_thresh, iou=.7,
                                    max_det=300, half=False, save=True, save_txt=True,
                                    save_conf=True, project=str(output.parent),
                                    name=output.name, exist_ok=True):
                sample = Path(result.path).stem
                target = predictions / f'{sample}.json'
                if target.exists():
                    raise ValueError(f'重复帧ID，不覆盖结果: {sample}')
                objects = [{'class': CLASSES[int(category)], 'score': float(score), 'bbox_xyxy': box}
                           for box, score, category in zip(result.boxes.xyxy.cpu().tolist(),
                                                           result.boxes.conf.cpu().tolist(),
                                                           result.boxes.cls.cpu().tolist(), strict=True)]
                target.write_text(json.dumps({'frame_id': sample, 'objects': objects}, ensure_ascii=False, indent=2))
                manifest['frames'].append({'frame_id': sample, 'file': str(target.relative_to(output)), 'detections': len(objects)})
                save_manifest()
                print(f'[result] {result.path}: {len(objects)} detections', flush=True)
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
                   '--checkpoint', str(POINTPILLARS_WEIGHTS),
                   '--model-config', str(POINTPILLARS_CONFIG),
                   '--output', str(output), '--score-thresh', str(args.score_thresh)]
        training = DATA / 'training'
        logical_input = args.input.absolute()
        if (source == (training / 'velodyne').resolve()
                or logical_input.parent.resolve() == (training / 'velodyne').resolve()):
            command += ['--kitti-training-dir', str(training)]
        if args.dry_run:
            command += ['--dry-run']
    else:
        if not YOLO_WEIGHTS.is_file():
            parser.error(f'缺少权重: {YOLO_WEIGHTS}')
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
