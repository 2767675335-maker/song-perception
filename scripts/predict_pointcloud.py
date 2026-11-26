#!/usr/bin/env python3
"""Run the trained Car detector on unlabeled LiDAR, without GUI dependencies."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import sys
import time

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from src.utils.pointcloud_io import collect_inputs, load_points
from src.utils.kitti_input import load_frame

DEFAULT_RUN = ROOT / 'external/OpenPCDet/output/custom_models/song_pointpillar_car/thesis_pp_car'


def main():
    parser = argparse.ArgumentParser(description='汽车点云检测，输出 LiDAR 坐标系 JSON')
    parser.add_argument('--input', type=Path, required=True, help='.bin/.npy 文件或目录，N×4: x,y,z,intensity')
    parser.add_argument('--checkpoint', type=Path, default=DEFAULT_RUN / 'ckpt/checkpoint_epoch_80.pth')
    parser.add_argument('--model-config', type=Path, default=ROOT / 'external/OpenPCDet/tools/cfgs/custom_models/song_pointpillar_car.yaml')
    parser.add_argument('--output', type=Path, default=ROOT / 'outputs/predictions' / time.strftime('%Y%m%d-%H%M%S'))
    parser.add_argument('--score-thresh', type=float, default=.5)
    parser.add_argument('--limit', type=int, help='仅处理前 N 帧')
    parser.add_argument('--kitti-training-dir', type=Path, help='提供calib/image_2目录，对同名点云执行KITTI相机视野裁剪')
    parser.add_argument('--dry-run', action='store_true', help='仅检查全部选中输入，不加载模型')
    args = parser.parse_args()
    if not 0 <= args.score_thresh <= 1 or (args.limit is not None and args.limit < 1):
        parser.error('阈值须在 [0,1]，limit 必须为正数')
    files = collect_inputs(args.input)
    if args.limit is not None:
        files = files[:args.limit]
    args.checkpoint = args.checkpoint.resolve()
    args.model_config = args.model_config.resolve()
    args.output = args.output.resolve()
    if args.kitti_training_dir:
        args.kitti_training_dir = args.kitti_training_dir.resolve()
    for path in [args.checkpoint, args.model_config]:
        if not path.is_file():
            parser.error(f'缺少文件: {path}')
    # Validate before starting a potentially long GPU run.
    for path in files:
        points = load_points(path)
        if args.kitti_training_dir:
            cropped = load_frame(points, path.stem, args.kitti_training_dir)
            if len(cropped) == 0:
                parser.error(f'{path}: 相机视野内没有点')
            print(f'[FOV] {path.stem}: {len(points)} -> {len(cropped)}', flush=True)
    print(f'[inputs] {len(files)} frames; threshold={args.score_thresh}', flush=True)
    if args.dry_run:
        print('[dry-run] 输入格式通过；未验证 GPU 推理或传感器坐标/强度语义')
        return
    import torch
    if not torch.cuda.is_available():
        parser.error('CUDA 不可用；请在可访问 NVIDIA GPU 的 song 环境终端运行')
    sys.path.insert(0, str(ROOT / 'external/OpenPCDet'))
    from pcdet.config import cfg, cfg_from_yaml_file
    from pcdet.datasets import DatasetTemplate
    from pcdet.models import build_network, load_data_to_gpu
    from pcdet.utils import common_utils
    # OpenPCDet resolves relative base YAML paths from its tools directory.
    os.chdir(ROOT / 'external/OpenPCDet/tools')
    cfg_from_yaml_file(str(args.model_config), cfg)
    if cfg.CLASS_NAMES != ['Car']:
        parser.error('本入口仅支持已验证的 Car 单类别配置')
    cfg.MODEL.POST_PROCESSING.SCORE_THRESH = args.score_thresh
    if cfg.DATA_CONFIG.get('FOV_POINTS_ONLY', False) and not args.kitti_training_dir:
        print('[input] 纯点云入口不做相机视野裁剪，输入应预先限制到训练相机视野；不能据此复现KITTI评估AP', flush=True)
    logger = common_utils.create_logger()
    dataset = DatasetTemplate(dataset_cfg=cfg.DATA_CONFIG, class_names=cfg.CLASS_NAMES,
                              training=False, root_path=files[0].parent, logger=logger)
    model = build_network(model_cfg=cfg.MODEL, num_class=1, dataset=dataset)
    model.load_params_from_file(filename=str(args.checkpoint), logger=logger, to_cpu=True)
    model.cuda().eval()
    args.output.mkdir(parents=True, exist_ok=False)
    manifest = {
        'status': 'running', 'checkpoint': str(args.checkpoint),
        'checkpoint_sha256': hashlib.sha256(args.checkpoint.read_bytes()).hexdigest(),
        'gpu': torch.cuda.get_device_name(), 'torch_version': torch.__version__,
        'model_config': str(args.model_config), 'score_threshold': args.score_thresh,
        'coordinate_system': 'LiDAR: x forward, y left, z up; meters; yaw radians about +z',
        'box_format': ['x', 'y', 'z', 'dx', 'dy', 'dz', 'heading'],
        'box_origin': 'geometric center', 'classes': cfg.CLASS_NAMES,
        'camera_fov_filter_applied': bool(args.kitti_training_dir),
        'kitti_training_dir': str(args.kitti_training_dir) if args.kitti_training_dir else None,
        'training_camera_fov_only': bool(cfg.DATA_CONFIG.get('FOV_POINTS_ONLY', False)),
        'point_cloud_range': list(cfg.DATA_CONFIG.POINT_CLOUD_RANGE),
        'timing_note': 'Synchronized forward only; includes NMS; excludes loading, preprocessing and transfer; no warmup exclusion.',
        'frames': [],
    }
    # Include effective merged configuration to make the inference run traceable.
    import yaml
    def plain(value):
        if isinstance(value, dict): return {k: plain(v) for k, v in value.items()}
        if isinstance(value, (tuple, list)): return [plain(v) for v in value]
        if isinstance(value, Path): return str(value)
        return value
    (args.output / 'effective_config.yaml').write_text(yaml.safe_dump(plain(cfg), allow_unicode=True))
    def save_manifest():
        (args.output / 'manifest.json').write_text(json.dumps(manifest, ensure_ascii=False, indent=2))
    save_manifest()
    try:
        with torch.inference_mode():
            for i, path in enumerate(files):
                points = load_points(path)
                input_count = len(points)
                if args.kitti_training_dir:
                    points = load_frame(points, path.stem, args.kitti_training_dir)
                prepared = dataset.prepare_data({'points': points, 'frame_id': path.stem})
                if len(prepared['points']) == 0:
                    raise ValueError(f'{path}: 检测范围内没有点，请核对坐标系和单位')
                batch = dataset.collate_batch([prepared])
                load_data_to_gpu(batch)
                torch.cuda.synchronize()
                torch.cuda.reset_peak_memory_stats()
                start = time.perf_counter()
                predictions, _ = model(batch)
                torch.cuda.synchronize()
                duration = time.perf_counter() - start
                pred = predictions[0]
                boxes = pred['pred_boxes'].cpu().tolist()
                scores = pred['pred_scores'].cpu().tolist()
                labels = pred['pred_labels'].cpu().tolist()
                objects = [{'class': cfg.CLASS_NAMES[label-1], 'score': score, 'box_lidar': box}
                           for box, score, label in zip(boxes, scores, labels)]
                result = {'frame_id': path.stem, 'source': str(path.resolve()), 'input_points': input_count,
                          'points_after_fov': len(points),
                          'peak_torch_allocated_mib': torch.cuda.max_memory_allocated() / 1024**2,
                          'forward_seconds': duration, 'objects': objects}
                name = f'{path.stem}.json'
                (args.output / name).write_text(json.dumps(result, ensure_ascii=False, indent=2))
                manifest['frames'].append({'frame_id': path.stem, 'file': name, 'detections': len(objects)})
                save_manifest()
                print(f'[{i+1}/{len(files)}] {path.name}: {len(objects)} Cars -> {name}', flush=True)
        manifest['status'] = 'complete'
    except Exception as error:
        manifest.update(status='failed', error=str(error))
        raise
    finally:
        save_manifest()
    print('[output]', args.output)


if __name__ == '__main__':
    main()
