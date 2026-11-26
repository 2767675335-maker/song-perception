#!/usr/bin/env python3
"""Offline YOLOv8n transfer-learning pilot, with validation explicitly disabled."""
import argparse
import csv
import hashlib
import json
import os
from pathlib import Path
import shutil
import sys
import time

ROOT = Path(__file__).resolve().parents[1]


def completed_training_rows(path, total_epochs):
    """An interrupted CSV write can precede its checkpoint; keep resumed row."""
    with Path(path).open() as handle:
        reader = csv.reader(handle)
        header = [name.strip() for name in next(reader)]
        wanted = {name: header.index(name) for name in ['epoch', 'train/box_loss', 'train/cls_loss', 'train/dfl_loss']}
        rows = [{name: values[index].strip() for name, index in wanted.items()} for values in reader if values]
    unique = {}
    for row in rows:
        epoch = int(row['epoch'])
        if not 1 <= epoch <= total_epochs:
            raise RuntimeError('Training CSV contains an invalid epoch')
        unique[epoch] = row
    if set(unique) != set(range(1, total_epochs+1)):
        raise RuntimeError('Training CSV has missing completed epochs')
    return [unique[i] for i in range(1, total_epochs+1)], len(rows)-len(unique)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--dataset', type=Path, default=ROOT/'data/processed/company_arrow_yolo_pilot_v1')
    parser.add_argument('--weights', type=Path, default=ROOT/'checkpoints/yolo_pretrained/yolov8n.pt')
    parser.add_argument('--output', type=Path, default=ROOT/'outputs/road_training/yolov8n_arrow_pilot_v1')
    parser.add_argument('--epochs', type=int, default=30)
    parser.add_argument('--imgsz', type=int, default=320)
    parser.add_argument('--lr', type=float, default=.001)
    parser.add_argument('--freeze', type=int, default=0, help='Number of pretrained backbone blocks to freeze')
    parser.add_argument('--scale', type=float, default=.5)
    parser.add_argument('--warmup-epochs', type=float, default=2)
    parser.add_argument('--execute', action='store_true')
    parser.add_argument('--resume', action='store_true', help='Resume interrupted pilot in the same output directory')
    parser.add_argument('--finalize-only', action='store_true', help='Check/report an already completed checkpoint without parameter updates')
    args = parser.parse_args()
    dataset, output, weights = args.dataset.resolve(), args.output.resolve(), args.weights.resolve()
    if (ROOT/'data/processed').resolve() not in dataset.parents or (ROOT/'outputs').resolve() not in output.parents:
        parser.error('Use Song dataset copy and Song output')
    checkpoint = output/'train/weights/last.pt'
    if (output.exists() and not (args.resume or args.finalize_only)) or ((args.resume or args.finalize_only) and not checkpoint.is_file()) or not weights.is_file() or args.epochs < 1 or args.imgsz < 256 or args.lr<=0 or not 0<=args.scale<=.9 or not 0<=args.freeze<=22 or args.warmup_epochs<0:
        parser.error('Use new output, existing local weights and valid epochs/imgsz')
    manifest = json.loads((dataset/'manifest.json').read_text())
    sparse = manifest.get('schema') == 'song_arrow_yolo_sparse_full_scene_v1'
    if manifest.get('schema') not in {'song_arrow_yolo_local_tile_pilot_v1', 'song_arrow_yolo_sparse_full_scene_v1'}:
        parser.error('Unsupported local-tile pilot schema')
    if sparse and args.imgsz != manifest['imgsz']:
        parser.error('Sparse full scenes require their fixed input size')
    input_hashes = {}
    for row in manifest['images']:
        for key, digest_key in [('image', 'image_sha256'), ('labels', 'label_sha256')]:
            path = (dataset/row[key]).resolve()
            if dataset not in path.parents or hashlib.sha256(path.read_bytes()).hexdigest() != row[digest_key]:
                parser.error('Dataset hash mismatch')
            input_hashes[row[key]] = row[digest_key]
        if sparse:
            mask_path = (dataset/row['known_background_mask']).resolve()
            if dataset not in mask_path.parents or hashlib.sha256(mask_path.read_bytes()).hexdigest() != row['known_background_sha256']:
                parser.error('Sparse mask hash mismatch')
            input_hashes[row['known_background_mask']] = row['known_background_sha256']
            if manifest.get('classification_review'):
                review_path = (dataset/row['classification_review_mask']).resolve()
                if (dataset not in review_path.parents or
                        hashlib.sha256(review_path.read_bytes()).hexdigest() != row['classification_review_sha256']):
                    parser.error('Detection review mask hash mismatch')
                input_hashes[row['classification_review_mask']] = row['classification_review_sha256']
    print(f'[plan] YOLOv8n local checkpoint -> Arrow one class; {len(manifest["images"])} images; '
          f'{args.epochs} epochs CPU; validation disabled', flush=True)
    if not args.execute:
        return
    output.mkdir(parents=True, exist_ok=args.resume or args.finalize_only)
    # Keep app settings, fonts and plotting cache in this run; no downloads or
    # user-global settings changes. DejaVu is a local substitute for plotting.
    config_dir = output/'ultralytics_config'
    config_dir.mkdir(exist_ok=args.resume or args.finalize_only)
    shutil.copyfile('/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf', config_dir/'Arial.ttf')
    os.environ['YOLO_CONFIG_DIR'] = str(config_dir)
    os.environ['MPLCONFIGDIR'] = str(output/'matplotlib_config')
    os.environ['YOLO_OFFLINE'] = 'true'
    import torch
    import ultralytics
    from ultralytics import YOLO
    from ultralytics.models.yolo.detect import DetectionTrainer
    from ultralytics.utils import SETTINGS
    from ultralytics.utils import callbacks
    from ultralytics.utils import checks

    SETTINGS.update({k: False for k in ['sync', 'hub', 'wandb', 'comet', 'clearml', 'mlflow',
                                      'neptune', 'dvc', 'raytune', 'tensorboard'] if k in SETTINGS})
    checks.check_pip_update_available = lambda *a, **kw: None
    callbacks.add_integration_callbacks = lambda *a, **kw: None

    class PilotDetectionTrainer(DetectionTrainer):
        def save_metrics(self, metrics):
            # Exclude library placeholder validation zeros from training CSVs.
            super().save_metrics({key: value for key, value in metrics.items()
                                  if key.startswith('train/') or key.startswith('lr/')})

        def save_model(self):
            super().save_model()
            # Library can write best.pt when both fitness values are None,
            # even with validation disabled. Keep only the completed epoch.
            if self.best.exists():
                self.best.unlink()

        def validate(self):
            # Library still requests validation on the last epoch with val=False.
            # Returning a constant stops training-set AP from being presented as
            # validation and prevents a validation-selected best checkpoint.
            self.metrics = {}
            self.best_fitness = None
            return {}, 0.0

        def final_eval(self):
            # Preserve last.pt optimizer state; no final val on train aliases.
            if self.best.exists():
                self.best.unlink()
            self.metrics = {}

    torch.set_num_threads(2)
    counter = {'optimizer_steps': 0}

    def on_batch_end(trainer):
        if not getattr(trainer, '_song_optimizer_wrapped', False):
            original_step = trainer.optimizer_step

            def counted_step():
                original_step()
                counter['optimizer_steps'] += 1

            trainer.optimizer_step = counted_step
            trainer._song_optimizer_wrapped = True
        if sparse:
            sys.path.insert(0, str(ROOT))
            from src.models.sparse_arrow_yolo import SparseArrowV8Loss
            trainer.model.criterion = SparseArrowV8Loss(trainer.model, dataset, args.imgsz)

    def save_run_status(trainer):
        (output/'status.json').write_text(json.dumps({
            'status': 'training', 'epochs_completed': trainer.epoch+1,
            'total_epochs': args.epochs, 'optimizer_steps_this_invocation': counter['optimizer_steps'],
            'last_checkpoint': str(checkpoint), 'validation_enabled': False,
        }, ensure_ascii=False, indent=2)+'\n')

    model = YOLO(str(checkpoint if args.resume else weights))
    if args.resume:
        saved = model.ckpt
        if saved.get('optimizer') is None or saved.get('epoch', -1) >= args.epochs-1:
            parser.error('Checkpoint is completed or has no recoverable optimizer')
        if Path(saved['train_args']['data']).resolve() != dataset/'data.yaml' or saved['train_args']['epochs'] != args.epochs:
            parser.error('Resume dataset or total epochs differs')
    model.add_callback('on_train_start', on_batch_end)
    model.add_callback('on_model_save', save_run_status)
    if not args.finalize_only:
        provenance = {'source_sha256_at_launch': hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
                      'sparse_loss_source_sha256': hashlib.sha256((ROOT/'src/models/sparse_arrow_yolo.py').read_bytes()).hexdigest() if sparse else None,
                      'pretrained_sha256': hashlib.sha256(weights.read_bytes()).hexdigest(),
                      'dataset_manifest_sha256': hashlib.sha256((dataset/'manifest.json').read_bytes()).hexdigest(),
                      'requested_epochs': args.epochs, 'resumed': args.resume,
                      'input_hashes': input_hashes, 'validation_enabled': False}
        launch_file = output/('resume_launch.json' if args.resume else 'launch.json')
        if launch_file.exists():
            parser.error('Launch provenance already exists; use a separate run for repeated resumes')
        launch_file.write_text(json.dumps(provenance, ensure_ascii=False, indent=2)+'\n')
    started = time.monotonic()
    if not args.finalize_only:
        model.train(trainer=PilotDetectionTrainer, resume=args.resume, data=str(dataset/'data.yaml'), project=str(output), name='train',
                epochs=args.epochs, imgsz=args.imgsz, batch=4, nbs=4, device='cpu', workers=0,
                pretrained=True, optimizer='AdamW', lr0=args.lr, lrf=.1, warmup_epochs=args.warmup_epochs,
                warmup_bias_lr=.01, freeze=args.freeze,
                patience=0, amp=False, plots=False, val=False, save=True, exist_ok=False,
                cache=False, seed=666, deterministic=True,
                mosaic=0.0, mixup=0.0, copy_paste=0.0, flipud=0.0, fliplr=0.0,
                degrees=0.0, shear=0.0, perspective=0.0, translate=0.0 if sparse else .1,
                scale=0.0 if sparse else args.scale,
                hsv_h=0.0, hsv_s=.1, hsv_v=.2, close_mosaic=0)
    if not checkpoint.is_file():
        raise RuntimeError('Training did not create last.pt')
    for relative, digest in input_hashes.items():
        if hashlib.sha256((dataset/relative).read_bytes()).hexdigest() != digest:
            raise RuntimeError('Input dataset changed during training')
    # Older library runs wrote placeholder val columns before validation was
    # disabled. Parse only epoch and training losses, never infer AP from zeros.
    rows, duplicate_epoch_rows = completed_training_rows(output/'train/results.csv', args.epochs)
    if len(rows) != args.epochs or (not args.finalize_only and counter['optimizer_steps'] <= 0):
        raise RuntimeError('Incomplete epoch/optimizer update evidence')
    # Verify independent loading as an Arrow detector, preserving the old models.
    reloaded = YOLO(str(checkpoint))
    if reloaded.names != {0: 'Arrow'}:
        raise RuntimeError('Saved detector class mapping differs')
    saved = reloaded.ckpt
    completed_epoch = saved.get('epoch', -1)+1
    optimizer_steps = {int(v['step']) for v in saved.get('optimizer', {}).get('state', {}).values() if 'step' in v}
    if completed_epoch != args.epochs or not optimizer_steps or max(optimizer_steps) <= 0:
        raise RuntimeError('Checkpoint has no completed training/optimizer evidence')
    if output.joinpath('train/weights/best.pt').exists():
        raise RuntimeError('Pilot must retain last.pt only, without a validation-selected best model')
    preprocessing = {'type': 'full_frame_area_resize_center_pad', 'imgsz': args.imgsz,
                     'fill': 114, 'manual_roi': None} if sparse else {'type': 'ultralytics_default', 'imgsz': args.imgsz}
    (output/'inference_preprocessing.json').write_text(json.dumps(preprocessing, indent=2)+'\n')
    report = {'schema': 'song_yolov8_arrow_pilot_training_v1', 'status': 'completed',
              'architecture': 'Ultralytics YOLOv8n detector', 'ultralytics': ultralytics.__version__,
              'torch': str(torch.__version__), 'device': 'cpu', 'epochs_completed': len(rows),
              'optimizer_steps_this_invocation': counter['optimizer_steps'] if not args.finalize_only else 0,
              'optimizer_step_values_recorded_in_checkpoint': sorted(optimizer_steps),
              'resumed': args.resume, 'report_finalization_only': args.finalize_only,
              'duplicate_epoch_rows_from_interrupted_resume': duplicate_epoch_rows,
              'elapsed_seconds_this_invocation': round(time.monotonic()-started, 2),
              'pretrained_weights': str(weights), 'pretrained_sha256': hashlib.sha256(weights.read_bytes()).hexdigest(),
              'training_settings': saved['train_args'],
              'sparse_background_loss': sparse,
              'classification_review': manifest.get('classification_review'),
              'classification_padding_content_bounds': manifest.get('classification_padding_content_bounds'),
              'sparse_loss_source_sha256': hashlib.sha256((ROOT/'src/models/sparse_arrow_yolo.py').read_bytes()).hexdigest() if sparse else None,
              'sparse_loss_training_calls': model.trainer.model.criterion.calls if sparse and not args.finalize_only else None,
              'dataset': str(dataset), 'dataset_manifest_sha256': hashlib.sha256((dataset/'manifest.json').read_bytes()).hexdigest(),
              'reporting_code_sha256': hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
              'input_hashes': input_hashes, 'input_files_unchanged': True,
              'checkpoint': 'train/weights/last.pt', 'checkpoint_sha256': hashlib.sha256(checkpoint.read_bytes()).hexdigest(),
              'checkpoint_reload_passed': True, 'validation_disabled': True, 'independent_validation_images': 0,
              'validation_metrics': None, 'best_checkpoint_selected_by_validation': False,
              'first_training_losses': {k: v for k, v in rows[0].items() if k.startswith('train/')},
              'last_training_losses': {k: v for k, v in rows[-1].items() if k.startswith('train/')},
              'formal_training_ready': False,
              'inference_preprocessing': preprocessing,
              'limitations': [(f'{manifest["training_images"]} sparse full scenes, {manifest["arrow_box_count"]} labelled arrows; no independent accuracy.' if sparse else
                               'Five original complete-arrow tiles and ten background tiles; no independent accuracy.'),
                              'Detector is one Arrow class; four direction combinations are not predicted by this detector.',
                              ('Only explicitly reviewed detection/background footprints and official positive assignments receive classification gradients.' if sparse else
                               'Local tile scale/context differs from full images; whole-image tests required.'),
                              'No unknown full-image regions used as negative labels.']}
    (output/'report.json').write_text(json.dumps(report, ensure_ascii=False, indent=2)+'\n')
    (output/'status.json').write_text(json.dumps({'status': 'completed', 'epochs_completed': completed_epoch,
        'recorded_optimizer_steps': sorted(optimizer_steps), 'validation_enabled': False,
        'checkpoint_sha256': report['checkpoint_sha256']}, ensure_ascii=False, indent=2)+'\n')
    print(json.dumps({k: report[k] for k in ['epochs_completed', 'optimizer_steps_this_invocation', 'elapsed_seconds_this_invocation',
                                          'checkpoint_reload_passed', 'validation_disabled']}, indent=2), flush=True)
    print('[output]', output, flush=True)


if __name__ == '__main__':
    main()
