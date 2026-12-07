"""Inputs for Song's verified three-class detection entry points."""
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
CLASSES = ('Car', 'Pedestrian', 'Cyclist')
DATA = ROOT / 'data/processed/kitti_three_class_seed666'
POINTPILLARS_CONFIG = ROOT / 'external/OpenPCDet/tools/cfgs/custom_models/song_pointpillar_three_class.yaml'
POINTPILLARS_RUN = ROOT / 'external/OpenPCDet/output/custom_models/song_pointpillar_three_class/three_class_seed666'
POINTPILLARS_WEIGHTS = POINTPILLARS_RUN / 'ckpt/checkpoint_epoch_80.pth'
POINTPILLARS_VAL = POINTPILLARS_RUN / 'eval/eval_with_train/epoch_80/val/result.pkl'
YOLO_WEIGHTS = ROOT / 'outputs/three_class/yolo/yolov8n_3class_drive_seed666/weights/best.pt'
YOLO_IMAGE_SIZE = 768
