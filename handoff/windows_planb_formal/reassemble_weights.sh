#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"

cat outputs/three_class/yolo/yolov8s_3class_1024_amp_seed666/weights/best.pt.part* > outputs/three_class/yolo/yolov8s_3class_1024_amp_seed666/weights/best.pt
cat external/OpenPCDet/output/custom_models/song_pointpillar_pillar012_b/scratch80_bs2_amp_seed666/ckpt/checkpoint_epoch_80.pth.part* > external/OpenPCDet/output/custom_models/song_pointpillar_pillar012_b/scratch80_bs2_amp_seed666/ckpt/checkpoint_epoch_80.pth

echo "49bf6bcc1a8560cc4a27ca59f42cf36e6c54a9206bf2a0dd77db6c018781e729  outputs/three_class/yolo/yolov8s_3class_1024_amp_seed666/weights/best.pt" | sha256sum -c -
echo "294f5c7e0cab65b9abd616321f65b92e8fdf3b689e977d5cabdc3b61aa9a8f65  external/OpenPCDet/output/custom_models/song_pointpillar_pillar012_b/scratch80_bs2_amp_seed666/ckpt/checkpoint_epoch_80.pth" | sha256sum -c -
echo "All weights reassembled and verified successfully."
