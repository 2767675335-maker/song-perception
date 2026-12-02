#!/bin/bash
cd /home/sti/桌面/Song
source scripts/activate_song.sh
CK=external/OpenPCDet/output/custom_models/song_pointpillar_car/thesis_pp_car/ckpt
for e in 5 10 15 20 25 30 35 40 45 50 55 60 65 70 75; do
  echo "=== epoch $e $(date)"
  python scripts/eval_pointpillars.py --workers 0 --execute --checkpoint $CK/checkpoint_epoch_$e.pth --eval-tag epoch_sweep || echo "FAILED epoch $e"
done
echo ALLDONE
