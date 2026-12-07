#!/bin/bash
set -uo pipefail
cd /home/sti/桌面/Song
CK=outputs/three_class/upgrade_v2/u1_pointpainting_pp012_bs2_amp_seed666/ckpt/checkpoint_epoch_80.pth
OUT=outputs/three_class/upgrade_v2/u1_val_fusion_yolo11m_1024
LOG=outputs/three_class/upgrade_v2/logs
PY=/home/sti/miniconda3/envs/song/bin/python
ST=$LOG/u1_auto_status.txt
mkdir -p "$LOG"
echo "waiting for checkpoint $(date)" > "$ST"
until [ -f "$CK" ]; do sleep 30; done
prev=-1
while true; do cur=$(stat -c %s "$CK"); if [ "$cur" = "$prev" ] && [ "$cur" -gt 40000000 ]; then break; fi; prev=$cur; sleep 20; done
sha256sum "$CK" > "$LOG/u1_ckpt.sha256"
echo "export started $(date)" >> "$ST"
"$PY" -B tools/evaluate_u1_val_fusion.py --stage export --out-dir "$OUT" > "$LOG/u1_export.log" 2>&1 || { echo "EXPORT_FAILED $(date)" >> "$ST"; exit 1; }
"$PY" - "$OUT/s1_car_cyc.json" >> "$ST" 2>&1 <<'PYEOF'
import json, sys
r = json.load(open(sys.argv[1]))['u1_pure_val']
exp = {'Car_3d': 79.2091, 'Ped_3d': 49.5633, 'Cyc_3d': 74.5698, 'mAP_3d': 67.7807}
bad = {k: (r[k], v) for k, v in exp.items() if abs(r[k] - v) > 0.10}
print('REPRO', {k: r[k] for k in exp}, 'BAD', bad)
sys.exit(1 if bad else 0)
PYEOF
if [ $? -ne 0 ]; then echo "REPRO_FAILED, stopped before fusion $(date)" >> "$ST"; exit 1; fi
echo "repro ok; train-refiner started $(date)" >> "$ST"
"$PY" -B tools/evaluate_u1_val_fusion.py --stage train-refiner --out-dir "$OUT" > "$LOG/u1_train_refiner.log" 2>&1 || { echo "TRAIN_REFINER_FAILED $(date)" >> "$ST"; exit 1; }
echo "eval-val started $(date)" >> "$ST"
"$PY" -B tools/evaluate_u1_val_fusion.py --stage eval-val --out-dir "$OUT" > "$LOG/u1_eval_val.log" 2>&1 || { echo "EVAL_VAL_FAILED $(date)" >> "$ST"; exit 1; }
echo "ALL_DONE $(date)" >> "$ST"
