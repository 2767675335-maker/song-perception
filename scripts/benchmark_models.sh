#!/usr/bin/env bash
# 按顺序使用各自环境，避免同时占用GPU；只测速，不训练。
set -euo pipefail
SONG_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$SONG_ROOT"
if [[ $# -gt 1 ]] || [[ $# -eq 1 && "$1" != "--dry-run" ]]; then
  echo '用法: bash scripts/benchmark_models.sh [--dry-run]'
  exit 2
fi
SONG_BENCH_DRY=false
if [[ "${1:-}" == '--dry-run' ]]; then SONG_BENCH_DRY=true; fi
source scripts/activate_song.sh
SONG_BENCH_DIR="$SONG_ROOT/outputs/benchmark_comparison/$(date +%Y%m%d-%H%M%S-%N)"
SONG_PP_WEIGHTS="$SONG_ROOT/external/OpenPCDet/output/custom_models/song_pointpillar_car/thesis_pp_car/ckpt/checkpoint_epoch_80.pth"
SONG_PP_CONFIG="$SONG_ROOT/external/OpenPCDet/output/custom_models/song_pointpillar_car/thesis_pp_car/song_pointpillar_car.yaml"
SONG_YOLO_WEIGHTS="$SONG_ROOT/outputs/yolo/yolov8n_car_seed666/weights/last.pt"
SONG_BENCH_FLAGS=()
if ! $SONG_BENCH_DRY; then SONG_BENCH_FLAGS+=(--execute); fi
# 归档配置确保测的是原基线，不是center15实验。
python -u tools/benchmark_detection.py --model pointpillars --checkpoint "$SONG_PP_WEIGHTS" --model-config "$SONG_PP_CONFIG" --output "$SONG_BENCH_DIR/pointpillars" "${SONG_BENCH_FLAGS[@]}"
source scripts/activate_yolo.sh
python -u tools/benchmark_detection.py --model yolo --checkpoint "$SONG_YOLO_WEIGHTS" --output "$SONG_BENCH_DIR/yolo" "${SONG_BENCH_FLAGS[@]}"
if ! $SONG_BENCH_DRY; then
  python tools/compare_benchmarks.py "$SONG_BENCH_DIR/pointpillars/report.json" "$SONG_BENCH_DIR/yolo/report.json" --output "$SONG_BENCH_DIR/comparison.md"
  echo "[done] $SONG_BENCH_DIR/comparison.md"
else
  echo '[dry-run] 两套模型检查通过，未运行GPU；同100帧、预热10次、各重复3遍。'
fi
