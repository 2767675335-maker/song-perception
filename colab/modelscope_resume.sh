#!/usr/bin/env bash
set -euo pipefail

WORK="/mnt/workspace"
if [ ! -d "$WORK" ] || [ ! -w "$WORK" ]; then
  WORK="$HOME"
fi
echo "Using workspace: $WORK"
df -h "$WORK" /tmp

GPU_NAME=$(nvidia-smi --query-gpu=name --format=csv,noheader | head -n 1 | xargs)
GPU_MEM=$(nvidia-smi --query-gpu=memory.total --format=csv,noheader | head -n 1 | xargs)
COMPUTE_CAP=$(nvidia-smi --query-gpu=compute_cap --format=csv,noheader | head -n 1 | xargs)
echo "Detected GPU: $GPU_NAME ($GPU_MEM, compute_cap=$COMPUTE_CAP)"

export TORCH_CUDA_ARCH_LIST="$COMPUTE_CAP"
BATCH_SIZE=4
MAX_LR=0.003
WORKERS=4

REPO_DIR="$WORK/song"
if [ ! -d "$REPO_DIR/.git" ]; then
  git clone --depth 1 https://github.com/2767675335-maker/song-perception.git "$REPO_DIR" \
    || git clone --depth 1 https://ghfast.top/https://github.com/2767675335-maker/song-perception.git "$REPO_DIR"
else
  git -C "$REPO_DIR" pull --ff-only || true
fi
echo "Repo HEAD: $(git -C "$REPO_DIR" rev-parse --short HEAD)"

ENV_DIR="$WORK/song_env"
ENV_OK=0
if [ -x "$ENV_DIR/bin/python" ]; then
  if "$ENV_DIR/bin/python" -c "import torch, spconv.pytorch; assert torch.cuda.is_available(); from pcdet.ops.pointnet2.pointnet2_stack import pointnet2_stack_cuda; from pcdet.models.detectors.pv_rcnn import PVRCNN; from pcdet.datasets.kitti.kitti_object_eval_python import eval as kitti_eval" 2>/dev/null; then
    ENV_OK=1
    echo "Existing $ENV_DIR verified OK."
  fi
fi

if [ "$ENV_OK" -eq 0 ]; then
  if [ ! -x "$ENV_DIR/bin/python" ]; then
    mkdir -p "$WORK/bin"
    if [ ! -x "$WORK/bin/micromamba" ]; then
      curl -Ls https://micro.mamba.pm/api/micromamba/linux-64/latest | tar -xvj -C "$WORK/bin" --strip-components=1 bin/micromamba
    fi
    "$WORK/bin/micromamba" create -y -p "$ENV_DIR" -c nvidia/label/cuda-12.4.1 -c conda-forge \
      python=3.10 pip cuda-nvcc cuda-cudart-dev cuda-libraries-dev cuda-cccl
    "$ENV_DIR/bin/pip" install -q uv
    "$ENV_DIR/bin/uv" pip install --python "$ENV_DIR/bin/python" \
      --index-url https://download.pytorch.org/whl/cu124 \
      torch==2.5.1 torchvision==0.20.1
    "$ENV_DIR/bin/uv" pip install --python "$ENV_DIR/bin/python" \
      spconv-cu124 numpy==1.26.4 numba==0.60.0 easydict pyyaml tqdm scikit-image \
      tensorboardX SharedArray kornia==0.6.12 pyquaternion scipy matplotlib \
      opencv-python-headless ninja "setuptools<70"
  fi
  export CUDA_HOME="$ENV_DIR"
  export PATH="$ENV_DIR/bin:$PATH"
  cd "$REPO_DIR/external/OpenPCDet"
  "$ENV_DIR/bin/python" setup.py develop --no-deps
  "$ENV_DIR/bin/python" -c "import torch, spconv.pytorch; assert torch.cuda.is_available(); from pcdet.ops.pointnet2.pointnet2_stack import pointnet2_stack_cuda; from pcdet.models.detectors.pv_rcnn import PVRCNN; from pcdet.datasets.kitti.kitti_object_eval_python import eval as kitti_eval; print('VERIFY_ENV_OK', torch.__version__, torch.cuda.get_device_name(0))"
fi

U8_DIR="$REPO_DIR/outputs/three_class/upgrade_v2/u1_uint8_labels"
if [ ! -d "$U8_DIR/velodyne_u8" ]; then
  mkdir -p "$U8_DIR"
  tar -xzf "$REPO_DIR/colab/assets/u1_uint8_labels_standard.tar.gz" -C "$U8_DIR"
fi

"$ENV_DIR/bin/python" - <<PY
import hashlib, pathlib
repo = pathlib.Path("$REPO_DIR")
root = repo / "outputs/three_class/upgrade_v2/u1_uint8_labels"
n_v = len(list((root / "velodyne_u8").glob("*.u8")))
n_g = len(list((root / "gt_database_u8").glob("*.u8")))
val_ids = [x.strip() for x in (repo / "data/processed/kitti_three_class_seed666/ImageSets/val.txt").read_text().splitlines() if x.strip()]
h = hashlib.sha256()
for vid in val_ids:
    h.update((root / "velodyne_u8" / f"{vid}.u8").read_bytes())
digest = h.hexdigest()
print(f"u1_counts: velodyne={n_v}, gt_db={n_g}, val_sha256={digest}")
assert n_v == 7481, n_v
assert n_g == 22128, n_g
assert digest == "f91f4903e02bf877b1e1a67ca9e6582597337bfbcdd3c4e19c2bfb260956d19b", digest
PY

DATA_TR="$REPO_DIR/data/processed/kitti_three_class_seed666/training"
if [ ! -e "$DATA_TR/velodyne/000000.bin" ]; then
  mkdir -p "$WORK/kitti_raw"
  cd "$WORK/kitti_raw"
  if command -v aria2c >/dev/null 2>&1; then
    aria2c -x 16 -s 16 -k 16M -c --summary-interval=20 -o data_object_calib.zip https://s3.eu-central-1.amazonaws.com/avg-kitti/data_object_calib.zip
    aria2c -x 16 -s 16 -k 16M -c --summary-interval=20 -o data_object_label_2.zip https://s3.eu-central-1.amazonaws.com/avg-kitti/data_object_label_2.zip
    aria2c -x 16 -s 16 -k 16M -c --summary-interval=20 -o data_object_velodyne.zip https://s3.eu-central-1.amazonaws.com/avg-kitti/data_object_velodyne.zip
  else
    curl -fL -C - --retry 3 -o data_object_calib.zip https://s3.eu-central-1.amazonaws.com/avg-kitti/data_object_calib.zip
    curl -fL -C - --retry 3 -o data_object_label_2.zip https://s3.eu-central-1.amazonaws.com/avg-kitti/data_object_label_2.zip
    curl -fL -C - --retry 3 -o data_object_velodyne.zip https://s3.eu-central-1.amazonaws.com/avg-kitti/data_object_velodyne.zip
  fi
  unzip -q -o data_object_calib.zip
  unzip -q -o data_object_label_2.zip
  unzip -q -o data_object_velodyne.zip
  rm -f data_object_calib.zip data_object_label_2.zip data_object_velodyne.zip
  mkdir -p "$DATA_TR"
  ln -sfn "$WORK/kitti_raw/training/velodyne" "$DATA_TR/velodyne"
  ln -sfn "$WORK/kitti_raw/training/calib" "$DATA_TR/calib"
  ln -sfn "$WORK/kitti_raw/training/label_2" "$DATA_TR/label_2"
fi

"$ENV_DIR/bin/python" "$REPO_DIR/tools/rebuild_kitti_gt_database.py"
GT_COUNT=$(find "$REPO_DIR/data/processed/kitti_three_class_seed666/gt_database" -maxdepth 1 -name '*.bin' | wc -l)
echo "gt_database .bin count: $GT_COUNT"
test "$GT_COUNT" -eq 22128

OUT_DIR="$WORK/painted_pv_rcnn_u1_seed666"
mkdir -p "$OUT_DIR/ckpt"
if [ ! -f "$OUT_DIR/ckpt/latest.pth" ]; then
  echo "============================================================"
  echo "[STOP] 未检测到断点权重: $OUT_DIR/ckpt/latest.pth"
  echo "请先把下载好的 latest.pth 上传到: $OUT_DIR/ckpt/latest.pth"
  echo "把 metrics_history.json 上传到: $OUT_DIR/metrics_history.json"
  echo "上传完成后再次运行本脚本即可从第 52 轮继续训练（避免从第 1 轮重跑）。"
  echo "============================================================"
  exit 2
fi

cd "$REPO_DIR"
exec "$ENV_DIR/bin/python" -u "$REPO_DIR/tools/train_painted_voxel_rcnn.py" \
  --config "$REPO_DIR/configs/painted_pv_rcnn_3class_u1.yaml" \
  --out-dir "$OUT_DIR" \
  --epochs 80 \
  --seed 666 \
  --batch-size "$BATCH_SIZE" \
  --max-lr "$MAX_LR" \
  --workers "$WORKERS" \
  --save-milestones 20,40,60,70,75,80 \
  --eval-milestones 40,60,70,80 \
  2>&1 | tee -a "$OUT_DIR/train.log"
