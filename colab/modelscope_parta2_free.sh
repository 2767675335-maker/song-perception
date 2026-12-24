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
GIT_BRANCH="${GIT_BRANCH:-exp/kitti-fine-voxel-3d-ped}"
BATCH_SIZE="${BATCH_SIZE:-4}"
MAX_LR="${MAX_LR:-0.003}"
WORKERS="${WORKERS:-4}"
EPOCHS="${EPOCHS:-80}"

REPO_DIR="$WORK/song"
if [ ! -d "$REPO_DIR/.git" ]; then
  git clone --depth 1 -b "$GIT_BRANCH" https://github.com/2767675335-maker/song-perception.git "$REPO_DIR" \
    || git clone --depth 1 -b "$GIT_BRANCH" https://ghfast.top/https://github.com/2767675335-maker/song-perception.git "$REPO_DIR"
else
  git -C "$REPO_DIR" fetch origin "$GIT_BRANCH" \
    || git -C "$REPO_DIR" fetch "https://ghfast.top/https://github.com/2767675335-maker/song-perception.git" "$GIT_BRANCH"
  git -C "$REPO_DIR" checkout -B "$GIT_BRANCH" FETCH_HEAD
fi
echo "Repo dir ready: $REPO_DIR (branch=$GIT_BRANCH, commit=$(git -C "$REPO_DIR" rev-parse --short HEAD))"

ENV_DIR="$WORK/song_env"
ENV_OK=0
if [ -x "$ENV_DIR/bin/python" ]; then
  if "$ENV_DIR/bin/python" -c "import torch, spconv.pytorch; assert torch.cuda.is_available(); from pcdet.models.detectors import __all__ as det_all; assert det_all['PartA2Net'] is not None; from pcdet.ops.roiaware_pool3d import roiaware_pool3d_utils; assert hasattr(roiaware_pool3d_utils, 'RoIAwarePool3d'); from pcdet.models.dense_heads.point_intra_part_head import PointIntraPartOffsetHead; assert PointIntraPartOffsetHead is not None; from pcdet.datasets.kitti.kitti_object_eval_python import eval as kitti_eval" 2>/dev/null; then
    ENV_OK=1
    echo "Existing $ENV_DIR verified OK for PartA2Net."
  fi
fi

if [ "$ENV_OK" -eq 0 ]; then
  if [ ! -x "$ENV_DIR/bin/python" ]; then
    echo "=== Installing Miniconda3-py310 (Tsinghua mirror) ==="
    curl -fsSL --retry 3 -o /tmp/miniconda.sh https://mirrors.tuna.tsinghua.edu.cn/anaconda/miniconda/Miniconda3-py310_24.9.2-0-Linux-x86_64.sh
    bash /tmp/miniconda.sh -b -u -p "$ENV_DIR"
    rm -f /tmp/miniconda.sh
  fi
  if [ ! -x "$ENV_DIR/bin/nvcc" ] || { [ ! -f "$ENV_DIR/include/cuda.h" ] && [ ! -f "$ENV_DIR/targets/x86_64-linux/include/cuda.h" ]; }; then
    echo "=== Installing CUDA 12.4 toolkit (incl. cuda-driver-dev for cuda.h) ==="
    "$ENV_DIR/bin/conda" install -y -q --override-channels \
      -c https://mirrors.tuna.tsinghua.edu.cn/anaconda/cloud/conda-forge \
      cuda-nvcc=12.4.* cuda-cudart-dev=12.4.* cuda-driver-dev=12.4.* cuda-libraries-dev=12.4.* cuda-cccl=12.4.* \
      || "$ENV_DIR/bin/conda" install -y -q -c nvidia/label/cuda-12.4.1 -c conda-forge \
      cuda-nvcc cuda-cudart-dev cuda-driver-dev cuda-libraries-dev cuda-cccl
  fi
  if ! "$ENV_DIR/bin/python" -c "import torch, spconv.pytorch" 2>/dev/null; then
    "$ENV_DIR/bin/pip" install -q -i https://pypi.tuna.tsinghua.edu.cn/simple uv
    if ! "$ENV_DIR/bin/uv" pip install --python "$ENV_DIR/bin/python" \
      -f https://mirrors.aliyun.com/pytorch-wheels/cu124/ \
      --index-url https://pypi.tuna.tsinghua.edu.cn/simple \
      torch==2.5.1+cu124 torchvision==0.20.1+cu124; then
      if ! "$ENV_DIR/bin/uv" pip install --python "$ENV_DIR/bin/python" \
        --index-url https://mirrors.nju.edu.cn/pytorch/whl/cu124 \
        --extra-index-url https://pypi.tuna.tsinghua.edu.cn/simple \
        --index-strategy unsafe-best-match \
        torch==2.5.1 torchvision==0.20.1; then
        "$ENV_DIR/bin/uv" pip install --python "$ENV_DIR/bin/python" \
          --index-url https://download.pytorch.org/whl/cu124 \
          torch==2.5.1 torchvision==0.20.1
      fi
    fi
    "$ENV_DIR/bin/uv" pip install --python "$ENV_DIR/bin/python" \
      -i https://pypi.tuna.tsinghua.edu.cn/simple \
      spconv-cu124 numpy==1.26.4 numba==0.60.0 easydict pyyaml tqdm scikit-image \
      tensorboardX SharedArray kornia==0.6.12 pyquaternion scipy matplotlib \
      opencv-python-headless ninja "setuptools<70"
  fi

  export CUDA_HOME="$ENV_DIR"
  export PATH="$ENV_DIR/bin:$PATH"
  export CPATH="$ENV_DIR/targets/x86_64-linux/include:$ENV_DIR/include:${CPATH:-}"
  export CPLUS_INCLUDE_PATH="$ENV_DIR/targets/x86_64-linux/include:$ENV_DIR/include:${CPLUS_INCLUDE_PATH:-}"
  export LIBRARY_PATH="$ENV_DIR/targets/x86_64-linux/lib:$ENV_DIR/lib:${LIBRARY_PATH:-}"
  cd "$REPO_DIR/external/OpenPCDet"
  "$ENV_DIR/bin/python" setup.py develop --no-deps
  "$ENV_DIR/bin/python" -c "import torch, spconv.pytorch; assert torch.cuda.is_available(); from pcdet.models.detectors import __all__ as det_all; _ = det_all['PartA2Net']; from pcdet.ops.roiaware_pool3d import roiaware_pool3d_utils; assert hasattr(roiaware_pool3d_utils, 'RoIAwarePool3d'); from pcdet.models.dense_heads.point_intra_part_head import PointIntraPartOffsetHead; assert PointIntraPartOffsetHead is not None; from pcdet.datasets.kitti.kitti_object_eval_python import eval as kitti_eval; print('VERIFY_PARTA2_ENV_OK', torch.__version__, torch.cuda.get_device_name(0))"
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
  WORK_AVAIL_GB=$(df -BG "$WORK" | awk 'NR==2{gsub("G","",$4); print $4}')
  if [ "${WORK_AVAIL_GB:-0}" -ge 35 ]; then
    KITTI_RAW="$WORK/kitti_raw"
  else
    KITTI_RAW="/tmp/kitti_raw"
  fi
  echo "Preparing KITTI raw data under $KITTI_RAW (work free=${WORK_AVAIL_GB:-?}G)"
  if [ ! -e "$KITTI_RAW/training/velodyne/000000.bin" ]; then
    apt-get update -qq && DEBIAN_FRONTEND=noninteractive apt-get install -y -qq aria2 || true
    mkdir -p "$KITTI_RAW"
    cd "$KITTI_RAW"
    for f in data_object_calib.zip data_object_label_2.zip data_object_velodyne.zip; do
      if [ ! -f "$f" ] || [ -f "$f.aria2" ]; then
        if command -v aria2c >/dev/null 2>&1; then
          aria2c -x 16 -s 16 -k 16M -c --summary-interval=20 -o "$f" "https://s3.eu-central-1.amazonaws.com/avg-kitti/$f"
        else
          curl -fL -C - --retry 3 -o "$f" "https://s3.eu-central-1.amazonaws.com/avg-kitti/$f"
        fi
      fi
    done
    unzip -q -o data_object_calib.zip
    unzip -q -o data_object_label_2.zip
    unzip -q -o data_object_velodyne.zip
    rm -f data_object_calib.zip data_object_label_2.zip data_object_velodyne.zip
  fi
  mkdir -p "$DATA_TR"
  ln -sfn "$KITTI_RAW/training/velodyne" "$DATA_TR/velodyne"
  ln -sfn "$KITTI_RAW/training/calib" "$DATA_TR/calib"
  ln -sfn "$KITTI_RAW/training/label_2" "$DATA_TR/label_2"
fi

"$ENV_DIR/bin/python" "$REPO_DIR/tools/rebuild_kitti_gt_database.py"
GT_COUNT=$(find "$REPO_DIR/data/processed/kitti_three_class_seed666/gt_database" -maxdepth 1 -name '*.bin' | wc -l)
echo "gt_database .bin count: $GT_COUNT"
test "$GT_COUNT" -eq 22128

OUT_DIR="$WORK/outputs/painted_parta2_free_u1_seed666"
mkdir -p "$OUT_DIR/ckpt"
if [ -f "$OUT_DIR/ckpt/latest.pth" ]; then
  echo "Resuming Part-A2-Free from $OUT_DIR/ckpt/latest.pth"
else
  echo "Starting fresh Part-A2-Free training in $OUT_DIR"
fi

cd "$REPO_DIR"
exec "$ENV_DIR/bin/python" -u "$REPO_DIR/tools/train_painted_voxel_rcnn.py" \
  --config "$REPO_DIR/configs/painted_parta2_free_3class_u1.yaml" \
  --out-dir "$OUT_DIR" \
  --epochs "$EPOCHS" \
  --seed 666 \
  --batch-size "$BATCH_SIZE" \
  --max-lr "$MAX_LR" \
  --workers "$WORKERS" \
  --save-milestones 20,40,60,70,75,80 \
  --eval-milestones 40,60,70,80 \
  2>&1 | tee -a "$OUT_DIR/train.log"
