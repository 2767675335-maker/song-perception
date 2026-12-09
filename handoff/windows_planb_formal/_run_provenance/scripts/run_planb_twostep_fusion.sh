#!/usr/bin/env bash
set -euo pipefail
source /home/song/miniconda/etc/profile.d/conda.sh
conda activate song
export CUDA_HOME="$CONDA_PREFIX"
export PATH="$CUDA_HOME/bin:$PATH"
export LD_LIBRARY_PATH="/usr/lib/wsl/lib:$CUDA_HOME/lib:$CUDA_HOME/lib64:${LD_LIBRARY_PATH:-}"
export NUMBA_CUDA_DRIVER="/usr/lib/wsl/lib/libcuda.so.1"
cd /home/song/songui
python /mnt/c/Users/27676/.gemini/antigravity/brain/3d90c7d9-6b46-478e-a920-e9657c50818f/scratch/run_planb_twostep_fusion.py
