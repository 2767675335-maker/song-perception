#!/usr/bin/env bash
set -euo pipefail
# Per-process settings only; never change ~/.condarc or pip config.
FORGE_CHANNEL="${SONG_CONDA_FORGE_CHANNEL:-https://mirrors.tuna.tsinghua.edu.cn/anaconda/cloud/conda-forge}"
CUDA_CHANNEL="${SONG_CUDA_CHANNEL:-https://conda.anaconda.org/nvidia/label/cuda-12.4.1}"
PIP_CHANNEL="${SONG_PIP_INDEX_URL:-https://mirrors.tuna.tsinghua.edu.cn/pypi/web/simple}"
TORCH_CHANNEL="${SONG_TORCH_INDEX_URL:-https://download.pytorch.org/whl/cu124}"
export CONDA_REMOTE_CONNECT_TIMEOUT_SECS=20
export CONDA_REMOTE_READ_TIMEOUT_SECS=90
export CONDA_REMOTE_MAX_RETRIES=5
export CONDA_NUMBER_CHANNEL_NOTICES=0
export PIP_DEFAULT_TIMEOUT=120
export PIP_RETRIES=5
printf '[network] conda-forge: %s\n[network] pip: %s\n' "$FORGE_CHANNEL" "$PIP_CHANNEL"
PROJECT_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$PROJECT_ROOT"
if [[ "$(uname -s)" != Linux ]]; then
  echo '请在 WSL2 Ubuntu 或 Linux 中运行'; exit 1
fi
nvidia-smi
if ! command -v gcc >/dev/null || ! command -v curl >/dev/null; then
  echo '请先按 docs/windows_training.md 安装 Ubuntu 系统依赖'; exit 1
fi
if ! command -v conda >/dev/null 2>&1; then
  if [[ ! -f "$HOME/miniforge3/etc/profile.d/conda.sh" ]]; then
    installer_dir="$(mktemp -d)"
    curl -fL --retry 3 https://github.com/conda-forge/miniforge/releases/latest/download/Miniforge3-Linux-x86_64.sh -o "$installer_dir/miniforge.sh"
    curl -fL --retry 3 https://github.com/conda-forge/miniforge/releases/latest/download/Miniforge3-Linux-x86_64.sh.sha256 -o "$installer_dir/checksum"
    expected_sha="$(cut -d ' ' -f 1 "$installer_dir/checksum")"
    actual_sha="$(sha256sum "$installer_dir/miniforge.sh" | cut -d ' ' -f 1)"
    [[ "$expected_sha" == "$actual_sha" ]] || { echo 'Miniforge 校验失败'; exit 1; }
    bash "$installer_dir/miniforge.sh" -b -p "$HOME/miniforge3"
    rm -rf "$installer_dir"
  fi
  source "$HOME/miniforge3/etc/profile.d/conda.sh"
else
  source "$(conda info --base)/etc/profile.d/conda.sh"
fi
if ! conda run -n song python --version >/dev/null 2>&1; then
  conda create -y -n song --override-channels -c "$FORGE_CHANNEL" python=3.10 pip
fi
conda activate song
# Avoid an online Conda solve on restart when CUDA 12.4 is already complete.
if python "$PROJECT_ROOT/tools/check_cuda_development.py" --prefix "$CONDA_PREFIX"; then
  echo '[cuda] 已安装CUDA 12.4开发组件，跳过Conda联网安装'
else
  echo '[cuda] 安装CUDA 12.4编译器、运行时开发头文件和CCCL'
  conda install -y -n song --override-channels -c "$CUDA_CHANNEL" -c "$FORGE_CHANNEL" \
    cuda-nvcc=12.4 cuda-cudart-dev=12.4 cuda-driver-dev=12.4 cuda-cccl=12.4
  python "$PROJECT_ROOT/tools/check_cuda_development.py" --prefix "$CONDA_PREFIX"
fi
export CUDA_HOME="$CONDA_PREFIX"
export PATH="$CUDA_HOME/bin:$PATH"
export LD_LIBRARY_PATH="$CUDA_HOME/lib:$CUDA_HOME/lib64:${LD_LIBRARY_PATH:-}"
export MAX_JOBS="${MAX_JOBS:-1}"
python -m pip install --index-url "$PIP_CHANNEL" pip==24.3.1 setuptools==75.6.0 wheel==0.45.1 ninja==1.11.1.3
python -m pip install torch==2.5.1 torchvision==0.20.1 --index-url "$TORCH_CHANNEL"
python -c 'import torch; assert torch.cuda.is_available(), "CUDA 不可用，请检查 Windows NVIDIA 驱动和 WSL2"; assert torch.cuda.get_device_capability()[0] < 10, "当前环境不支持此GPU架构，请停止并单独配置兼容的CUDA与PyTorch"; print(torch.cuda.get_device_name())'
python -m pip install --index-url "$PIP_CHANNEL" -r requirements-train.txt
# PyTorch's vendor wheels already supply CUDA math runtime libraries and headers.
# Expose those headers when compiling PointNet2 ops (ATen/cuda/CUDAContext.h).
VENDOR_INCLUDE_PATHS="$(python - <<'INCLUDES'
from pathlib import Path
import site
paths = []
for folder in site.getsitepackages():
    paths.extend(str(p) for p in sorted((Path(folder) / 'nvidia').glob('*/include')) if p.is_dir())
if not paths:
    raise SystemExit('缺少PyTorch的NVIDIA头文件，请检查torch CUDA版安装是否完整')
print(':'.join(paths))
INCLUDES
)"
export CPATH="$CUDA_HOME/include:$VENDOR_INCLUDE_PATHS${CPATH:+:$CPATH}"
nvcc --version
python - <<'HEADERS'
import os
from pathlib import Path
paths = [Path(p) for p in os.environ['CPATH'].split(':') if p]
for name in ['cuda.h', 'cuda_runtime.h', 'cublas_v2.h', 'cusparse.h', 'cusolverDn.h', 'curand_kernel.h']:
    found = next((p / name for p in paths if (p / name).is_file()), None)
    if found is None:
        raise SystemExit(f'编译所需头文件缺失: {name}')
    print('[header]', found)
HEADERS
(cd external/OpenPCDet && python -m pip install -v --no-build-isolation --no-deps -e .)
python tools/check_training_environment.py
mkdir -p outputs
python -m pip freeze > outputs/environment-wsl-freeze.txt
printf '\n环境安装完成。以后进入环境：\nsource "$(conda info --base)/etc/profile.d/conda.sh"\nconda activate song\nexport CUDA_HOME="$CONDA_PREFIX"\nexport PATH="$CUDA_HOME/bin:$PATH"\n接下来：bash scripts/prepare_training.sh\n'
