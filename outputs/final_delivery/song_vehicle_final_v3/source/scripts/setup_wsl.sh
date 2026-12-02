#!/usr/bin/env bash
set -euo pipefail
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
  conda create -y -n song --override-channels -c conda-forge python=3.10 pip
fi
conda install -y -n song --override-channels -c nvidia/label/cuda-12.4.1 -c conda-forge cuda-toolkit=12.4.1
conda activate song
export CUDA_HOME="$CONDA_PREFIX"
export PATH="$CUDA_HOME/bin:$PATH"
export LD_LIBRARY_PATH="$CUDA_HOME/lib:$CUDA_HOME/lib64:${LD_LIBRARY_PATH:-}"
export MAX_JOBS="${MAX_JOBS:-2}"
python -m pip install pip==24.3.1 setuptools==75.6.0 wheel==0.45.1 ninja==1.11.1.3
python -m pip install torch==2.5.1 torchvision==0.20.1 --index-url https://download.pytorch.org/whl/cu124
python -c 'import torch; assert torch.cuda.is_available(), "CUDA 不可用，请检查 Windows NVIDIA 驱动和 WSL2"; assert torch.cuda.get_device_capability()[0] < 10, "此默认环境面向 RTX 20/30/40 系列；RTX 50/更新显卡需要 CUDA 12.8+ 环境，见文档"; print(torch.cuda.get_device_name())'
python -m pip install -r requirements-train.txt
(cd external/OpenPCDet && python -m pip install -v --no-build-isolation --no-deps -e .)
python tools/check_training_environment.py
mkdir -p outputs
python -m pip freeze > outputs/environment-wsl-freeze.txt
printf '\n环境安装完成。以后进入环境：\nsource "$(conda info --base)/etc/profile.d/conda.sh"\nconda activate song\nexport CUDA_HOME="$CONDA_PREFIX"\nexport PATH="$CUDA_HOME/bin:$PATH"\n接下来：bash scripts/prepare_training.sh\n'
