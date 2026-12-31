#!/usr/bin/env bash
# Create the CUDA training environment in the folder given as the first argument.
#
# k2 is compiled for one exact PyTorch build, so Kaggle's own PyTorch, which changes without
# notice, cannot be used.
set -euo pipefail
VENV=${1:?Usage: setup_gpu.sh VENV_DIR}
TORCH=2.8.0
CUDA=12.6
K2=1.24.4.dev20261124
PYTHON=3.12

command -v uv >/dev/null || pip install --quiet uv
uv venv --quiet --python "$PYTHON" "$VENV"
export VIRTUAL_ENV=$VENV
uv pip install --quiet "torch==$TORCH" "torchaudio==$TORCH" \
  --index-url "https://download.pytorch.org/whl/cu${CUDA/./}"

wheel="k2-$K2+cuda$CUDA.torch$TORCH-cp${PYTHON/./}"
url=$(curl -fsSL https://k2-fsa.github.io/k2/cuda.html \
  | sed 's/%2B/+/g' | grep -oE 'https://[^"<> ]+\.whl' | grep -F "/$wheel" | grep -m1 x86_64)
uv pip install --quiet "k2 @ ${url/+/%2B}" "numba-cuda[cu12]" -e ".[train]"

# Fail here, not an hour later, if the loss cannot be compiled for the GPU.
"$VENV/bin/python" - <<'PY'
import k2, numba, torch
from numba import cuda

assert torch.cuda.is_available(), "No GPU"
print(f"torch {torch.__version__}, k2 {k2.__dev_version__}, numba {numba.__version__}")
print(f"{torch.cuda.device_count()} x {torch.cuda.get_device_name(0)}")


@cuda.jit
def add_one(x):
    x[cuda.grid(1)] += 1


x = cuda.to_device(__import__("numpy").zeros(4))
add_one[1, 4](x)
assert x.copy_to_host().sum() == 4
print("GPU kernels compile")
PY
