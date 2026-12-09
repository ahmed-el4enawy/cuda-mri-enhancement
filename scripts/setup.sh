#!/usr/bin/env bash
# Install dependencies. Uses PyCUDA when nvcc is available, otherwise CuPy (NVRTC).
set -euo pipefail
cd "$(dirname "$0")/.."
python -m pip install -r requirements.txt
if command -v nvcc >/dev/null 2>&1; then
    python -m pip install pycuda
else
    echo "nvcc not found - installing CuPy (CUDA 12, bundled toolkit headers)"
    python -m pip install "cupy-cuda12x[ctk]"
fi
