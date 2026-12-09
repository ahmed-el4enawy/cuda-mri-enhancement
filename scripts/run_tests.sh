#!/usr/bin/env bash
# Run the full test suite (GPU tests are skipped automatically without a CUDA backend).
set -euo pipefail
cd "$(dirname "$0")/.."
python -m pytest tests -q "$@"
