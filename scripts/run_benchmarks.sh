#!/usr/bin/env bash
# Run all experiments. Usage: bash scripts/run_benchmarks.sh [--quick] [--tag NAME] [--sizes 256 512 ...]
set -euo pipefail
cd "$(dirname "$0")/.."
python benchmarks/run_benchmarks.py "$@"
