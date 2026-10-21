#!/usr/bin/env bash
set -euo pipefail
TASK_ROOT="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$TASK_ROOT"
export PATH="/usr/local/cuda-12.2/bin:$HOME/.local/bin:$PATH"
export CUDA_HOME="${CUDA_HOME:-/usr/local/cuda-12.2}"
if [[ ! -x .venv/bin/python ]]; then uv sync --locked; fi
exec .venv/bin/python scripts/run_quality.py --gpu 0 --outdir results/runs/qwen25_quality_gpu0 "$@"
