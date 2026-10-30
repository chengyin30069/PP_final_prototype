#!/usr/bin/env bash
set -euo pipefail
TASK_ROOT="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$TASK_ROOT"
export CUDA_HOME="${CUDA_HOME:-/usr/local/cuda-12.2}"
export PATH="$CUDA_HOME/bin:$HOME/.local/bin:$PATH"
if [[ ! -x .venv/bin/python ]]; then
  uv sync --locked
fi
export FLASHDECODING_PYTHON="$TASK_ROOT/.venv/bin/python"
export TORCH_EXTENSIONS_DIR="$TASK_ROOT/.cache/llama32/extensions"
export TORCHINDUCTOR_CACHE_DIR="$TASK_ROOT/.cache/llama32/inductor"
exec "$FLASHDECODING_PYTHON" scripts/run_pipeline.py --model llama32 --gpu 0 "$@"
