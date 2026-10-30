#!/usr/bin/env bash
set -euo pipefail
TASK_ROOT="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$TASK_ROOT"
export CUDA_HOME="${CUDA_HOME:-/usr/local/cuda-12.2}"
export PATH="$CUDA_HOME/bin:$HOME/.local/bin:$PATH"
if [[ ! -x .venv-qwen35/bin/python ]]; then
  uv venv --python 3.11 .venv-qwen35
  uv pip install --index-strategy unsafe-best-match --python .venv-qwen35/bin/python -r requirements/qwen35.txt
fi
export FLASHDECODING_PYTHON="$TASK_ROOT/.venv-qwen35/bin/python"
export TORCH_EXTENSIONS_DIR="$TASK_ROOT/.cache/qwen35/extensions"
export TORCHINDUCTOR_CACHE_DIR="$TASK_ROOT/.cache/qwen35/inductor"
exec "$FLASHDECODING_PYTHON" scripts/run_pipeline.py --model qwen35 --gpu 1 "$@"
