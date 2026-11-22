#!/usr/bin/env bash
set -euo pipefail
TASK_ROOT="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$TASK_ROOT"
if [[ -z "${CUDA_HOME:-}" ]]; then
  if [[ -x /usr/local/cuda-12.1/bin/nvcc ]]; then
    export CUDA_HOME=/usr/local/cuda-12.1
  elif command -v nvcc >/dev/null 2>&1; then
    export CUDA_HOME="$(dirname "$(dirname "$(readlink -f "$(command -v nvcc)")")")"
  else
    export CUDA_HOME=/usr/local/cuda
  fi
fi
export PATH="$CUDA_HOME/bin:$HOME/.local/bin:$PATH"
if [[ ! -x .venv-qwen35/bin/python ]]; then
  uv venv --python 3.11 .venv-qwen35
  uv pip install --index-strategy unsafe-best-match --python .venv-qwen35/bin/python -r requirements/qwen35.txt
fi
export FLASHDECODING_PYTHON="$TASK_ROOT/.venv-qwen35/bin/python"
export TORCH_EXTENSIONS_DIR="$TASK_ROOT/.cache/qwen35/extensions"
export TORCHINDUCTOR_CACHE_DIR="$TASK_ROOT/.cache/qwen35/inductor"
exec "$FLASHDECODING_PYTHON" scripts/run_pipeline.py --model qwen35 --gpu 1 "$@"
