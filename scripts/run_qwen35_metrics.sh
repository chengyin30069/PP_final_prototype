#!/usr/bin/env bash
set -euo pipefail
TASK_ROOT="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$TASK_ROOT"
export PATH="$TASK_ROOT/.venv-qwen35/bin:/usr/local/cuda-12.2/bin:$HOME/.local/bin:$PATH"
export CUDA_HOME="${CUDA_HOME:-/usr/local/cuda-12.2}"
if [[ ! -x .venv-qwen35/bin/python ]]; then bash scripts/setup_qwen35_env.sh; fi
export FLASHDECODING_PYTHON="$TASK_ROOT/.venv-qwen35/bin/python"
export TORCH_EXTENSIONS_DIR="$TASK_ROOT/.cache/qwen35/extensions"
export TORCHINDUCTOR_CACHE_DIR="$TASK_ROOT/.cache/qwen35/inductor"
exec "$FLASHDECODING_PYTHON" scripts/run_t4_metrics.py \
  --profile full --gpu 1 --model Qwen/Qwen3.5-4B \
  --model-revision 851bf6e806efd8d0a36b00ddf55e13ccb7b8cd0a \
  --seq-lens 128 256 512 1024 2048 4096 8192 16384 \
  --outdir results/runs/qwen35_speed_quality_gpu1 --skip-tests "$@"
