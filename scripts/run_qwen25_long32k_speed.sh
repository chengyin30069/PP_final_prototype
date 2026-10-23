#!/usr/bin/env bash
set -euo pipefail
TASK_ROOT="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$TASK_ROOT"
export PATH="/usr/local/cuda-12.2/bin:$HOME/.local/bin:$PATH"
export CUDA_HOME="${CUDA_HOME:-/usr/local/cuda-12.2}"
if [[ ! -x .venv/bin/python ]]; then uv sync --locked; fi
exec .venv/bin/python scripts/run_t4_metrics.py \
  --profile full --gpu 0 --model Qwen/Qwen2.5-1.5B-Instruct \
  --model-revision 989aa7980e4cf806f80c7fef2b1adb7bc71aa306 \
  --dataset longbench-v2-long32k --dataset-revision 2b48e494f2c7a2f0af81aae178e05c7e1dde0fe9 \
  --samples-per-subset 25 --seq-lens 128 256 512 1024 2048 4096 8192 16384 32768 \
  --speed-only --allow-position-extension \
  --outdir results/runs/qwen25_long32k_speed_gpu0 "$@"
