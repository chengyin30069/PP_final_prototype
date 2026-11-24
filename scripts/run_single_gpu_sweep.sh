#!/usr/bin/env bash
# Run the three model sweeps on one visible GPU.
set -euo pipefail

if [[ "${1:-}" == --help || "${1:-}" == -h ]]; then
  cat <<'HELP'
Usage: bash scripts/run_single_gpu_sweep.sh [--manifest-dir DIR] [--outdir DIR] [--decode-cpu CPU] [--smoke] [-- BENCHMARK_ARGS]
DIR contains qwen25_longbench.jsonl, qwen35_longbench.jsonl and llama32_longbench.jsonl.
Without --manifest-dir, prepare fresh manifests. Set CUDA_VISIBLE_DEVICES to one GPU (default 0).
For a paired split sweep, pass -- --compare-per-head --hf-and-custom-only --splits 2 4 8 16 32 64 128 256.
HELP
  exit 0
fi

script_dir=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)
exec bash "$script_dir/run_tp_split_sweep.sh" --single-gpu "$@"
