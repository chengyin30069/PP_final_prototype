#!/usr/bin/env bash
set -euo pipefail

repo=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)
cd "$repo"

source_run=results/runs/single_gpu_sweep_vNJF6t
manifest=
outdir=
cpu_list=
decode_cpu=
while (($#)); do
  case "$1" in
    --source-run|--manifest|--outdir|--cpu-list|--decode-cpu)
      if (($# < 2)); then
        echo "$1 requires a value" >&2
        exit 2
      fi
      case "$1" in
        --source-run) source_run=$2 ;;
        --manifest) manifest=$2 ;;
        --outdir) outdir=$2 ;;
        --cpu-list) cpu_list=$2 ;;
        --decode-cpu) decode_cpu=$2 ;;
      esac
      shift 2
      ;;
    --) shift; break ;;
    -h|--help)
      cat <<'HELP'
Usage: bash scripts/rerun_qwen35_single_gpu_sweep.sh [OPTIONS] [-- BENCHMARK_ARGS]
  --source-run DIR   Existing three-model single-GPU run (default: single_gpu_sweep_vNJF6t).
  --manifest FILE    Relocate the original Qwen3.5 LongBench manifest (SHA-256 must match).
  --outdir DIR       New output directory. Defaults to a unique directory under results/runs.
  --cpu-list LIST    Optional taskset list for the benchmark process, for example 0-15,32-47.
  --decode-cpu CPU   Bind only the thread submitting kernel and decode work to this Linux CPU.
  CUDA_VISIBLE_DEVICES selects one GPU (default: 0).

The default reproduces the 128–64K, B=1/4, N=2/4/8/16/32/64 matrix for Qwen3.5.
Qwen2.5 and Llama3.2 CSVs are copied from the source run and all figures are regenerated.
For a focused run, pass -- --seq-lens 2048 4096 8192 --hf-and-custom-only --splits 64.
HELP
      exit 0
      ;;
    *) echo "Unknown option: $1 (benchmark options go after --)" >&2; exit 2 ;;
  esac
done

export CUDA_DEVICE_ORDER=${CUDA_DEVICE_ORDER:-PCI_BUS_ID}
export CUDA_VISIBLE_DEVICES=${CUDA_VISIBLE_DEVICES:-0}
if [[ "$CUDA_VISIBLE_DEVICES" == *,* ]]; then
  echo 'Select one GPU with CUDA_VISIBLE_DEVICES' >&2
  exit 2
fi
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

artifacts=(run.json backends.csv backends_summary.csv llm.csv llm_summary.csv)
for model in qwen25 llama32; do
  for artifact in "${artifacts[@]}"; do
    if [[ ! -s "$source_run/$model/$artifact" ]]; then
      echo "Missing source artifact: $source_run/$model/$artifact" >&2
      exit 2
    fi
  done
done
manifest=$(python3 - "$source_run" "$manifest" <<'PY'
import hashlib
import json
import sys
from pathlib import Path

root = Path(sys.argv[1])
previous = json.loads((root / 'qwen35' / 'run.json').read_text())
manifest = Path(sys.argv[2] or previous['config']['manifest'])
if not manifest.is_file():
    sys.exit(f'Original manifest missing: {manifest}. Use --manifest to locate the same file.')
digest = hashlib.sha256(manifest.read_bytes()).hexdigest()
if digest != previous['manifest_sha256']:
    sys.exit(f'Manifest SHA-256 does not match the source run: {manifest}')
print(manifest.resolve())
PY
)

python=.venv-qwen35/bin/python
if [[ ! -x "$python" ]]; then
  uv venv --python 3.11 .venv-qwen35
  uv pip install --index-strategy unsafe-best-match --python "$python" -r requirements/qwen35.txt
fi
if [[ -z "$outdir" ]]; then
  mkdir -p results/runs
  outdir=$(mktemp -d results/runs/qwen35_single_gpu_rerun_XXXXXX)
else
  mkdir -p -- "$(dirname -- "$outdir")"
  mkdir -- "$outdir"
fi
echo "Results: $outdir"

launch=("$python" benchmarks/bench_tensor_parallel.py)
affinity=()
if [[ -n "$decode_cpu" ]]; then
  affinity=(--decode-cpu "$decode_cpu")
fi
if [[ -n "$cpu_list" ]]; then
  launch=(taskset -c "$cpu_list" "${launch[@]}")
fi
if command -v nvidia-smi >/dev/null 2>&1; then
  nvidia-smi -i "$CUDA_VISIBLE_DEVICES" --format=csv -lms 1000 \
    --query-gpu=timestamp,pstate,temperature.gpu,utilization.gpu,clocks.sm,clocks.mem,power.draw \
    > "$outdir/gpu_telemetry.csv" 2> "$outdir/gpu_telemetry.log" &
  monitor_pid=$!
  trap 'if kill "$monitor_pid" 2>/dev/null; then wait "$monitor_pid" 2>/dev/null || true; fi' EXIT
fi

"${launch[@]}" --single-gpu --batch-sizes 1 4 \
  --seq-lens 128 256 512 1024 2048 4096 8192 16384 32768 65536 \
  --samples 3 --long-samples 3 --samples-64k 3 --splits 2 4 8 16 32 64 \
  "$@" "${affinity[@]}" --shuffle-cases --reserve-qwen35-kv --model qwen35 --manifest "$manifest" \
  --outdir "$outdir/qwen35" 2>&1 | tee "$outdir/qwen35.log"

for model in qwen25 llama32; do
  mkdir -- "$outdir/$model"
  for artifact in "${artifacts[@]}"; do
    cp -- "$source_run/$model/$artifact" "$outdir/$model/$artifact"
  done
done
"$python" - "$outdir" "$source_run" <<'PY'
import json
import sys
from pathlib import Path

outdir, source = map(Path, sys.argv[1:])
run = json.loads((outdir / 'qwen35' / 'run.json').read_text())
provenance = {
    'qwen25': {'status': 'reused', 'source': str((source / 'qwen25').resolve())},
    'qwen35': {'status': 'rerun', 'manifest_sha256': run['manifest_sha256'], 'config': run['config']},
    'llama32': {'status': 'reused', 'source': str((source / 'llama32').resolve())},
}
(outdir / 'provenance.json').write_text(json.dumps(provenance, indent=2) + '\n')
PY
"$python" scripts/plot_tensor_parallel.py "$outdir/qwen25" "$outdir/qwen35" "$outdir/llama32" \
  --overview "$outdir/figures/llm_tps_overview.png" --reused-runs qwen25 llama32
