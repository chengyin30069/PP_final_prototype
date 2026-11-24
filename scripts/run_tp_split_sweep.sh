#!/usr/bin/env bash
# Run the complete TP=2 split sweep for Qwen2.5, Qwen3.5 and Llama 3.2.
set -euo pipefail

repo=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)
cd "$repo"

manifest_dir=
outdir=
smoke=false
single_gpu=false
decode_cpu=
while (($#)); do
  case "$1" in
    --manifest-dir|--outdir|--decode-cpu)
      if (($# < 2)); then
        echo "$1 requires a value" >&2
        exit 2
      fi
      case "$1" in
        --manifest-dir) manifest_dir=$2 ;;
        --outdir) outdir=$2 ;;
        --decode-cpu) decode_cpu=$2 ;;
      esac
      shift 2
      ;;
    --smoke) smoke=true; shift ;;
    --single-gpu) single_gpu=true; shift ;;
    --) shift; break ;;
    -h|--help)
      cat <<'HELP'
Usage: bash scripts/run_tp_split_sweep.sh [--manifest-dir DIR] [--outdir DIR] [--smoke] [-- BENCHMARK_ARGS]
DIR (manifest) contains qwen25_longbench.jsonl, qwen35_longbench.jsonl and llama32_longbench.jsonl.
Without --manifest-dir, prepare a fresh manifest for each model.
Select a pair of GPUs with CUDA_VISIBLE_DEVICES (default 0,1).
HELP
      exit 0
      ;;
    *) echo "Unknown option: $1" >&2; exit 2 ;;
  esac
done

if [[ -n "$decode_cpu" && "$single_gpu" != true ]]; then
  echo '--decode-cpu requires single-GPU mode' >&2
  exit 2
fi
if [[ "$smoke" == true && -n "$manifest_dir" ]]; then
  echo '--smoke uses generated inputs and cannot be combined with --manifest-dir' >&2
  exit 2
fi
if [[ -n "$manifest_dir" ]]; then
  for model in qwen25 qwen35 llama32; do
    if [[ ! -r "$manifest_dir/${model}_longbench.jsonl" ]]; then
      echo "Missing manifest: $manifest_dir/${model}_longbench.jsonl" >&2
      exit 2
    fi
  done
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
export CUDA_DEVICE_ORDER="${CUDA_DEVICE_ORDER:-PCI_BUS_ID}"
if [[ "$single_gpu" == true ]]; then
  export CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES:-0}"
  if [[ "$CUDA_VISIBLE_DEVICES" == *,* ]]; then
    echo 'Single GPU sweep requires exactly one CUDA_VISIBLE_DEVICES entry' >&2
    exit 2
  fi
  run_prefix=single_gpu_sweep
else
  export CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES:-0,1}"
  run_prefix=tp_split_sweep
fi

if [[ ! -x .venv/bin/python ]]; then
  uv sync --locked
fi
if [[ ! -x .venv-qwen35/bin/python ]]; then
  uv venv --python 3.11 .venv-qwen35
  uv pip install --index-strategy unsafe-best-match --python .venv-qwen35/bin/python -r requirements/qwen35.txt
fi

if [[ -z "$outdir" ]]; then
  mkdir -p results/runs
  outdir=$(mktemp -d "results/runs/${run_prefix}_XXXXXX")
else
  mkdir "$outdir"
fi
echo "Results: $outdir"
if [[ "$single_gpu" == true ]] && command -v nvidia-smi >/dev/null 2>&1; then
  nvidia-smi -i "$CUDA_VISIBLE_DEVICES" --format=csv -lms 1000 \
    --query-gpu=timestamp,pstate,temperature.gpu,utilization.gpu,clocks.sm,clocks.mem,power.draw \
    > "$outdir/gpu_telemetry.csv" 2> "$outdir/gpu_telemetry.log" &
  monitor_pid=$!
  trap 'if kill "$monitor_pid" 2>/dev/null; then wait "$monitor_pid" 2>/dev/null || true; fi' EXIT
fi

lengths=(128 256 512 1024 2048 4096 8192 16384 32768 65536)
samples=(--samples 3 --long-samples 3 --samples-64k 3)
for model in qwen25 qwen35 llama32; do
  python=.venv/bin/python
  if [[ "$model" == qwen35 ]]; then python=.venv-qwen35/bin/python; fi

  if [[ "$smoke" == true ]]; then
    workload=(--smoke --seq-lens 128 --generated-tokens 4)
  else
    if [[ -n "$manifest_dir" ]]; then
      manifest="$manifest_dir/${model}_longbench.jsonl"
    else
      manifest="$outdir/${model}_longbench.jsonl"
      model_spec=$("$python" -c 'import sys; from flashdecoding.workload import MODELS; print(*MODELS[sys.argv[1]])' "$model")
      read -r model_id revision <<< "$model_spec"
      "$python" scripts/prepare_longbench.py --model "$model_id" --tokenizer-revision "$revision" \
        --seq-lens "${lengths[@]}" "${samples[@]}" --out "$manifest"
    fi
    workload=(--manifest "$manifest" --seq-lens "${lengths[@]}" "${samples[@]}")
  fi

  if [[ "$single_gpu" == true ]]; then
    launch=("$python" benchmarks/bench_tensor_parallel.py --single-gpu --batch-sizes 1 4 --shuffle-cases)
    if [[ -n "$decode_cpu" ]]; then launch+=(--decode-cpu "$decode_cpu"); fi
    if [[ "$model" == qwen35 ]]; then launch+=(--reserve-qwen35-kv); fi
  else
    launch=("$python" -m torch.distributed.run --standalone --nproc-per-node=2 benchmarks/bench_tensor_parallel.py)
  fi
  "${launch[@]}" --model "$model" "${workload[@]}" \
    --splits 2 4 8 16 32 64 "$@" --outdir "$outdir/$model" 2>&1 | tee "$outdir/$model.log"
done

.venv/bin/python scripts/plot_tensor_parallel.py "$outdir/qwen25" "$outdir/qwen35" "$outdir/llama32" \
  --overview "$outdir/figures/llm_tps_overview.png"
