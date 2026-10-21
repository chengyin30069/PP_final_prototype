#!/usr/bin/env bash
set -euo pipefail
TASK_ROOT="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$TASK_ROOT"
export PATH="$HOME/.local/bin:$PATH"
if [[ ! -x .venv-qwen35/bin/python ]]; then
  uv venv --python 3.11 .venv-qwen35
fi
uv pip install --index-strategy unsafe-best-match --python .venv-qwen35/bin/python -r requirements/qwen35.txt
.venv-qwen35/bin/python -c 'import torch,transformers; print("Qwen3.5 environment:",torch.__version__,transformers.__version__)'
