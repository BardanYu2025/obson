#!/usr/bin/env bash
set -euo pipefail
experiment="$(cd -- "$(dirname -- "$0")/.." && pwd)"
cd -- "$experiment"
if [[ -z "${BABEL_PYTHON:-}" ]]; then
  for py in "$experiment/.venv/bin/python" "$experiment/../20261205_kline_embedding_v2/.venv/bin/python" "$experiment/../20261203_block_detail_experts_v1/.venv/bin/python" "$experiment/../20261130_state_allocation_v4/.venv/bin/python" /root/babel-offline-667a4f1/obson/experiments/20261205_kline_embedding_v2/.venv/bin/python "$(command -v python || true)"; do
    if [[ -x "$py" ]] && "$py" -c 'import torch,numpy,pyarrow; assert torch.__version__.split("+")[0]=="2.8.0" and torch.version.cuda=="12.8" and numpy.__version__=="2.3.3" and pyarrow.__version__=="26.0.1"' >/dev/null 2>&1; then
      export BABEL_PYTHON="$py"
      break
    fi
  done
fi
: "${BABEL_PYTHON:?Set BABEL_PYTHON to the Python environment used for the previous CUDA runs}"
export CUBLAS_WORKSPACE_CONFIG=:4096:8 PYTHONNOUSERSITE=1 PYTHONUNBUFFERED=1
exec "$BABEL_PYTHON" -m src.run "$@"
