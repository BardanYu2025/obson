#!/usr/bin/env bash
set -euo pipefail
experiment_dir="$(cd -- "$(dirname -- "$0")/.." && pwd)"
if [[ -z "${BABEL_PYTHON:-}" ]]; then
  for candidate in "$experiment_dir/.venv/bin/python" "$experiment_dir/../20261206_moe_continuation_v1/.venv/bin/python" "$experiment_dir/../20261205_kline_embedding_v2/.venv/bin/python" "$experiment_dir/../20261203_block_detail_experts_v1/.venv/bin/python" "$experiment_dir/../20261203_frozen_readout_v1/.venv/bin/python" "$experiment_dir/../20261202_reconstruction_fidelity_v1/.venv/bin/python" "$experiment_dir/../20261202_state_allocation_v6/.venv/bin/python" "$experiment_dir/../20261130_state_allocation_v4/.venv/bin/python" "$(command -v python || true)"; do
    if [[ -x "$candidate" ]] && "$candidate" -c 'from importlib.metadata import version; assert [version(p).split("+")[0] for p in ("torch","numpy","pyarrow")]==["2.8.0","2.3.3","26.0.1"]; import torch; assert torch.version.cuda=="12.8"' >/dev/null 2>&1; then
      export BABEL_PYTHON="$candidate"
      break
    fi
  done
  if [[ -z "${BABEL_PYTHON:-}" ]]; then
    bash "$experiment_dir/scripts/install.sh"
    export BABEL_PYTHON="$experiment_dir/.venv/bin/python"
  fi
fi
cd -- "$experiment_dir"
export CUBLAS_WORKSPACE_CONFIG=:4096:8 PYTHONNOUSERSITE=1 PYTHONUNBUFFERED=1
exec "$BABEL_PYTHON" -m src.train "$@"
