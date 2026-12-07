#!/usr/bin/env bash
set -euo pipefail
experiment="$(cd "$(dirname "$0")/.." && pwd)"
cd "$experiment"
compatible() {
  "$1" -c 'from importlib.metadata import version; import torch; assert [version(x).split("+")[0] for x in ("torch","numpy","pyarrow")]==["2.8.0","2.3.3","26.0.1"] and torch.version.cuda=="12.8"' >/dev/null 2>&1
}
python_bin="${BABEL_PYTHON:-}"
if [[ -z "$python_bin" ]]; then
  for candidate in "$experiment/.venv/bin/python" "$experiment/../20261207_field_readback_alignment_v2/.venv/bin/python" "$experiment/../20261207_field_readback_alignment_v1/.venv/bin/python" "$experiment/../20261207_single_period_memory_v3/.venv/bin/python" "$experiment/../20261207_single_period_memory_v2/.venv/bin/python" "$experiment/../20261130_state_allocation_v4/.venv/bin/python" "$(command -v python3)"; do
    if [[ -x "$candidate" ]] && compatible "$candidate"; then python_bin="$candidate"; break; fi
  done
fi
if [[ -z "$python_bin" ]] || ! compatible "$python_bin"; then
  echo "Set BABEL_PYTHON to the pinned CUDA interpreter used for the parent run." >&2
  exit 1
fi
export PYTHONUNBUFFERED=1 PYTHONNOUSERSITE=1 CUBLAS_WORKSPACE_CONFIG=:4096:8
unset PYTHONPATH
exec "$python_bin" -m src.run "$@"
