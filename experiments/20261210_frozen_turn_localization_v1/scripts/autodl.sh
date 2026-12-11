#!/usr/bin/env bash
set -euo pipefail
experiment="$(cd -- "$(dirname -- "$0")/.." && pwd)"
cd -- "$experiment"
unset PYTHONPATH
export PYTHONNOUSERSITE=1 PYTHONUNBUFFERED=1 CUBLAS_WORKSPACE_CONFIG=:4096:8
compatible() {
  "$1" -c 'from importlib.metadata import version; import torch; assert [version(k).split("+")[0] for k in ("torch","numpy","pyarrow")]==["2.8.0","2.3.3","26.0.1"] and torch.version.cuda=="12.8"' >/dev/null 2>&1
}
python_bin="${BABEL_PYTHON:-}"
if [[ -z "$python_bin" ]]; then
  for candidate in "$experiment/.venv/bin/python" "$experiment/../20261208_price_autoencoder_96g_v1/.venv/bin/python" "$experiment/../20261208_price_autoencoder_v1/.venv/bin/python" "$experiment/../20261207_single_period_memory_v3/.venv/bin/python" "$(command -v python3)"; do
    if [[ -x "$candidate" ]] && compatible "$candidate"; then python_bin="$candidate"; break; fi
  done
fi
if [[ -z "$python_bin" ]]; then
  echo "Installing the pinned environment for the frozen parent."
  bash "$experiment/scripts/install.sh"
  python_bin="$experiment/.venv/bin/python"
fi
if ! compatible "$python_bin"; then
  echo "Set BABEL_PYTHON to the original 96G Python, or run bash $experiment/scripts/install.sh" >&2
  exit 1
fi
exec "$python_bin" -m src.run "$@"
