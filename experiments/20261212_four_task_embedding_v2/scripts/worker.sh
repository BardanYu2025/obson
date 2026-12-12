#!/usr/bin/env bash
set -euo pipefail
experiment="$(cd "$(dirname "$0")/.." && pwd)"
cd "$experiment"
export PYTHONNOUSERSITE=1
action="${1:-run}"
python_bin="${BABEL_PYTHON:-}"
compatible() {
  "$1" -c 'from importlib.metadata import version; import sys, torch; assert [version(x).split("+")[0] for x in ("torch","numpy","pyarrow")]==["2.8.0","2.3.3","26.0.1"] and (sys.argv[1]=="prepare" or torch.version.cuda=="12.8")' "$action" >/dev/null 2>&1
}
if [[ -z "$python_bin" ]]; then
  for candidate in "$experiment/.venv/bin/python" "$experiment/../20261211_four_task_embedding_v1/.venv/bin/python" "$experiment/../20261208_price_autoencoder_96g_v1/.venv/bin/python" "$experiment/../20261208_price_autoencoder_v1/.venv/bin/python" "$experiment/../20261207_single_period_memory_v3/.venv/bin/python" "$experiment/../20261207_single_period_memory_v2/.venv/bin/python" "$experiment/../20261130_state_allocation_v4/.venv/bin/python" "$(command -v python3)"; do
    if [[ -x "$candidate" ]] && compatible "$candidate"; then python_bin="$candidate"; break; fi
  done
fi
if [[ -z "$python_bin" ]]; then
  bash "$experiment/scripts/install.sh"
  python_bin="$experiment/.venv/bin/python"
fi
if ! compatible "$python_bin"; then
  echo "Run bash $experiment/scripts/install.sh or set BABEL_PYTHON to the existing pinned CUDA environment." >&2
  exit 1
fi
echo "Source directory: $experiment"
echo "Python environment: $python_bin"
export PYTHONUNBUFFERED=1
export CUBLAS_WORKSPACE_CONFIG=:4096:8
unset PYTHONPATH
exec "$python_bin" -m src.cli "${1:-run}" "${@:2}"
