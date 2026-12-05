#!/usr/bin/env bash
set -euo pipefail
experiment_dir="$(cd -- "$(dirname -- "$0")/.." && pwd)"
cd -- "$experiment_dir"
export CUBLAS_WORKSPACE_CONFIG=:4096:8
export PYTHONNOUSERSITE=1
if [[ -n "${BABEL_PYTHON:-}" ]]; then
    py="$BABEL_PYTHON"
elif [[ -x .venv/bin/python ]]; then
    py="$experiment_dir/.venv/bin/python"
else
    py=python
fi
exec "$py" -m src.train "$@"
