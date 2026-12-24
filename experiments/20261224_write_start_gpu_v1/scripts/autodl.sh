#!/usr/bin/env bash
set -euo pipefail
cd -- "$(dirname -- "$0")/.."
export PYTHONUNBUFFERED=1 PYTHONDONTWRITEBYTECODE=1
unset PYTHONPATH PYTHONHOME PYTHONOPTIMIZE PYTHONSAFEPATH TORCH_ALLOW_TF32_CUBLAS_OVERRIDE
export NVIDIA_TF32_OVERRIDE=0
export PYTHONNOUSERSITE=1
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=2 MKL_NUM_THREADS=2
export CUBLAS_WORKSPACE_CONFIG=:4096:8
case "${1:-}" in
  preflight|run|env) ;;
  *) echo "Use env, preflight or run" >&2; exit 2 ;;
esac
export BABEL_WORK="${BABEL_WORK:-/root/autodl-tmp/babel-write-start-v1}"
export BABEL_DATA="${BABEL_DATA:-/root/autodl-tmp/tqdata_2015}"
export BABEL_TAPE="${BABEL_TAPE:-/root/autodl-tmp/babel-history-inputs.tar.gz}"
export BABEL_VERIFIED_INPUTS="${BABEL_VERIFIED_INPUTS:-/root/autodl-tmp/babel-price-geometry-v1/inputs}"
rebuild=1
if [[ -s "$BABEL_VERIFIED_INPUTS/runs.json" || -s "$BABEL_TAPE" || -s "$BABEL_WORK/inputs/runs.json" ]];then rebuild=0;fi
for py in "${BABEL_PYTHON:-}" "$PWD/.venv/bin/python" "/root/autodl-tmp/obson/experiments/20261130_state_allocation_v4/.venv/bin/python" "$PWD/../20261130_state_allocation_v4/.venv/bin/python" python3; do
  if [[ -n "$py" ]] && "$py" -B -c 'import numpy as n, torch as t, sys
if sys.argv[1]=="1":
    import pyarrow
    if pyarrow.__version__!="26.0.1": sys.exit(1)
sys.exit(0 if (3,11) <= sys.version_info[:2] <= (3,13) and (n.__version__,t.__version__.split("+")[0])==("2.3.3","2.8.0") and t.version.cuda=="12.8" else 1)' "$rebuild" >/dev/null 2>&1; then
    echo "Code $PWD  Python $py"
    "$py" -B -c 'from src.identity import release,revision; print("Verified code",release(),revision())'
    if [[ "$1" == env ]]; then
      "$py" -B -c 'import sys,numpy,torch; print(sys.version.split()[0],numpy.__version__,torch.__version__)'
      exit 0
    fi
    exec "$py" -B -m src.cli "$@"
  fi
done
echo "No compatible environment. Raw rebuild requires pyarrow 26.0.1. Upload babel-history-inputs.tar.gz to reuse a compatible Torch environment or run bash $PWD/scripts/install.sh" >&2
exit 1
