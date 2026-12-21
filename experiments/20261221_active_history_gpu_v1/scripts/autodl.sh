#!/usr/bin/env bash
set -euo pipefail
cd -- "$(dirname -- "$0")/.."
export PYTHONUNBUFFERED=1 PYTHONDONTWRITEBYTECODE=1
unset PYTHONPATH PYTHONHOME PYTHONOPTIMIZE TORCH_ALLOW_TF32_CUBLAS_OVERRIDE
export NVIDIA_TF32_OVERRIDE=0
export PYTHONNOUSERSITE=1
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=2 MKL_NUM_THREADS=2
export CUBLAS_WORKSPACE_CONFIG=:4096:8
case "${1:-}" in
  preflight|run|verify|env) ;;
  *) echo "Use env, verify, preflight or run" >&2; exit 2 ;;
esac
cache=${BABEL_CACHE:-/root/autodl-tmp/babel-event-memory-v3/cache}
if [[ -z "${BABEL_CACHE:-}" && ! -f "$cache/catalog.json" ]]; then
  for candidate in /root/autodl-tmp/{babel-price-relation-gpu-v4,babel-position-memory-v1}/cache; do
    if [[ -f "$candidate/catalog.json" ]]; then cache="$candidate";break;fi
  done
fi
export BABEL_CACHE="$cache"
rebuild=1
if [[ -f "$cache/catalog.json" || -f "${BABEL_WORK:-/root/autodl-tmp/babel-active-history-v1}/cache/catalog.json" ]]; then rebuild=0; fi
if [[ "$1" == verify ]]; then rebuild=0; fi
for py in "${BABEL_PYTHON:-}" "$PWD/.venv/bin/python" "$PWD/../20261221_price_relation_gpu_v4/.venv/bin/python" "$PWD/../20261221_price_relation_gpu_v3/.venv/bin/python" "$PWD/../20261221_price_relation_gpu_v2/.venv/bin/python" "$PWD/../20261221_price_relation_gpu_v1/.venv/bin/python" "$PWD/../20261218_disjoint_clock_gpu_v3/.venv/bin/python" "$PWD/../20261218_disjoint_clock_gpu_v2/.venv/bin/python" "$PWD/../20261218_disjoint_clock_gpu_v1/.venv/bin/python" "$PWD/../20261217_memory_mechanisms_gpu_v1/.venv/bin/python" "$PWD/../20261217_capacity_readout_gpu_v2/.venv/bin/python" "$PWD/../20261217_capacity_readout_gpu_v1/.venv/bin/python" "$PWD/../20261216_example_readout_gpu_v1/.venv/bin/python" "$PWD/../20261215_event_memory_v3/.venv/bin/python" "$PWD/../20261130_state_allocation_v4/.venv/bin/python" python3; do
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
echo "No compatible environment. Run bash $PWD/scripts/install.sh" >&2
exit 1
