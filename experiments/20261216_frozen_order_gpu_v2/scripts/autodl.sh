#!/usr/bin/env bash
set -euo pipefail
cd -- "$(dirname -- "$0")/.."
export PYTHONUNBUFFERED=1 PYTHONDONTWRITEBYTECODE=1 PYTHONNOUSERSITE=1
unset PYTHONPATH PYTHONHOME
export OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 OMP_NUM_THREADS=2 CUBLAS_WORKSPACE_CONFIG=:4096:8
case "${1:-}" in
  verify) exec python3 -B -m src.cli "$@" ;;
  preflight|run|env) ;;
  *) echo 'Use verify, env, preflight or run' >&2; exit 2 ;;
esac
echo "Code $PWD"
raw=1
for cache in "${BABEL_CACHE:-}" "${BABEL_WORK:-/root/autodl-tmp/babel-frozen-order-gpu-v2}/cache" /root/autodl-tmp/{babel-event-memory-v3,babel-position-memory-v1,babel-reference-gpu-v2}/cache; do
    if [[ -n "$cache" && -f "$cache/catalog.json" ]]; then raw=0; break; fi
done
for py in "${BABEL_PYTHON:-}" "$PWD/.venv/bin/python" "$PWD/../20261216_reference_gpu_v2/.venv/bin/python" "$PWD/../20261215_event_memory_v3/.venv/bin/python" "$PWD/../20261130_state_allocation_v4/.venv/bin/python" python3; do
    if [[ -n "$py" ]] && "$py" -B -c 'import numpy as n, torch as t, sys
if sys.argv[1]=="1":
    import pyarrow
    if pyarrow.__version__!="26.0.1": sys.exit(1)
sys.exit(0 if sys.version_info >= (3,11) and (n.__version__,t.__version__.split("+")[0])==("2.3.3","2.8.0") and t.version.cuda=="12.8" else 1)' "$raw" >/dev/null 2>&1; then
        echo "Python $py"
        if [[ "$1" == env ]]; then "$py" -B -c 'import sys,torch,numpy; print(sys.version.split()[0],torch.__version__,numpy.__version__)'; exit 0; fi
        exec "$py" -B -m src.cli "$@"
    fi
done
echo "No compatible environment. Run bash $PWD/scripts/install.sh" >&2
exit 1
