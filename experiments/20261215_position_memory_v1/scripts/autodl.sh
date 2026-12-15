#!/usr/bin/env bash
set -eo pipefail
cd -- "$(dirname -- "$0")/.."
export PYTHONUNBUFFERED=1 PYTHONDONTWRITEBYTECODE=1
export OMP_NUM_THREADS=4 OPENBLAS_NUM_THREADS=4 MKL_NUM_THREADS=4
unset PYTHONPATH
export CUBLAS_WORKSPACE_CONFIG=:4096:8
case "${1:-}" in
  preflight|run) ;;
  *) echo "Use preflight or run" >&2; exit 2 ;;
esac
for py in "${BABEL_PYTHON:-}" "$PWD/.venv/bin/python" "$PWD/../20261215_event_memory_v3/.venv/bin/python" "$PWD/../20261130_state_allocation_v4/.venv/bin/python" python3; do
  if [[ -n "$py" ]] && "$py" -B -c 'import numpy as n, torch as t, sys
sys.exit(0 if sys.version_info >= (3,11) and (n.__version__,t.__version__.split("+")[0])==("2.3.3","2.8.0") and t.version.cuda=="12.8" else 1)' >/dev/null 2>&1; then
    echo "Code $PWD  Python $py"
    exec "$py" -B -m src.supervise "$@"
  fi
done
echo "No compatible environment. Run bash $PWD/scripts/install.sh" >&2
exit 1
