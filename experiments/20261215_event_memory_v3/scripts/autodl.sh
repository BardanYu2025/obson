#!/usr/bin/env bash
set -euo pipefail
cd -- "$(dirname -- "$0")/.."
case "${1:-}" in
  prepare|preflight|run|evaluate|export|restore|audit) ;;
  *) echo 'Use prepare, preflight, run (also resumes), evaluate, export, restore or audit' >&2; exit 2;;
esac
if [[ "$1" == audit || "$1" == prepare ]]; then export CUDA_VISIBLE_DEVICES=""; fi
export PYTHONUNBUFFERED=1 PYTHONDONTWRITEBYTECODE=1
export OMP_NUM_THREADS=4 OPENBLAS_NUM_THREADS=4 MKL_NUM_THREADS=4
unset PYTHONPATH
action=$1
compatible() {
  ACTION="$action" "$1" -B -c 'import os,numpy,pyarrow,torch,sys
ok=(numpy.__version__,pyarrow.__version__,torch.__version__.split("+")[0])==("2.3.3","26.0.1","2.8.0")
sys.exit(0 if ok and (os.environ["ACTION"] in ("audit","prepare") or torch.version.cuda=="12.8") else 1)' >/dev/null 2>&1
}
py=""
if [[ -n "${BABEL_PYTHON:-}" ]]; then
  if ! compatible "$BABEL_PYTHON"; then echo 'Incompatible BABEL_PYTHON. Check requirements.lock and, for GPU operations, cu128.' >&2; exit 2; fi
  py="$BABEL_PYTHON"
else
  for candidate in "$PWD/.venv/bin/python" "$PWD/../20261214_event_memory_v2/.venv/bin/python" "$PWD/../20261214_event_memory_v1/.venv/bin/python" "$PWD/../20261214_ordered_geometry_v1/.venv/bin/python" "$PWD/../20261214_queryable_memory_v1/.venv/bin/python" "$PWD/../20261130_state_allocation_v4/.venv/bin/python" python3; do
    if compatible "$candidate"; then py="$candidate"; break; fi
  done
fi
if [[ -z "$py" ]]; then
  echo "No compatible Python. Run bash $PWD/scripts/install.sh first." >&2
  exit 2
fi
echo "Source directory: $PWD"
echo "Python environment: $py"
exec "$py" -B -m src.cli "$@"
