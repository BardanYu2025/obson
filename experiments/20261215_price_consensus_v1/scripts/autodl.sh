#!/usr/bin/env bash
set -eo pipefail
cd -- "$(dirname -- "$0")/.."
export PYTHONUNBUFFERED=1 PYTHONDONTWRITEBYTECODE=1
export OMP_NUM_THREADS=4 OPENBLAS_NUM_THREADS=4 MKL_NUM_THREADS=4
unset PYTHONPATH
case "${1:-}" in
  run|preflight) gpu=1 ;;
  archive|verify-backup|check) gpu=0; export CUDA_VISIBLE_DEVICES="" ;;
  *) echo 'Use archive, verify-backup FILE, check, preflight, or run' >&2; exit 2 ;;
esac
for py in "${BABEL_PYTHON:-}" "$PWD/.venv/bin/python" "$PWD/../20261215_event_memory_v3/.venv/bin/python" "$PWD/../20261130_state_allocation_v4/.venv/bin/python" python3; do
  if [[ -n "$py" ]] && "$py" -B -c 'import numpy as n, torch as t, sys
sys.exit(0 if (n.__version__,t.__version__.split("+")[0])==("2.3.3","2.8.0") and (sys.argv[1]=="0" or t.version.cuda=="12.8") else 1)' "$gpu" >/dev/null 2>&1; then
    echo "Code $PWD  Python $py"
    exec "$py" -B -m src.cli "$@"
  fi
done
echo "No compatible environment. Run bash $PWD/scripts/install.sh" >&2
exit 1
