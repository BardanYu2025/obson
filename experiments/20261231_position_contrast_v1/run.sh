#!/usr/bin/env bash
set -euo pipefail
cd -- "$(dirname -- "$0")"
unset PYTHONPATH PYTHONHOME PYTHONOPTIMIZE
export PYTHONNOUSERSITE=1 PYTHONDONTWRITEBYTECODE=1
export OPENBLAS_NUM_THREADS=2 OMP_NUM_THREADS=2 MKL_NUM_THREADS=2
base=/root/autodl-tmp
work="${BABEL_GALLERY:-$base/babel-gallery-v2}"
tape="${BABEL_MARKET:-$base/babel-write-start-v2/inputs}"
for py in "${BABEL_PYTHON:-}" "$base/obson/experiments/20261130_state_allocation_v4/.venv/bin/python" python3; do
  if [[ -n "$py" ]] && "$py" -B -c 'import sys,numpy as np
sys.exit(0 if sys.version_info>=(3,11) and np.__version__=="2.3.3" else 1)' 2>/dev/null; then
    dest=$(mktemp -d "$base/babel-position-results.XXXXXXXX")
    echo "CPU only, read-only parent $work"
    "$py" -uB src/audit.py saved "$tape" "$work" "$dest/position.json"
    sha256sum "$dest/position.json"
    exit 0
  fi
done
echo 'Python >=3.11 and NumPy 2.3.3 required.' >&2
exit 1
