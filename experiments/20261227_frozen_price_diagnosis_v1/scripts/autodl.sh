#!/usr/bin/env bash
set -euo pipefail
cd -- "$(dirname -- "$0")/.."
unset PYTHONPATH PYTHONHOME PYTHONOPTIMIZE PYTHONSAFEPATH TORCH_ALLOW_TF32_CUBLAS_OVERRIDE
export PYTHONNOUSERSITE=1 PYTHONUNBUFFERED=1 PYTHONDONTWRITEBYTECODE=1
export NVIDIA_TF32_OVERRIDE=0 OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=2 MKL_NUM_THREADS=2
export CUBLAS_WORKSPACE_CONFIG=:4096:8
export BABEL_WORK="${BABEL_WORK:-/root/autodl-tmp/babel-frozen-price-diagnosis-v1}"
export BABEL_PARENT="${BABEL_PARENT:-/root/autodl-tmp/babel-write-start-v2}"
case "${1:-}" in
  verify) exec python3 -B -m src.verify ;;
  preflight|run) ;;
  *) exit 2 ;;
esac
for py in "${BABEL_PYTHON:-}" /root/autodl-tmp/obson/experiments/20261130_state_allocation_v4/.venv/bin/python python3; do
  if [[ -n "$py" ]] && "$py" -B -c 'import sys,numpy,torch
sys.exit(0 if sys.version_info >= (3,11) and numpy.__version__=="2.3.3" and torch.__version__.split("+")[0]=="2.8.0" and torch.version.cuda=="12.8" else 1)' 2>/dev/null; then
    echo "Code $PWD Python $py Output $BABEL_WORK"
    exec "$py" -B -m src.cli "$1"
  fi
done
echo "Set BABEL_PYTHON to the original torch 2.8.0+cu128 environment." >&2
exit 1
