#!/usr/bin/env bash
set -euo pipefail
experiment_dir="$(cd -- "$(dirname -- "$0")/.." && pwd)"
cd -- "$experiment_dir"
py=""
for candidate in python python3.12 python3.11 python3.13; do
  if command -v "$candidate" >/dev/null && "$candidate" -c 'import sys; assert (3,11) <= sys.version_info[:2] <= (3,13)' 2>/dev/null; then
    py="$candidate"
    break
  fi
done
if [[ -z "$py" ]]; then
  echo "Use a Python 3.11 or 3.12 AutoDL image for the pinned NumPy/PyTorch environment." >&2
  exit 1
fi
"$py" -m venv .venv
.venv/bin/python -m pip install torch==2.8.0 --index-url https://download.pytorch.org/whl/cu128
.venv/bin/python -m pip install -r requirements.lock --index-url "${BABEL_PIP_INDEX:-https://pypi.tuna.tsinghua.edu.cn/simple}"
.venv/bin/python -m pip check
.venv/bin/python -c 'import torch; print(torch.__version__, torch.version.cuda, torch.cuda.is_available())'
