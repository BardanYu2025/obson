#!/usr/bin/env bash
set -euo pipefail
cd -- "$(dirname -- "$0")/.."
python3 -c 'import sys; assert (3,11)<=sys.version_info[:2]<=(3,13)'
if [[ ! -x .venv/bin/python ]]; then python3 -m venv .venv; fi
.venv/bin/python -m pip install torch==2.8.0 --index-url https://download.pytorch.org/whl/cu128
.venv/bin/python -m pip install -r requirements.lock --index-url https://pypi.tuna.tsinghua.edu.cn/simple
.venv/bin/python -m pip check
