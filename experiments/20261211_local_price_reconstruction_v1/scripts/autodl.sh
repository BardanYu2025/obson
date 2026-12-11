#!/usr/bin/env bash
set -euo pipefail
experiment="$(cd -- "$(dirname -- "$0")/.." && pwd)"
cd "$experiment"
unset PYTHONPATH
exec python3 -m src.supervise "${1:-run}" "${@:2}"
