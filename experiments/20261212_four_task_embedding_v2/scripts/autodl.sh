#!/usr/bin/env bash
set -euo pipefail
experiment="$(cd -- "$(dirname -- "$0")/.." && pwd)"
cd "$experiment"
unset PYTHONPATH
exec bash "$experiment/scripts/worker.sh" "${1:-run}" "${@:2}"
