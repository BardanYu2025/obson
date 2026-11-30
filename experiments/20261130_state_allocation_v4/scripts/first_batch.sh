#!/usr/bin/env bash
set -euo pipefail
script_dir="$(cd -- "$(dirname -- "$0")" && pwd)"
if [[ -z "${BABEL_PYTHON:-}" && ! -f "$script_dir/../.venv/.babel-installed" ]]; then
  bash "$script_dir/install.sh"
  touch "$script_dir/../.venv/.babel-installed"
fi
exec bash "$script_dir/autodl.sh" first-batch "$@"
