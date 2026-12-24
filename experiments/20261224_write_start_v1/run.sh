#!/bin/bash
set -euo pipefail
E=experiments/20261224_write_start_v1
export PYTHONPATH="$PWD/$E"
PY="$PWD/.venv/bin/python"
root="$E/runs/${2:-study}"
mkdir -p "$E/runs"
mkdir "$root"
jobs=()
for seed in 1101 1102; do
  for arm in random aligned; do
    dir="$root/64-$seed-$arm"
    BABEL_SYNTH_N=64 "$PY" -u -m src.run train "$seed" "$arm" "$dir" >"$dir.log" 2>&1 &
    jobs+=("$!")
  done
done
for result in market market-repeat; do
  "$PY" -m src.address "$1" "$root/$result.json"
done
for seed in 1101 1102; do
  for arm in random aligned; do
    dir="$root/512-$seed-$arm"
    BABEL_SYNTH_N=512 "$PY" -u -m src.run full "$seed" "$arm" "$dir" 2>&1 | tee "$dir.log"
  done
done
for child in "${jobs[@]}"; do
  wait "$child"
done
"$PY" -m src.judge "$root"
