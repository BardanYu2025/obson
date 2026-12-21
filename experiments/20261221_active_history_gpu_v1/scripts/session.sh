#!/usr/bin/env bash
set -euo pipefail
here=$(cd -- "$(dirname -- "$0")/.." && pwd -P)
export BABEL_WORK=/root/autodl-tmp/babel-active-history-v1
export BABEL_DATA=/root/autodl-tmp/tqdata_2015
export BABEL_PARENTS="${BABEL_PARENTS:-/root/autodl-tmp/babel-price-relation-gpu-v4/download}"
case "${1:-}" in
  verify|preflight)
    log=$(mktemp "/root/autodl-tmp/babel-active-$1.XXXXXXXX")
    echo "日志 $log"
    bash "$here/scripts/autodl.sh" "$1" 2>&1 | tee "$log"
    if [[ "$1" == preflight ]]; then
      test -s "$BABEL_WORK/plan-receipt.json"
      echo '预检通过，尚未启动正式训练'
    fi ;;
  run)
    test -s "$BABEL_WORK/plan-receipt.json" || { echo '请先通过预检'; exit 1; }
    log=$(mktemp /root/autodl-tmp/babel-active-run.XXXXXXXX)
    nohup bash "$here/scripts/autodl.sh" run > "$log" 2>&1 < /dev/null &
    pid=$!
    echo "主动回看 PID=$pid 日志=$log"
    tail --pid="$pid" -n 30 -F "$log"
    wait "$pid"
    test -s "$BABEL_WORK/complete.json" ;;
  *) echo 'Use verify, preflight or run' >&2; exit 2 ;;
esac
