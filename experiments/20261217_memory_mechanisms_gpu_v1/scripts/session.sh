#!/usr/bin/env bash
# AutoDL operator entrypoint. Preflight is never allowed to start the matrix.
set -euo pipefail
here=$(cd -- "$(dirname -- "$0")/.." && pwd -P)
export BABEL_DATA=/root/autodl-tmp/tqdata_2015
export BABEL_WORK=/root/autodl-tmp/babel-memory-mechanisms-v1
case "${1:-}" in
  preflight)
    log=$(mktemp /root/autodl-tmp/babel-mechanisms-preflight.XXXXXXXX)
    echo "预检日志 $log"
    bash "$here/scripts/autodl.sh" preflight 2>&1 | tee "$log"
    test -s "$BABEL_WORK/plan.json"
    test -s "$BABEL_WORK/plan-receipt.json"
    echo "机制探索预检通过。合约反向覆盖不足，禁止模型晋升。训练需单独启动"
    ;;
  run)
    test -s "$BABEL_WORK/plan.json" && test -s "$BABEL_WORK/plan-receipt.json" || {
      echo "请先完成本轮预检" >&2
      exit 1
    }
    log=$(mktemp /root/autodl-tmp/babel-mechanisms-run.XXXXXXXX)
    nohup bash "$here/scripts/autodl.sh" run > "$log" 2>&1 < /dev/null &
    pid=$!
    echo "机制探索训练 PID=$pid 日志=$log"
    tail --pid="$pid" -n 30 -F "$log"
    wait "$pid"
    test -s "$BABEL_WORK/complete.json"
    ;;
  *) echo 'Use preflight or run' >&2; exit 2 ;;
esac
