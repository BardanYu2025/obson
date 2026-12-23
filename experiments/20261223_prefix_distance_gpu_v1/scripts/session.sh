#!/usr/bin/env bash
# AutoDL operator entrypoint. Preflight is never allowed to start the matrix.
set -euo pipefail
here=$(cd -- "$(dirname -- "$0")/.." && pwd -P)
export BABEL_DATA=/root/autodl-tmp/tqdata_2015
export BABEL_WORK=/root/autodl-tmp/babel-prefix-distance-v1
case "${1:-}" in
  preflight)
    log=$(mktemp /root/autodl-tmp/babel-prefix-distance-v1-preflight.XXXXXXXX)
    echo "预检日志 $log"
    bash "$here/scripts/autodl.sh" preflight 2>&1 | tee "$log"
    test -s "$BABEL_WORK/plan.json"
    test -s "$BABEL_WORK/plan-receipt.json"
    echo "距离权重预检通过，核对耗时后单独启动。仅做机制研究"
    ;;
  run)
    test -s "$BABEL_WORK/plan.json" && test -s "$BABEL_WORK/plan-receipt.json" || {
      echo "请先完成本轮预检" >&2
      exit 1
    }
    log=$(mktemp /root/autodl-tmp/babel-prefix-distance-v1-run.XXXXXXXX)
    nohup bash "$here/scripts/autodl.sh" run > "$log" 2>&1 < /dev/null &
    pid=$!
    echo "距离权重四路训练 PID=$pid 日志=$log"
    tail --pid="$pid" -n 30 -F "$log"
    wait "$pid"
    test -s "$BABEL_WORK/complete.json"
    ;;
  *) echo 'Use preflight or run' >&2; exit 2 ;;
esac
