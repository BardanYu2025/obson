#!/usr/bin/env bash
set -euo pipefail
cd -- "$(dirname -- "$0")/.."
export BABEL_WORK="${BABEL_WORK:-/root/autodl-tmp/babel-geometry-transfer-v1}"
case "${1:-}" in
    verify) exec bash scripts/autodl.sh verify ;;
    preflight)
        log=$(mktemp /root/autodl-tmp/babel-geometry-transfer-preflight.XXXXXXXX)
        echo "预检日志 $log"
        bash scripts/autodl.sh preflight 2>&1 | tee "$log"
        test -s "$BABEL_WORK/plan-receipt.json"
        ;;
    run)
        test -s "$BABEL_WORK/plan-receipt.json" || { echo "请先完成预检"; exit 1; }
        log=$(mktemp /root/autodl-tmp/babel-geometry-transfer-run.XXXXXXXX)
        nohup bash scripts/autodl.sh run > "$log" 2>&1 < /dev/null &
        pid=$!
        echo "联合冻结验证 PID=$pid 日志=$log"
        tail --pid="$pid" -n 30 -F "$log"
        wait "$pid"
        test -s "$BABEL_WORK/complete.json"
        ;;
    *) echo "bash scripts/session.sh verify | preflight | run"; exit 2 ;;
esac
