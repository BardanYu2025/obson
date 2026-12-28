#!/usr/bin/env bash
set -euo pipefail
cd -- "$(dirname -- "$0")/.."
export BABEL_WORK="${BABEL_WORK:-/root/autodl-tmp/babel-ordered-context-v2}"
case "${1:-}" in
    verify) exec bash scripts/autodl.sh verify ;;
    preflight) output=plan-receipt.json ;;
    run)
        test -s "$BABEL_WORK/plan-receipt.json" || { echo "请先完成预检"; exit 1; }
        output=complete.json ;;
    *) echo "bash scripts/session.sh verify | preflight | run"; exit 2 ;;
esac
log=$(mktemp "/root/autodl-tmp/babel-ordered-context-v2-$1.XXXXXXXX")
nohup bash scripts/autodl.sh "$1" > "$log" 2>&1 < /dev/null &
pid=$!
echo "阶段 $1 进程 PID=$pid 日志=$log"
tail --pid="$pid" -n 30 -F "$log"
wait "$pid"
test -s "$BABEL_WORK/$output"
echo "阶段 $1 已完成，回执 $BABEL_WORK/$output"
