#!/usr/bin/env bash
# Check first, reuse the known CUDA environment without changing it.
set -euo pipefail
cd -- "$(dirname -- "$0")/.."
tmp=/root/autodl-tmp
dir="$tmp/babel-write-start-v1"
if [[ ! -s "$tmp/babel-price-geometry-v1/inputs/runs.json" && ! -s "$dir/inputs/runs.json" && ! -s "$tmp/babel-history-inputs.tar.gz" ]]; then
  for path in main mapping month_contracts/bars; do
    test -d "$tmp/tqdata_2015/$path" || { echo "缺少原始目录 $path，请上传配套的 babel-history-inputs.tar.gz 到 $tmp 后重试"; exit 1; }
  done
fi
df -h "$tmp"
nvidia-smi
bash scripts/autodl.sh env
