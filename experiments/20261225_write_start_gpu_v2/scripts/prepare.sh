#!/usr/bin/env bash
# Check first, reuse the known CUDA environment without changing it.
set -euo pipefail
cd -- "$(dirname -- "$0")/.."
tmp=/root/autodl-tmp
previous="$tmp/babel-write-start-v1"
for item in plan.json plan-receipt.json owner.lock seed-873-A/latest.json seed-873-A/step-512.pt inputs/bars.i8 inputs/runs.json; do
  test -f "$previous/$item" || { echo "缺少 $previous/$item，保留原目录"; exit 1; }
done
python3 - "$previous/seed-873-A/latest.json" <<'CHECK'
import json,sys
with open(sys.argv[1]) as f:
    checkpoint=json.load(f)
if checkpoint["step"]!=512: raise SystemExit("原训练断点与本次回放不符")
print("Found 873 A step 512. Preflight will verify its SHA256.")
CHECK
df -h "$tmp"
nvidia-smi
bash scripts/autodl.sh env
