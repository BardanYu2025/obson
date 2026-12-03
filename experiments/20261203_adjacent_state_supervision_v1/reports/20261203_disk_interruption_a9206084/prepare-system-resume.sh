#!/usr/bin/env bash
# Run once on the same AutoDL instance. Copy only this trial, preserving all originals.
set -euo pipefail
data=/root/autodl-tmp
src_work="${BABEL_ADJACENT_WORK:-$data/babel_adjacent_state}"
src_export="${BABEL_ADJACENT_DOWNLOAD:-$data/download/babel_adjacent_state}"
target=/root/babel-adjacent-resume
repo="$data/obson"
[[ "$(stat -c %d /root)" != "$(stat -c %d "$src_work")" ]] || { echo "系统盘和工作目录在同一文件系统。请先扩容或腾空间。"; exit 1; }
[[ ! -e "$target" ]] || { echo "$target 已存在。请保留已有目录，避免覆盖断点。"; exit 1; }
[[ -d "$src_export" && -f "$src_work/.matrix.lock" ]]
# Prevent changes while copying. The original training process holds this lock during a run.
exec 9<"$src_work/.matrix.lock"
flock -n -x 9 || { echo "原训练进程仍在运行，停止复制。"; exit 1; }
want_commit=$(python3 -c 'import json,sys; print(json.load(open(sys.argv[1]))["release"]["commit"])' "$src_work/runs/P2-42-delta/run.json")
[[ "$(git -C "$repo" rev-parse HEAD)" == "$want_commit" ]] || { echo "代码提交和本次训练身份不一致。"; exit 1; }
for mode in control delta; do
  [[ -s "$src_work/runs/P2-42-$mode/complete.json" ]] || { echo "缺少 P2-42 的完成回执。"; exit 1; }
done
gib=$((1024 * 1024 * 1024))
copy_bytes=$(du -sb "$src_work" "$src_export" | awk '{n+=$1} END {printf "%.0f",n}')
free_bytes=$(df -B1 --output=avail /root | tail -1)
if (( free_bytes < copy_bytes + 10*gib )); then
  echo "系统盘空间不足以复制现有进度并预留 10 GiB。可改为给原数据盘扩容。"
  df -h /root "$src_work" "$src_export"
  exit 1
fi
stage=$(mktemp -d /root/.babel-adjacent-copy.XXXXXXXX)
echo "正在复制当前实验的工作文件和导出包，原件保留。"
cp -a -- "$src_work" "$stage/work"
cp -a -- "$src_export" "$stage/download"
for mode in control delta; do
  cmp "$src_work/runs/P2-42-$mode/complete.json" "$stage/work/runs/P2-42-$mode/complete.json"
done
mv -Tn -- "$stage" "$target"
[[ ! -d "$stage" ]] || { echo "目标目录有冲突，副本暂存于 $stage。"; exit 1; }
exec 9<&-
cd "$repo"
export BABEL_ADJACENT_WORK="$target/work" BABEL_ADJACENT_DOWNLOAD="$target/download"
nohup env PYTHONUNBUFFERED=1 bash experiments/20261203_adjacent_state_supervision_v1/scripts/first_batch.sh >> "$target/resume.log" 2>&1 </dev/null &
echo "已启动续跑，PID=$!。查看进度：tail -f $target/resume.log"
echo "最终结果会写到 $target/download/adjacent-decision.json"
