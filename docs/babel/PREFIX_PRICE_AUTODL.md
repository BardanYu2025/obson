# AutoDL 单行价格记忆操作单

正式代码提交 6d35308ce4700fd1df6e803714a5a5cbef8eb600。参见[实验判据](../../experiments/20261223_prefix_price_gpu_v2/DECISION.md)和[发布复查](../../experiments/20261223_prefix_price_gpu_v2/AUDIT.md)。以下是仓库外部署方案，代码、行情和训练结果分开。不要同时执行 Git 目录版和离线版。

仅用本次修订包。旧包和新包目录隔离，不沿用旧计划。新版将未来改动前后的同一批位置配对，并增加所有收盘的独立读价，预检会重新估时。

## 上传与核对

把本机 artifacts/babel-prefix-price-v2.tar.gz 原名传到 /root/autodl-tmp/。不用上传旧权重。默认从现有行情缓存核验，找不到才从 tqdata_2015 重建。缓存保留时建议可用空间至少 5 GiB，重建时建议 10 GiB 以上。环境命令只借用 Python。新机仍需原行情或同一份已核验缓存。

~~~bash
(
  set -euo pipefail
  cd /root/autodl-tmp
  PKG=babel-prefix-price-v2.tar.gz
  echo "61385262edd6d23bc7d0029da14a727f87c2c4ab1ef4ae60cce654f49638ee6f  $PKG" | sha256sum -c -
  mkdir -p babel-prefix-code
  EXP=babel-prefix-code/20261223_prefix_price_gpu_v2
  if [ ! -e "$EXP" ]; then
    tar -xzf "$PKG" -C babel-prefix-code
  fi
  echo "8f734de244100e5ada09fb6175147fc379ad7ab3a594b685a6dbed1944688d73  $EXP/release.json" | sha256sum -c -
  df -h /root/autodl-tmp
  nvidia-smi
  export BABEL_PYTHON=/root/autodl-tmp/obson/experiments/20261130_state_allocation_v4/.venv/bin/python
  bash "$EXP/scripts/autodl.sh" env
)
~~~

如果环境检查明确报告 No compatible environment，单独执行下行，完成后再跑上面的检查。仅安装依赖这一步需要联网，安装环境需要额外磁盘。

~~~bash
bash /root/autodl-tmp/babel-prefix-code/20261223_prefix_price_gpu_v2/scripts/install.sh
~~~

## 预检

~~~bash
cd /root/autodl-tmp/babel-prefix-code/20261223_prefix_price_gpu_v2 &&
export BABEL_PYTHON=/root/autodl-tmp/obson/experiments/20261130_state_allocation_v4/.venv/bin/python &&
bash scripts/session.sh preflight
~~~

核对 Preflight passed、共同步数和 guarded 估时。遇到错误保留日志，不能跳过预检。若已有通过回执会复核身份并复用计划。

## 正式训练或中断后恢复

~~~bash
cd /root/autodl-tmp/babel-prefix-code/20261223_prefix_price_gpu_v2 &&
export BABEL_PYTHON=/root/autodl-tmp/obson/experiments/20261130_state_allocation_v4/.venv/bin/python &&
bash scripts/session.sh run
~~~

只启动一次。脚本自动后台训练并跟踪日志。中途退出跟踪不等于训练停止，进程锁拒绝重复运行。每 256 步留断点，重启时按原步数和采样顺序恢复。预检 60 分钟，正式保守估算两种子共 12 小时以内，单次正式进程也有 12 小时保护。真实总用时看硬件、IO 和中断。

## 结果

~~~bash
cd /root/autodl-tmp/babel-prefix-price-v2 &&
test -s complete.json &&
cat complete.json &&
ls -lh download/prefix-price-*
~~~

请核对三个包及对应 .json，再把 prefix-price-review.tar.gz 和它的 .json 用于复核。prefix-price-381.tar.gz 与 prefix-price-382.tar.gz 是完整包，应保存至本机或独立存储后核验，不能用轻量报告代替。

两个种子的 results.json 中，prefix_census 按各截止时间分别列出完整前缀和末行全对数。decision.json 的 passed_both 只代表原九视角诊断，整段请另查 all_bars_of_all_prefixes_both。不要把完整模型包和旧版同名下载相互覆盖。
