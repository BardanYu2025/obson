# 512 字节能否记住一段行情内部的先后

一根 K 线收盘后，只存一份历史状态。问过去一段区间里，长上影和下跌实体哪一个偏早？高点到稍后低点的最大跌幅有多大？向量能否同时答对这两类问题？本次比较写入时能否看见每 16 根内部的四个子段。详见 [训练与判据](DECISION.md)。

## 在 AutoDL 执行

仅在用户的单卡 CUDA 机器上启动。仓库已有分支 codex/babel-next。每段单独执行。代码清单 SHA 使用本轮交付值，脚本还会检查发布文件、Git 提交及已推送分支。

```bash
(
  set -eo pipefail
  cd /root/autodl-tmp/obson
  test "$(git branch --show-current)" = codex/babel-next
  git -c http.version=HTTP/1.1 pull --ff-only origin codex/babel-next
  git log -1 --oneline
  sha256sum experiments/20261215_position_memory_v1/release.json
  df -h /root/autodl-tmp
  nvidia-smi
)
```

启动器优先使用 BABEL_PYTHON 指定的解释器，再找本目录、旧 event、旧 v4 的虚拟环境及系统 Python。旧路径只用于解释器。无需旧权重。只有缺环境时才在仓库根目录运行下列命令。Python 3.11 至 3.13，依赖版本见 requirements.lock。

```bash
bash experiments/20261215_position_memory_v1/scripts/install.sh
```

先预检。默认只读核对 /root/autodl-tmp/babel-event-memory-v3/cache。无缓存则按封存清单用 tqdata_2015 在新目录构建，安装时需要 pyarrow。已有缓存若损坏则停止，不改旧文件。可将 BABEL_CACHE 指向另一份同哈希的只读缓存。缓存已就绪需留 3 GiB，重建需 7 GiB，均不含新装环境。

```bash
(
  set -eo pipefail
  cd /root/autodl-tmp/obson
  EXP=experiments/20261215_position_memory_v1
  export BABEL_DATA=/root/autodl-tmp/tqdata_2015
  export BABEL_WORK=/root/autodl-tmp/babel-position-memory-v1
  LOG=$(mktemp /root/autodl-tmp/babel-position-preflight.XXXXXXXX)
  echo "预检日志 $LOG"
  bash "$EXP/scripts/autodl.sh" preflight 2>&1 | tee "$LOG"
  test -s "$BABEL_WORK/plan-receipt.json"
)
```

只有出现 Preflight passed 或 Existing preflight verified 且命令成功才正式启动。预检模型全部丢弃。两次初始化各核对两组首批完全相同、三个梯度通路、第二步子段梯度、临时第 34 步断点、全包新进程恢复及第 35 步复跑。用训练数据实测速度和显存。按每种子 32 次成对更新的 p90、断点与导出耗时、数据核验、评测估算合计乘 1.5 再加 180 秒，余额不足直接停止。预检不会启动正式训练。

```bash
(
  set -eo pipefail
  cd /root/autodl-tmp/obson
  EXP=experiments/20261215_position_memory_v1
  export BABEL_DATA=/root/autodl-tmp/tqdata_2015
  export BABEL_WORK=/root/autodl-tmp/babel-position-memory-v1
  test -s "$BABEL_WORK/plan-receipt.json"
  LOG=$(mktemp /root/autodl-tmp/babel-position-run.XXXXXXXX)
  nohup bash "$EXP/scripts/autodl.sh" run > "$LOG" 2>&1 < /dev/null &
  PID=$!
  echo "监督进程 $PID 日志 $LOG"
  tail --pid="$PID" -n 40 -F "$LOG"
  wait "$PID"
  test -s "$BABEL_WORK/complete.json"
)
```

## 恢复与交付

两个种子依次运行。每行损失先列对照，再列候选，组内依次为顺序、幅度、排序。只支持原计划、相同卡型和环境。中断后重跑正式命令即可，已提交的两个模型一起恢复。可向监督 PID 发 TERM，保存点之间的进度需重算。异常记录在 download/interrupted-*，进程被硬杀时以最新完整的 latest.json 为准。总预算为预检、正式执行及恢复合计 7,200 秒，记录在 budget.json。两次命令之间空闲不计，强制断电可能保守多记约 10 秒。不得通过新建输出位置挑选结果。上限含运行内数据核验、打包与恢复，安装和拉代码另计。预留退出时间。重复启动有排他锁。

在 /root/autodl-tmp/babel-position-memory-v1/download 保留以下文件及各自 .json 回执。

- position-review.tar.gz 包含判定、逐窗输出、配对、地址和全步训练记录。复核发这个包和回执即可。
- position-pair-42.tar.gz 与 position-pair-43.tar.gz 各含一组配对模型、优化器、随机状态、代码、配置、计划和只供恢复验证的训练样例。每包都已在交付流程中要求全新进程解包核验。复核包无法替代模型。离机后按回执的 sha256 和 bytes 复核，再处理云端资产。
- complete.json 在工作目录根，仅全流程成功后写入。任何失败都不允许用部分种子或中间步作结论。

合成测试在仓库根用 `PYTHONPATH="$PWD/experiments/20261215_position_memory_v1" python3 -m pytest -q -p no:cacheprovider experiments/20261215_position_memory_v1/tests`。测试入口没有真实数据训练功能。
