# 12 月 15 日开训审计

**结论为可以由用户启动 CUDA 预检。** 训练入口和冻结条件维持不变。预检通过后看显存峰值和四路预计更新工时，再决定是否启动正式训练。未操作 AutoDL，未用真实权重运行行情。审计范围为 [54 个发布文件](../../release.json)中的 25 个运行模块和两个 Shell 入口，逐段核对[方案](../../README.md)、[事前判据](../../DECISION.md)及对应配置。另做独立复算和 39 项本机测试。复核数据见[审计记录](audit.json)。

| 环节 | 审到的实现 | 复核结论 |
|---|---|---|
| 输入和地址 | [交易日及边界](../../src/calendar.py)、[合成](../../src/prepare.py)、[采样](../../src/topics.py) | 月份合约给四价，官方映射定交易日及换月，主连仅核时钟。同周期 513 根取前后两窗。训练期、合约、周期、品种与边界逐地址核验。1、5、15 分钟各 65,536 个父窗抽取，不能当作等量独立行情 |
| 编码与读取 | [区间](../../src/geometry.py)、[网络](../../src/model.py)、[推理](../../src/inference.py) | 8 层宽 256、四头，序号 RoPE，32 个区间共享编码，各自产生 192 个形态数与 64 个强度数。逻辑第 32 行来自完整 512 根。两组均开启有序汇总。单行在首次投影之前就被分离，解码只读该行。完整路径额外读取 31 行。首开只负责将相对值变回报价 |
| 联合训练 | [事件](../../src/events.py)、[损失](../../src/loss.py)、[参数更新](../../src/train.py) | 结构、组别任务、两路均分的价格损失经校准后一次更新。rank 在四个对外尺度上排序。event 从各行形态读 2,700 个过程事实，含分次停留差值。两组都约束重叠部分的 511 个实体和影线、510 条收盘变化。遮挡只做诊断。组别比较还包含训练读头和任务尺度差异 |
| 共同预算 | [预检和启动](../../src/cli.py) | 两个种子分别核对所有共用初始参数，两个方法每个种子共用初始值一致。预检试更新使用临时模型，正式从零开始。两组共用微批上限、数据流和学习率日程。每路 12,288 步，每 256 步审计与轮换断点。缓存来源文件中 4,096 步等历史字段未进入训练 |
| 复用问题 | [换题](../../src/challenges.py)、[读出](../../src/transfer.py)、[同题核验](../../src/same_window.py) | 主判为一分钟最近 64 根行的先后、持续和反复。整窗题、用整窗答近期题、计数、定位和检索分开。只用冻结形态坐标，训练区拟合，开发区配对，未打开最终留出 |
| 历史价格 | [整段](../../src/evaluate.py)、[物理判据](../../src/score.py)、[独立读取](../../src/single.py) | 对照单行、完整、反转、错配和等字节余弦压缩。每 64 根分别报告。独立线性读收盘只用一分钟，在 8,192 个训练窗拟合。每个周期各有一个错配窗口被重复使用一次，复用都在同一市场块内，每对目标与错配时间不重叠。独立证据按市场块处理。15 分钟仅 8 块。两种读法都失败仍不能证明容量不足 |
| 保存与恢复 | [脚本](../../scripts/autodl.sh)、[导出](../../src/package.py) | 本机通过正式脚本的 prepare，从唯一原始目录重建的来源回执、目录索引与二进制缓存完全一致。独立进程恢复在本机只用合成样本。真实 CUDA 的预检恢复及末步完整包恢复、离机 SHA 核对待执行 |

## 从真实训练区单独验算价格坐标

从第 1 至第 12,288 步均匀抽 128 批。核对每对窗口的共同 511 根完全对应。用真实四价反推出各层拆分比例，给定整段真实聚合四价逐层分回，核对 4,096 个窗口，包括 829 个零振幅父段。最大误差约 2.56 × 10⁻¹³ 对数基点。此处使用真值，验证的是坐标变换、平段及滑窗对齐。真实推理的父段和拆分比例均由网络预测。

## AutoDL 操作

保留现有环境和原始行情。已有兼容环境时不安装依赖。首次运行建议数据盘空余 16 GiB 以上，含缓存，安装新环境另计。环境不匹配再在仓库根目录执行 `bash experiments/20261215_event_memory_v3/scripts/install.sh`。设置过失效的 BABEL_PYTHON 时先执行 `unset BABEL_PYTHON` 以便自动探测。

```bash
(
  set -eo pipefail
  cd /root/autodl-tmp/obson
  test "$(git branch --show-current)" = codex/babel-next
  git pull --ff-only origin codex/babel-next

  EXP=experiments/20261215_event_memory_v3
  export BABEL_DATA=/root/autodl-tmp/tqdata_2015
  export BABEL_WORK=/root/autodl-tmp/babel-event-memory-v3
  echo "572a6eaa0efdf303ca92cc6a12d7e8037659de438dc10eab7582db4812d8f897  $EXP/release.json" | sha256sum -c -
  df -h /root/autodl-tmp
  nvidia-smi
  LOG=$(mktemp /root/autodl-tmp/babel-event-v3-preflight.XXXXXXXX)
  echo "预检日志 $LOG"
  bash "$EXP/scripts/autodl.sh" preflight 2>&1 | tee "$LOG"
  test -s "$BABEL_WORK/plan-receipt.json"
  echo "预检通过，可以核对预算"
)
```

首次应看到 Locked four runs of 12288，已有计划则显示 Using locked plan。估时只含更新。预检成功并接受预算后执行下段。续跑使用相同命令，复用原计划，日志另存。

```bash
(
  set -e
  cd /root/autodl-tmp/obson
  EXP=experiments/20261215_event_memory_v3
  export BABEL_DATA=/root/autodl-tmp/tqdata_2015
  export BABEL_WORK=/root/autodl-tmp/babel-event-memory-v3
  test -s "$BABEL_WORK/plan.json"
  test -s "$BABEL_WORK/plan-receipt.json"

  LOG=$(mktemp /root/autodl-tmp/babel-event-v3-run.XXXXXXXX)
  nohup bash "$EXP/scripts/autodl.sh" run > "$LOG" 2>&1 < /dev/null &
  PID=$!
  echo "训练 PID=$PID  日志=$LOG"
  tail --pid="$PID" -n 30 -F "$LOG"
)
```

看到 Development complete 后，从 /root/autodl-tmp/babel-event-memory-v3/download 带回 development-review.tar.gz 及同名 .json 回执。四个完整权重包和各自回执单独留存。
