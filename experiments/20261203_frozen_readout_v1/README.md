# 固定行情状态，比较逐根读与整段读

上一轮已在 5,000 步结案。在同一批行情的 2,712 个真实分钟峰谷上，P2 两次分别画对 67、115 个，P3 画对 338、326 个。这次问一个更窄的问题：给读头完全相同的 768 维行情状态，允许 64 个时间位置协同工作，能否画回更多真实峰谷？判据、误报代价和停止条件见[事前决定](DECISION.md)。本轮直接检验 F02 历史范围、F10 价格保留和 F11 冻结状态用途。F01 的三任务混训是已有状态的来源。编号沿用 [roadmap 中的任务定义](../../docs/babel/BABEL_ROADMAP.md)。

## 在上一台 AutoDL 实例启动

```bash
cd /root/autodl-tmp/obson
git pull --ff-only origin codex/babel-next
EXP=experiments/20261203_frozen_readout_v1
nohup env PYTHONUNBUFFERED=1 bash "$EXP/scripts/first_batch.sh" > /root/autodl-tmp/babel-frozen-readout.log 2>&1 &
tail -f /root/autodl-tmp/babel-frozen-readout.log
```

入口优先复用现有 PyTorch 2.8.0 / CUDA 12.8 环境，可用绝对路径 `BABEL_PYTHON` 指定。新机器需要可用的 NVIDIA 驱动和匹配锁定依赖的 Python（建议 3.11）。默认使用上轮月份数据缓存 `/root/autodl-tmp/babel_state_v6`。缺少缓存时从 `/root/autodl-tmp/tqdata_2015` 建立，并校验封存的快照和目录。此前的训练产物只读。读取顺序、原始运行 ID、末步文件、整包名和 SHA-256 见[四份来源清单](configs/parents.json)。

原训练目录是 `/root/autodl-tmp/babel_reconstruction_fresh`。若原目录不在，程序还可从 `/root/autodl-tmp/download/babel_reconstruction_fresh` 的四份原始完整末步包提取所需权重。可用 `BABEL_PREVIOUS`、`BABEL_PARENT_DOWNLOAD` 指定实际位置。上传过的查询明细只含历史预测；换机恢复需要原权重或完整模型包。

正常启动已包含设备预检。程序先检查四份权重、数据、旧报价复现和两种新读头各一步的更新与恢复，四份全过后开始正式拟合。若只想检查设备与来源，用 `bash "$EXP/scripts/first_batch.sh" preflight`。状态分块与读头每 128 步断点会显示进度。终端的 Ctrl+C 可退出上面单独运行的 tail。进程中断后同一版本、环境、路径重跑启动命令即可续接。每份状态的编码限三小时、每个读头拟合限两小时、每对产物限 4 GiB。实际耗时由实例决定。

## 两种读法怎样公平比较

| 项目 | 两边共同使用的条件 |
|---|---|
| 状态来源 | P2、P3 各用种子 42、43 的末步。P2 的 768 维均为学习量，P3 为 160 维事实与 608 维学习量。每个来源对 8,192 个拟合窗口与 512 个决策窗口各编码一次，两头读取同一状态缓存。 |
| 输入与输出 | 只给读头状态 `[B,768]`、64 个已发生分钟的公开查询 `[B,64,10]` 和时间地址。每层宽 256、共四层。输出参数 `[B,64,7]` 沿用原价格参数化，本轮从中取 OHLC `[B,64,4]`。原价用同一已知端点收盘还原。其余历史字段与当前描述使用原模型。 |
| 逐根读 | 每个分钟地址分别与状态交互，四层均按地址独立计算。P3 的原固定投影仍按每 16 根共享同一事实校正。 |
| 整段读 | 在同样四层中，将本地表征与四组注意力加权的邻近位置表征各取一半。四组按 1、4、16、64 分钟衰减；休市两侧屏蔽。两侧都是截至当前时刻已经发生的历史。P3 使用同一原投影。 |
| 拟合 | 两个头均从头开始，每头 2,107,911 个参数。每个来源两边初始化相同；逐步核对同一批 32 段的题序哈希。每头 2,048 步，覆盖 8 遍拟合题；比较相同曝光，实际算力随读法而异。只更新读头参数。 |
| 损失 | 沿用已用过的近 64 根价格项。四价对数误差占 1/2，同段 1 分钟及 4 分钟收盘变化误差各占 1/4；按训练期尺度计算 Smooth L1。分钟差按窗口内有效位置平均。参数、学习率、裁剪等见[固定配置](configs/design.json)。 |

训练与评测按月份合约独立取数。决策集在 2022 年第四季度，共 12 个市场周、91 个合约、11,904 个真实峰谷。与旧监测地址的近 64 根在同一合约上分开，仍属同一时期。实际收集到 11 个符合支持量要求的周，至少 8 周须改善。结论限于这些有完整真值的已见历史；终期和预留品种保留作独立确认。来源旧读头只读作第二参照。两种新头只在固定末步评一次。

## 跑完看什么

先取 `/root/autodl-tmp/download/babel_frozen_readout/readout-decision.json`。里面有四份来源各自的三个读头得分、投影前后指标、是否达标、冻结核对，以及四个完整包的名字和 SHA。两种读法若都未给出可复现的改善，结束这个问题。这个结果只能约束已试读头和预算，不能证明状态中没有转折信息。

下载目录中的四份整包和同名 `.json` 回执用于离机保存。每包包含冻结原模型、两个新读头、优化器、决策状态、原价与预测、代码和哈希。程序打包后自动逐文件验证。更换目录恢复时，用原运行的 Python 环境执行下列命令，并把 archive 换成实际文件名。

```bash
cd /root/autodl-tmp/obson
EXP=experiments/20261203_frozen_readout_v1
archive=/root/autodl-tmp/download/babel_frozen_readout/实际完整包名.tar.gz
restored=/root/autodl-tmp/babel-readout-restored
py=/root/autodl-tmp/obson/experiments/20261130_state_allocation_v4/.venv/bin/python
PYTHONPATH="$PWD/$EXP" "$py" -m src.package "$archive" --restore-to "$restored"
BABEL_PYTHON="$py" bash "$EXP/scripts/first_batch.sh" replay --pair-dir "$restored/run"
```

恢复目标须用新路径。独立重放从整包的状态与模型重新生成预测，并比对全部得分。若运行报错，请保留日志、最新 interruption 回执及已有整包；读头步数和完成状态都记录在原工作目录。真实 CUDA 验收以服务器运行回执为准。
