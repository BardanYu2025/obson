# 相邻状态能否把一分钟的变化留在记忆里

上一轮让 64 个历史位置联合读出，四组最多比逐根读多命中 47 个峰谷。此次回到编码器。每过一分钟，模型先尝试从前后两个状态的变化中还原刚发生的 bar；过几十分钟后，再看它能否只凭最后一个状态把这段历史画回来。[有效与停止规则](DECISION.md)

## AutoDL 上一条命令启动

沿用上一台实例已有的数据、缓存、环境和原 path64 的四份 5,000 步权重。程序会先验证所有来源和数据，再对四个来源、两种梯度路线各做可丢弃的首步更新、断点恢复及第二步连续运行对账。八路检查全部通过后开始正式训练。

```bash
cd /root/autodl-tmp/obson
git pull --ff-only origin codex/babel-next
EXP=experiments/20261203_adjacent_state_supervision_v1
nohup env PYTHONUNBUFFERED=1 bash "$EXP/scripts/first_batch.sh" > /root/autodl-tmp/babel-adjacent-state.log 2>&1 &
tail -f /root/autodl-tmp/babel-adjacent-state.log
```

新工作目录为 `/root/autodl-tmp/babel_adjacent_state`，下载目录为 `/root/autodl-tmp/download/babel_adjacent_state`。每 64 步落盘并报告进度。相同提交、环境和目录重跑可续接。只做 CUDA 预检，可给启动脚本增加 `preflight` 参数。

| 输入 | 位置与恢复 |
|---|---|
| 分钟行情与缓存 | 优先验证 `/root/autodl-tmp/babel_state_v6`；缓存缺失时从 `/root/autodl-tmp/tqdata_2015` 建立，核对月份文件、官方映射和既有数据制作指纹。可分别指定 `BABEL_CACHE`、`BABEL_DATA_ROOT`。 |
| 四份起点 | 优先核对 `/root/autodl-tmp/babel_reconstruction_fresh/runs/path64-*` 中的原末步文件。也能从 `/root/autodl-tmp/download/babel_reconstruction_fresh` 下对应的完整末步包读出。[四份来源的文件名与 SHA](configs/parents.json)。路径可用 `BABEL_PREVIOUS` 和 `BABEL_PARENT_DOWNLOAD` 指定。旧读头结果 JSON 用于对照初始成绩，无法用来恢复编码器。 |
| Python | 提供绝对路径 `BABEL_PYTHON`，或由入口寻找之前实验的 PyTorch 2.8.0 / CUDA 12.8 环境。新机器建议 Python 3.11。普通依赖默认取清华源。[锁定依赖](requirements.lock) |

## 训练时发生什么

P2 的 768 个坐标由编码器学得，P3 含 608 个学习坐标及 160 个按规则写入的事实。每组从同一份父模型恢复编码器、历史头和描述头；两路都从头建立相同的 AdamW 状态及差分小网络。原历史头保持逐地址读，P3 的固定价格校正保留。

1. 每次更新照常混合 32 道历史回读、16 道遮挡与 16 道当前描述题。保留已有的近 64 根价格损失，主网络学习率峰值取 0.00005。两路接受完全相同的主任务、遮挡和预算。
2. 同一步再取两条真实月份合约的连续链。每条包含 5 个依次收盘的时刻，每个时刻独立生成因果输入并编码。五个状态形状为 `[5,768]`，相邻做差，得到四行。P3 的辅助头只使用学习部分，输入形状为 `[4,608]`。历史头在验收时仍使用完整 768 维状态。
3. 差分头只接收状态差。它有一层宽 128 的隐藏层，输出开盘相对前收、带正负号的实体及非负的上下影线。按拟合期标准差缩放，用 Smooth L1 在有变化的坐标上取平均。两链等权，该项系数为 0.25。差分头学习率峰值为 0.0002，各模块分别裁剪梯度范数到 1。对照路在差分处截断通往编码器的梯度；实验路让损失回到前后两个端点。两路的辅助头都学这道题。
4. 四个来源各分成两路。每路固定再训 1,024 步，合计 8,192 次正式更新。每路轮完事前封存的 2,048 条拟合链，每条链的四根新 bar 都受监督。相同训练地址、题序及初值有哈希核对。每路拟合限六小时，单路工作产物限 5 GiB，另预留下载整包空间。

每根 bar 的四个坐标为 `log(O/C前)`、`log(C/O)`、`log(H/max(O,C))`、`log(min(O,C)/L)`。给定前收可逐步求回 OHLC。逐文件对照原始行情发现，本次连续链的 8,192 个拟合分钟和 512 个局部评测分钟全部开在前收。按拟合期证据把第一项固定为零，实际向编码器回传的是实体和两根影线。局部四价绝对误差仍分别报告。相对前收基准误差分母为零时写 null。跨休市和换月行情不在这道局部题的适用范围。[资格与实际误差](reports/prescore/support.json)

## 怎样决定有没有用

主评测复用上一轮锁定的 512 段已收盘行情，只向原历史头提供最后一个状态和公开时间地址。64 根历史的原价由读出值与已知端点收盘还原。基线、实验路和未继续训练的父模型在同一组已知的 11,904 个真实峰谷上比较。主要结果至少多命中 596 个；在年龄 33～64 的 5,782 个峰谷上，比同预算对照至少多命中 174 个。还要通过误报、周稳定性、原价等保护项。独立终期和预留品种保留。同一架构的两个种子分别判定，固定末步一次决策。

另报两项定位结果。一项让差分头用前收重建刚发生的 bar，给出原价误差。另一项把 P3 固定价格校正前后的分钟结果并列。两项均不能代替单状态验收。六类旧任务保护误差另测，包含遮挡收盘、历史读回和当前描述。

## 跑完与恢复

先下载 `/root/autodl-tmp/download/babel_adjacent_state/adjacent-decision.json`。这个文件含四组对照的步数、题序、局部成绩、单状态成绩、保护项和八份可恢复整包的 SHA。每份包内有源代码、配置、完整末步模型与优化器、随机状态、训练轨迹、逐分钟真值、预测及端点状态。正式包和同名 `.json` 回执需另存，随后再核验离机 SHA。遇到中断，保留日志与 interruption 回执，同一实验入口可从已完成断点恢复。

要在同一 CUDA 环境复核某一份整包，可以从空目录恢复后重算全部评分。将路径中的 python 和 archive 换成实际位置，确保同版行情缓存可用。

```bash
cd /root/autodl-tmp/obson
EXP=experiments/20261203_adjacent_state_supervision_v1
py="$PWD/experiments/20261130_state_allocation_v4/.venv/bin/python"
archive=/root/autodl-tmp/download/babel_adjacent_state/实际文件名.tar.gz
restored=/root/autodl-tmp/babel-adjacent-restored
PYTHONPATH="$PWD/$EXP" "$py" -m src.package "$archive" --restore-to "$restored"
BABEL_PYTHON="$py" bash "$EXP/scripts/first_batch.sh" replay --run-dir "$restored/run"
```
