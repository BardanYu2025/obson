# 一份行情状态里，两个专家能否多记住真实的分钟转折

取原 P3 的两份 5,000 步检查点，分别继续训练固定分工和可学习门控。研究目标是还原已发生的最近 64 根一分钟 K 线。两边使用相同的共享编码器、价格读头、初始权重及预算；均交付一个 768 维状态。成功、停止和退回原 P3 的条件见[开训前决策卡](DECISION.md)。

## 在原 AutoDL 实例启动

保留原始数据、缓存、两份 P3 父权重和之前的 Python 环境。同一分支执行下列命令。脚本自动校验来源、做两种子两路的 CUDA 预检，再按顺序训练四路。预检和最终结果使用同一入口。

```bash
cd /root/autodl-tmp/obson
git pull --ff-only origin codex/babel-next
EXP=experiments/20261203_block_detail_experts_v1
nohup env PYTHONUNBUFFERED=1 bash "$EXP/scripts/first_batch.sh" > /root/babel-block-experts.log 2>&1 &
tail -f /root/babel-block-experts.log
```

新工作和下载目录默认在系统盘 `/root/babel-block-experts/work` 和 `/root/babel-block-experts/download`。原数据盘仅供读取已有缓存与起点。可先查看 `df -h /root /root/autodl-tmp`。按前轮同体量权重与四次导出估算，已有数据缓存时为新产物和临时恢复预留约 8 GiB；实际空间随断点、压缩率及中断包变化。可在第一次启动前用 `BABEL_EXPERT_WORK` 和 `BABEL_EXPERT_DOWNLOAD` 指定两个不同目录。训练每 64 步存盘、打印损失，若可用空间降到 2 GiB 以下，程序在对应的存盘周期检查处停下并尝试写中断回执。修复后在相同提交和目录重新执行启动命令即可续接。

- 默认读 `/root/autodl-tmp/babel_state_v6` 数据缓存。缓存未建时从 `/root/autodl-tmp/tqdata_2015` 重建，重建另占空间。可用 `BABEL_CACHE`、`BABEL_DATA_ROOT` 指定位置，只接受匹配的月份行情及映射。
- 父权重优先读 `/root/autodl-tmp/babel_reconstruction_fresh/runs/path64-P3-{42,43}`。也能从 `/root/autodl-tmp/download/babel_reconstruction_fresh` 的原始末步整包按 SHA 恢复。分别可通过 `BABEL_PREVIOUS`、`BABEL_PARENT_DOWNLOAD` 指定位置。[两份只读资产](configs/parents.json)
- 沿用可用的 PyTorch 2.8.0 / CUDA 12.8 环境，可以显式设置 `BABEL_PYTHON` 为解释器绝对路径。只做预检使用 `bash "$EXP/scripts/first_batch.sh" preflight`。本轮训练提交和环境会写入运行身份。[环境固定版本](requirements.lock)

## 每一步学什么

公开状态仍是 160 个固定事实坐标加 608 个学习坐标。原六层编码器、历史解码和描述头继续更新。借用 P2 在块平均价位上的优势作为监督目标，无需加载第二个模型。每一份状态配一个公开时间地址表，经原历史头先得到逐栏价格、量、仓。最近四个 16 根分钟块各增加价位修正和细节修正。当前栏、其他周期、远端或地址不足 16 根的块保留原读法；遮挡后仍有 16 个公开地址但缺有效事实的块学习剩余形状。

每块输入为 `[768 + 10]`，含条件化的单份状态和 16 个公开查询向量的均值。价位头经宽度 64 输出一个偏移，两个独立的宽度 64 的专家各输出 16 个细节值。两路都执行两个专家，参数个数一致。路由器经宽度 32 输出一个块权重，固定路为 0.5，门控路为 sigmoid。专家的加权输出先去均值；事实有效时，再去除两项由 P3 固定记录的粗走势分量。价位偏移统一加到块内每个对数收盘，细节只改变其余形状，再按原规则校正价量仓、由实体和影线恢复 OHLC。新模块共 176,674 个参数，公开状态仍为 3,072 字节。两个专家初值不同，同种子两路初值逐字节一致，两路的初始门权重和最终输出相同。

每步混合 32 道历史、16 道遮挡、16 道描述。三种描述期限各取支持该期限的真实样本。历史题保留原损失、1/4 分钟价差与四价监督。另加 0.25 倍完整 16 根平均对数价误差的 Smooth L1，以及 0.15 倍连续相邻分钟跌、平、涨的交叉熵。在训练期一分钟差分尺度下令最终收盘变化为 v，三类 logit 为 (−v, 0.5, v)。完整块按块等权，方向按有效相邻分钟等权；包括交易连续的接缝。没有联系的分钟跳过方向标签。AdamW 重置，学习率峰值 0.00005，5% 预热，再以余弦降到峰值的 10%，微批 8、有效批 64。各路使用相同训练题顺序、损失和裁剪，采样逐步签名。

## 实验交付什么

跑完先取系统盘下载目录下两份轻量结果：

- `expert-decision.json` 汇总两个种子的父模型、固定分工、门控、冻结门权重反事实，列出同刻转折、误报、训练指纹、绝对能力与六项保护、逐周结果和整包回执。
- `expert-prices.npz` 保存 512 段原价和北京时间定位字段，以及两种子的原 P3、固定分工、门控和固定门权重反事实四价，可直接画同一段实盘对照。时间以端点本地分钟加相对分钟偏移计算。门控权重按由远到近的四个块记录。
- 四份 `.tar.gz` 和同名 `.json` 为模型、优化器、RNG、数值及冻结程序的整包。每路结束校验压缩包、解到临时空目录，再用包内代码开新 CUDA 进程复算整份评分。保存包体及回执到独立存储，离机后核对 SHA 才完成备份。

手动复核某份包时，指定实际的包名和解释器。恢复目的目录须为新路径。

```bash
cd /root/autodl-tmp/obson
EXP=experiments/20261203_block_detail_experts_v1
py="$PWD/experiments/20261130_state_allocation_v4/.venv/bin/python"
archive=$(find /root/babel-block-experts/download -name 'P3-42-gated-*.tar.gz' -print -quit)
restored=/root/babel-block-experts/replay-P3-42-gated
PYTHONPATH="$PWD/$EXP" "$py" -m src.package "$archive" --restore-to "$restored"
BABEL_PYTHON="$py" bash "$restored/experiment/scripts/autodl.sh" replay --run-dir "$restored/run"
```

实验代码、数据制作和来源 SHA 见[代码清单](configs/source.json)。[封存前核对记录](reports/prescore/review.md)
