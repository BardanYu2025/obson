# 一分钟行情的远端记忆与四轮完整训练

**本轮只有一个比较。** 同一收盘独立解码此前全部四价时，在原有目标上加入等距离监督，能否让第 512 行找回最早的 64 根，同时保住最新价格、峰谷与影线。F01、F02、F05、F11。[事前判据和公式](DECISION.md) · [工程审查与证据](AUDIT.md)

两组各两种子，四路从相同规则的随机初始模型开始。同种子配对只改价格损失内位置对的权重。每路 39,681 步，四轮，每步四个 512 根母窗，每个窗口都收到 512 个截止时点的完整监督。单卡 96G，预检给出四路保守总估时，用户另行启动正式训练。两阶段都没有墙钟时限，不减轮次。预检更新不进入正式模型。自动停止点是四路末步、评测和恢复完成，或遇到错误。

## 部署与运行

使用发布离线包。先按仓库 docs/babel/PREFIX_PRICE_AUTODL.md 核对外部 SHA256、解包和环境。只用 tqdata_2015 的真实月份合约行情。默认查找此前核验过的 babel-event-memory-v3 或 babel-position-memory-v1 缓存，也可设 BABEL_CACHE。离线包内含对应报价档位表，训练无需其他实验的代码与权重。torch 2.8.0+cu128、numpy 2.3.3，重建缓存另需 pyarrow 26.0.1。环境检查失败才使用安装脚本，安装依赖需联网。先留至少 10 GiB 空间用于已核验缓存之外的实验文件。

~~~bash
cd /root/autodl-tmp/babel-prefix-code/20261223_prefix_distance_gpu_v1 &&
export BABEL_PYTHON=/root/autodl-tmp/obson/experiments/20261130_state_allocation_v4/.venv/bin/python &&
bash scripts/session.sh preflight
~~~

核对 Preflight passed、四路步数及时间估算后按需运行下列命令。只启动一次。掉线先确认进程，已中断时同一命令续跑。计划检查版本、设备、环境、数据、顺序和身份。不可在新配置下继续旧计划。

~~~bash
cd /root/autodl-tmp/babel-prefix-code/20261223_prefix_distance_gpu_v1 &&
export BABEL_PYTHON=/root/autodl-tmp/obson/experiments/20261130_state_allocation_v4/.venv/bin/python &&
bash scripts/session.sh run
~~~

## 观察与交付

- 工作目录 /root/autodl-tmp/babel-prefix-distance-v1。original 与 distance 各 381、382 两个种子。每 256 步及监测点存断点。每路的 learning.json 在监测点更新，history.json 为完整记录。按相同历史、相同截止时点看价格。切勿按不同权重的训练损失高低选模型。
- complete.json 为总回执。download/distance-review.tar.gz 含决策、配对分块差值、各路曲线、固定四条校准行情和各节点的价格读回、全前缀统计、逐位置干预、首尾窗口及影线追踪。优先带回它和同名 .json。
- 下载并私存四份 download/distance-{original,distance}-seed-{381,382}.tar.gz 与各自 .json。完整包包含模型、断点、初始配置、计划与地址、监测点快照、末步向量和复算样本。只在可信环境加载本人训练的权重。逐包离机核验后再决定机器资产的保留。未完整时保留整个目录和日志，interrupted-* 只代表中断。
- 固定脚本 scripts/offline.py 从已推送的提交及核验过的档位表构建离线包。原始行情与权重不进 Git。源码测试只使用人工输入，设 PYTHONPATH 为本实验目录后运行 python -B -m pytest -q 对应 tests 目录。
