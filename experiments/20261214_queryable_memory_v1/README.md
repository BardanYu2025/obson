# 一份 K 线记忆能否脱离原查询网络复用

2026 年 12 月 14 日。历史记忆与表示复用（F01、F02、F03、F05、F11）。这是一个独立的从零实验。四路只比较第 6、10 层的前馈网络。两组都用交易序号 RoPE、额外间隔偏置、同轴读写和相同的联合监督。旧模型未作为初值。真实训练由用户在 AutoDL 启动。

[技术报告](../../docs/babel/K线行情记忆与语义向量技术报告_时间对齐与专家对照.pdf) · [判据与停止](DECISION.md) · [配置](configs/design.json) · [数据核对](configs/support.json) · [审查记录](reports/20261214_release_audit/review.md)

## AutoDL 单卡运行

默认仓库为 /root/autodl-tmp/obson，分支为 codex/babel-next。训练数据只使用 /root/autodl-tmp/tqdata_2015 的 main、mapping、month_contracts/bars。不要在项目目录解压数据。缓存约 2.6 GiB，首次预检在缓存完成后要求另有 16 GiB 可用。已有环境建议先留 20 GiB 以上。新装 PyTorch 与下载缓存另占空间。

```bash
cd /root/autodl-tmp/obson &&
test "$(git branch --show-current)" = codex/babel-next &&
git pull --ff-only origin codex/babel-next &&
df -h /root/autodl-tmp
```

脚本按顺序检查本目录的 .venv、既有 20261130_state_allocation_v4/.venv 和系统 python3。只借用解释器，禁用外来 PYTHONPATH。检测版本为 PyTorch 2.8.0 + CUDA 12.8、NumPy 2.3.3、PyArrow 26.0.1。指定 BABEL_PYTHON 时须给绝对路径。找不到兼容环境时，在仓库根目录执行以下安装命令。已有兼容环境跳过安装。

```bash
bash experiments/20261214_queryable_memory_v1/scripts/install.sh
```

**直接启动及断点恢复用同一条命令。** 下面先检查当前路径及发布文件，再启动一个后台进程。运行中再次执行会由目录锁拦截。tail 中按 Ctrl+C 只退出日志查看。每次启动生成新日志，日志路径由命令打印。

```bash
cd /root/autodl-tmp/obson && (
  set -e
  EXP=experiments/20261214_queryable_memory_v1
  test -f "$EXP/release.json"
  LOG=/root/autodl-tmp/babel-queryable-memory-$(date +%Y%m%d-%H%M%S).log
  nohup bash "$EXP/scripts/autodl.sh" run > "$LOG" 2>&1 < /dev/null &
  echo "PID=$! 日志 $LOG"
  tail -n 40 -F "$LOG"
)
```

默认输出 /root/autodl-tmp/babel-queryable-memory。可用 BABEL_WORK 和 BABEL_DATA 指定独立输出与同一数据根目录。恢复时沿用同一输出目录、发布版本与设备架构。请勿清除 plan、source、cache、latest、steps 或权重。需要停止时先用 ps 和 /proc/PID/cwd 确认刚才打印的 PID 仍在运行本目录的 src.cli，再发 SIGTERM。每 256 步原子发布一次断点。突然断电最多需要重算尚未落盘的部分。可捕获的异常在 download/interrupted-* 留下诊断和最近断点的硬链接。硬链接与服务器内的归档都不算离机备份。

## 各入口做什么

在仓库根目录用 bash experiments/20261214_queryable_memory_v1/scripts/autodl.sh 加以下参数。无需顺次执行各入口。

| 参数 | 行为 |
|---|---|
| prepare | 只构建或核验缓存、核对题库和覆盖，不运行模型 |
| preflight | 加上 CUDA 校准、完整更新、梯度、隔离、恢复与显存预检。保存 plan 后退出，正式训练仍从零开始 |
| run | 自动完成上述工作，按 dense-42、moe-42、dense-43、moe-43 串行训练、评价和打包。已完成的组校验后跳过 |
| evaluate 或 export | 仅在对应训练已达末步时补做开发评价与打包。不会补训 |
| restore --directory 绝对路径 | 对自己已验 SHA 的完整包在空目录解开后，使用包内 experiment 下的脚本执行。路径指向含 members.json 的解包根目录 |

没有 24 小时截止。预检试 16、8、4 个母窗，选两组均有显存余量的最大值。完整逻辑批始终为 16 个母窗。连续 64 批仅测初始损失和温度，随后按各组 3 次完整更新测成本，含一次梯度核查。预估用时只计更新，另计保存、打分和导出。正式步数不随卡速变化。

## 输入与实现

- [原始处理](src/prepare.py) 只用真实月份 OHLC。main 只作时钟旁证，mapping 确定日历及换月。跳过无效价格、补齐平栏，遇真实断点切段。先隔离时间与品种，按交易时段聚成 1、5、15 分钟单周期窗。原始清单与确定性目录 SHA 固定。configs/market-source.json 是原缓存身份的一部分，历史网络参数和步数不参与本轮运行。60 分钟无满窗。
- [编码](src/model.py) 从 512×6 经局部卷积、12 层 512 维因果注意力写 28 行，后四行用相同参数对 16、64、256、512 根独立重置后缀。每个满窗保存 32×256 FP16。推理保留路由偏置，停用负载更新。第 6、10 层前馈组内共享部分与 Dense 同种子对应通道完全同初值，其余公共层同步初始化。
- [出题](src/topics.py) 与 [目标](src/loss.py) 由训练区行情自动构造。每步从母窗产生两个相邻完整窗口。结构、检索、价格同步反传。完整状态差值、遮挡只作诊断，重叠部分一致性参与价格训练。检索排序与四尺度直接监督不经过问答头。
- [训练](src/train.py) 只按固定步数训练。正式种子 42、43 各 24,576 步。AdamW，预热 1,024 步，最大学习率 1e-4 后余弦降到 1e-5。每 256 步记录梯度内积、同批更新前后损失及专家负载。步号唯一确定调度、采样和问题种子。校准与微批锁定后四路共用。跑完各自独立评价，最后作同种子配对。
- [使用](src/inference.py) 中 load_encoder 自动识别 Dense 或 MoE 的 encoder.pt。encode 的 rows 为经过 Market 校验的同合约窗口地址。只查一种尺度时传 scale=256 等。search 只算距离，调用方须按版本、周期、尺度和历史可用性筛库。复盘需完整记忆、同组 price.pt 和首开锚。禁止把不同组的坐标混入同一索引。

## 要下载什么

工作目录的 download 下有 development-review.tar.gz 与同名 .json，含四路配置、日志、开发图、逐例结果、向量和完整包回执。先把这两个文件交回核对。默认还可从 /root/autodl-tmp/download/babel-queryable-memory 进入同一目录。服务器上保留四份独立的 dense-42、moe-42、dense-43、moe-43 的 .tar.gz 及各自 .json，另作离机备份。完整包内含源码、冻结配置、数据来源清单、末步参数、优化器、随机状态、独立编码器与价格头、恢复样例和评价记录。原始行情不打入 Git 或模型包。没有按开发成绩选择的最佳中途权重。

## 合成检查

仅在本实验目录以相容的本地环境运行 python -m pytest -q 和 python -m tests.synthetic_audit。后者使用合成 OHLC，分别执行全尺寸更新、恢复并核对独立编码器。真实行情的模型训练、读取真实权重和 GPU 恢复只在 AutoDL CUDA 进行。
