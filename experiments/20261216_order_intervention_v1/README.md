# 逐根状态的受控干预，样本与冻结模型登记

F02 过去内容、F03 换窗、F05 压缩、F11 独立读取、F01 零步对照。本目录只做真实报价的合法性与分母核对，未实现 GPU 部分。已有双种子模型的来源和应核对的档案见 [清单](configs/plan.json)。没有读取权重。[来源和最小复用范围](configs/source.json)。

同周期、同合约的 tqdata_2015 月份行情。正常闭市按已发生的栏计，源端补平、缺栏、换月、跨训练分区均截断。沿用已核验缓存和同一时间块内同品种不重叠的 1,023 根父段。校准来自 2022 年四季度，开发为 2023–2024，留出不索引。1、5 分钟按 28 自然日共同分块，15 分钟按 84 日。已有窗口的终点为 512、513、639。三次读取同一对，父段只算一票。所取位置固定在 255、256，1 起算，不因哪一对更容易而改变。

分别尝试只互换两个真实最高价或最低价。两值必须不同，改后每根仍满足报价范围且高大于低。收盘、开盘、未交换的字段、全部其他行、全窗最高与最低数值及首末保持原样。两根最高或最低出现的先后一定反转。干预只用于诊断，不把替换后行情说成实际成交，不拼进训练集。

根目录，Python 3.12 与 requirements.lock。结果独占写在 runs/screen/result.json。

```bash
EXP=experiments/20261216_order_intervention_v1
export PYTHONPATH="$PWD/$EXP"
.venv/bin/python -m pytest -q "$EXP/tests"
.venv/bin/python -m src.study experiments/20261215_event_memory_v3/runs/pre_gpu/cache
```
