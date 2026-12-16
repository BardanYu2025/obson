# 保住局部顺序后，一份状态能否支持新的行情问题

2026-12-16。F01 训练、F02 历史、F03 滑窗、F05 容量、F11 换题。一个独立的 CPU 研究单元，锁定基准、问法、架构对照和判断。依据见[上轮结案](../20261216_frozen_order_gpu_v2/reports/20261216_development_51238ce5/review.md)。保留原模型及判定，本包没有真实训练入口。

## 可复核范围

运行前查 [决定规则](DECISION.md)、[旧能力和回执](configs/retention.json)、[数据来源](configs/source.json)、[复制记录](configs/copies.json) 和 [预算](configs/plan.json)。只在固定仓库根，以 Python 3.13 和 requirements.lock 的环境执行。已有结果不覆盖。需要本地已有且哈希相符的月份行情缓存、只读特征导出与原始审计归档。缓存只从 tqdata_2015 派生。禁止用不同市场族填补。

```bash
E=experiments/20261216_price_evidence_v1
export PYTHONPATH="$PWD/$E" PYTHONDONTWRITEBYTECODE=1
export OPENBLAS_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
.venv/bin/python -m pytest -q "$E/tests" -p no:cacheprovider
.venv/bin/python -m src.run
```

程序要求已推送版本。市场算术和独立生成的合成模型分开。前者核对旧价格、顺序和真实样本，复算旧摘要与强对照的示例检索。后者只消费自己生成的整数序列，不能读取任何真实权重。运行写入本目录 runs/screen，包括校准与开发地址、问题开始位置、原值和基线答案、模型首尾指纹、逐任务梯度及结果清单。complete.json 最后写出。只归档轻量报告和复现指纹，合成网络无部署授权或可用权重。

每分钟、5 分钟、15 分钟分别计数，输入均为同一合约同一周期的完整历史，不提供产品、周期、日历、量仓或未来。首根到当前不足 512 时按实际长度保存，满窗后只保留最近 512。独立的滑窗检查来自合成数据。真实新题仍只测满窗。真实顺序检查用原来的三个时点。不得合并为已验证全部前缀。
