# 15 万参数、4,096 步的学习评测

**问题**　给模型训练时见过的问法，换到后来行情，它有没有学会？看得见的改善是否来自第六项示例梯度？本项目只给下一次资源分配提供依据。

[评分与分流规则](DECISION.md) · [真实行情样本支持](configs/support.json) · [冻结的原实验](../20261216_example_readout_gpu_v1/README.md) · [原始严格判据](../20261216_example_readout_gpu_v1/DECISION.md)。2026 年 12 月 16 日，在本机收到原实验复核包之前单独登记。原预检、训练和输出不变，原实验对原题的裁决照录。新结果仅能决定是否有理由开展一次独立规模对照。

## 使用

无需重跑 GPU，无需下载中间断点。用户仍从 AutoDL 取 readout-review.tar.gz 和同名 .json。完整模型另行备份，复核包不能替代。已有缓存的本机从项目根目录运行以下命令。执行前需在原版本核验 Git 来源。

```bash
(
  set -e
  T=experiments/20261216_small_reader_eval_v1
  export PYTHONPATH="$PWD/$T" PYTHONDONTWRITEBYTECODE=1
  export OPENBLAS_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1 OMP_NUM_THREADS=1
  .venv/bin/python -m src.run "$HOME/Downloads/readout-review.tar.gz" "$HOME/Downloads/readout-review.tar.gz.json"
)
```

使用 Python 3.11 及以上和 requirements.lock。默认只读旧月份行情缓存，可在末尾加 --cache 指定同指纹目录。无需 PyTorch。拒绝未完成、错计划、错种子、不一致地址、向量不匹配和损坏归档。不解包模型、不加载 checkpoint。结果写入独立的 runs/复核包SHA256/assessment.json 和 scores.npz，运行目录不覆盖、不入 Git。复核后另按新报告追加结论。

## 复查范围

| 事项 | 已落实 | 限制 |
|---|---|---|
| 目的 F11 | 同题新行情、换长度、未教过的组合分别判 | 未见过组合的强对照不替代基础学习判断 |
| 架构 F05 | 对应零步、基础组、示例组都读 256 维 FP16 向量 | 地址向量在原程序读取过价格码，不能计到整窗 |
| 训练 F01 | 校验原训练表、初始身份和末步预算，读取训练曲线 | 无新增梯度或早停选模，不测中间权重的开发分数 |
| 验证 | 只算固定原型相似度、匹配准确率与配对差值 | 评测用开发窗。无法替代独立确认 |
| 数据 | 核实 1,373 个校准地址和 11,214 个开发地址。额外隔开时间块 | 跨品种指示例和查询品种分开。两边品种本身可能曾用于训练 |
| 工程 | 6 项合成检查覆盖造题、分母、时间与品种隔离、分流、曲线、模拟复核包到结果及损坏拒绝 | 尚未收到真实 GPU 复核包。该检查不证明真实学习收益 |
