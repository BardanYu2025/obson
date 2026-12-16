# 单摘要区间复查的输入修复

只补齐同一批次的真实数据算术 F01、F02、F03、F05、F11。上版从校准包误读仅开发包才有的 current_pred，读取时抛错，未输出任何真实算术结果。校准只用状态和原价事实，预测只在开发集计算边界影响时使用。此处明确不从校准取预测。新目录没有神经网络执行入口。已完成的合成比较留在上版，不重跑，不变更[原判据](DECISION.md)。[模型和算术说明](../20261216_span_transfer_v1/README.md)。

发布后在仓库根执行，输出在本目录 runs。原始数据族、地址和近远任务均保持原样。

```bash
EXP=experiments/20261216_span_transfer_v2
mkdir -p "$EXP/runs"
PYTHONPATH="$PWD/$EXP" VECLIB_MAXIMUM_THREADS=1 OPENBLAS_NUM_THREADS=1 "$PWD/.venv/bin/python" -B -m src.market experiments/20261216_reference_gpu_v2/runs/review_139952adcfe8 experiments/20261215_event_memory_v3/runs/pre_gpu/cache
```
