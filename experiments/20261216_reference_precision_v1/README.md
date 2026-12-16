# 同价反复出现时，解释行情该用哪一份价格

2026 年 12 月 16 日 · F02、F03、F11。仅一次合成补充复核。[主实验](../20261216_stable_content_v1/README.md)已按 [原判据](../20261216_stable_content_v1/DECISION.md)结束。真实价格算术发现半精度局部量累计可能打破同价关系。这里独立复制最小模拟器、状态结构和统计函数并核验四个只读合成快照。SHA 见 configs/origin.json。不依赖其他实验模块。

写入 H 仍为两个可逆加法耦合，4,096 字节。训练过的 U 汇总器接收同一份 H，另一路价格坐标在本次写入时直接取相对于窗首开的原始对数收盘，或照旧由 H 反解并累计得到。两种方式都对 first 提供窗首相对价及末收，对 current 提供相对末收价及末收。没有将原始价带到摘要的下游读头。只在编码时替换该坐标，变更后只凭 H 不能精确重建 U，需同时保存 512 字节的 U。

复核同一 510 根相对两次末收的三根以上连续段变化。每个模型、每种输入各自用新模拟银行读取，岭正则和判分同主实验。拟合银行和测评随机种子在 configs/grid.json 冻结。1 和 3 个合成基点仅模拟同价，不等于中国期货所有品种的真实报价档。无梯度、无真实训练。详细范围见 [判据](DECISION.md)。

```bash
(
  set -e
  export PYTHONPATH="$PWD/experiments/20261216_reference_precision_v1" PYTHONDONTWRITEBYTECODE=1
  export OPENBLAS_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
  PY="$PWD/.venv/bin/python"
  "$PY" -m pytest -p no:cacheprovider -q "$PYTHONPATH/tests"
  for mode in primary stress; do
    for seed in 42 43; do
      "$PY" -m src.check "$mode" "$seed"
    done
  done
  "$PY" -m src.check review
)
```
