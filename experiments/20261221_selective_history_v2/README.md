# 只恢复真实训练区的算术核验

前版 src/check_support.py 的容器只实现 grid 数据，没有实现长度。影线题生成第一次调用 len(p) 即停止。只影响真实训练区题量计算。本目录只将这个循环上界改成 len(p.grid)，另换发布身份。其余算术、输入和 [原门槛](DECISION.md) 不变。CPU 人工行情继续使用前版冻结结果，不重训。禁止用真实样本执行模型或打开开发与留出。无 GPU 入口。核验缓存哈希、训练母对、格号、支持量、记录容量。失败保留日志。

```bash
export PYTHONPATH="$PWD/experiments/20261221_selective_history_v2"
export BABEL_CACHE="$PWD/experiments/20261215_event_memory_v3/runs/pre_gpu/cache"
.venv/bin/python -m src.check_support
```
