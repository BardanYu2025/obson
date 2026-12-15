# 用不重叠的两份历史观察检查顺序学习

仅有真实行情算术和合成 CPU 原型。没有 GPU 入口，不加载任何训练权重。复核问题见 [事前判断卡](DECISION.md)。实验使用本目录的相对导入，独立复制的旧样本地址函数及 SHA 登记在 configs/inputs.json。行情缓存只读，限定 tqdata_2015 的已核验月份合约。每个阶段在自己的非重叠窗口里选题，不用最终留出或校准段。

仓库根目录使用固定依赖环境。输出路径必须未占用。

```bash
G=experiments/20261215_disjoint_views_v1
export PYTHONPATH="$PWD/$G"
mkdir -p "$G/runs"
.venv/bin/python -m pytest -q -p no:cacheprovider "$G/tests"
.venv/bin/python -m src.synthetic "$G/runs/synthetic.json"
.venv/bin/python -m src.market experiments/20261215_event_memory_v3/runs/pre_gpu/cache "$G/runs/market.json"
```

合成网络用 5 通道输入（四价和可见标记），卷积后每 8 个位置写入 4 个数，核宽 16 的卷积有重叠。只允许 256 个半精度数进入读取器。按区间均匀取 8 个位置，对已学状态插值并由同一个两层网络变成 24 个数。独立卡片仅看被遮住的另一批原始观察，无绝对位置或品种。对照把 16 个时序参数取平均，候选保留相对位置。以两个向量差之间的内积除以 0.2 作配对分数。两次独立初始化，各组同起点同输入。每步用主干梯度范数的滑动均值倒数归一化两项损失，AdamW 学习率 0.002，全局梯度裁剪 1。

使用合成测试的 64 根、固定结构和人工背景只检验信息通路。真实数据上只做确定性比较，不执行这些网络。术语“卡片”仅指按另一种抽样方式单独观察的短行情。
