# 从价格还原到短期预测｜七层冻结验证（扩大读头训练集）

2026-12-28 · 真实执行由用户在 AutoDL 单卡启动。F01 数据、F02 价格、F03 顺序、F05 细节、F11 冻结用途，新增 N06 下的 F06、F09 短期预测检查。只用本目录即可完成七项，不先跑以前的验证包。[决策卡与数学口径](DECISION.md)

| 层 | 问题 | 可用信息 |
|---|---|---|
| 一 | 历史价格能否还原 | 原记录和价格解码器 |
| 二 | 换位置、换历史能否读出先后 | 原写入转置与两个共享方向 |
| 三 | 独立线性读头是否有用 | 只用学习向量，校准区监督 |
| 四 | 同类先后关系能否自然靠近 | 全库余弦，旧条件候选另报 |
| 五 | 未来 1、5、15 分钟涨、平、跌概率 | 余弦近邻、线性和两层非线性读头 |
| 六 | 未来 1、5、15 分钟收盘 | 预测对数变化，再用同一当前收盘换回报价 |
| 七 | 未来 15 分钟波动 | 预测相邻对数变化平方和的平方根 |

前三份冻结资产分别为 873-A、873-B、874-A 第 17,661 步。原价格模型和未训练初值都只读。开发区不更新任何预测器。前四项历史结论不取决于后三项。只研究已确认的历史窗口，不判实际交易收益，不开放最终留出。

## 在原机运行

使用新包 babel-seven-layer-v2.tar.gz，解压进入 20261228_seven_layer_gpu_v2。父目录 BABEL_PARENT 默认为 /root/autodl-tmp/babel-write-start-v2，需要其中 download 和 inputs。独立目录 BABEL_WORK 默认为 /root/autodl-tmp/babel-seven-layer-v2。三步使用同样的目录和环境。

1. 无卡核验用 `bash scripts/session.sh verify`。Python 3.11 以上标准库，核对发布、报价档、三份父包、模型来源、初值与原始输入哈希。此时不加载真实权重。
2. 上卡预检用 `bash scripts/session.sh preflight`。沿用原环境 torch 2.8.0+cu128、NumPy 2.3.3，自动找原虚拟环境，也可以指定 BABEL_PYTHON。核对时间断点、地址和真值可用数量，恢复并重放模型，测显存和耗时。只在校准区跑原价自检，另用合成输入测预测计算速度。无开发期模型评分。查看计划估时后再运行。
3. 正式运行用 `bash scripts/session.sh run`。后台执行并跟踪日志，Ctrl+C 退出跟踪。中断后同机同环境重发 run，核验并跳过有回执的阶段。不要同时启动多个进程。没有自动截止时间。

建议单卡 24 GiB 或以上，至少 15 GiB 空闲，分配器上限 18 GiB 或总量的 85% 取较小值。主机可用内存建议 16 GiB 以上。新运行要求数据盘至少空闲 24 GiB，建议预留 30 GiB。每路新增 298,135 个已发生的训练窗口，训练后与初值各前向一次。每 8,192 窗缓存校验，完成该路三档预测后释放自己生成的临时特征。中断后核验已完成阶段和临时分片，未完成的读头规模会重算。预检含满宽大库人工压力测试、实际编码和耗时折算，无硬时限。

## 取回什么

在工作目录核对 complete.json 及 summary.json。只有 status 为 completed 才代表七项都跑完。原价开发门槛失败仍会导出失败记录。正常有 44 份阶段回执。运行日志在 /root/autodl-tmp/babel-seven-layer-v2-run.*。保留原三份父包、原始行情、全部输出和大包。回传 download/seven-layer-v2-review.tar.gz 及同名 .json。

- curves/curves.html 为本地可读的十八幅图。三份模型各自按内容和额外尺度区分，三个主目标分别成图。curves/curves.csv 同列拟合、选轮、后段与开发误差，含全部输入对照。curves/result.json 记录同题配对区间。
- 每份权重下的 predict 是旧季度小库参照。predict_small、predict_medium、predict_large 给出三档训练的拟合历史和选择。future_scores 及对应后缀记录开发成绩。summary.json 的 decision.predictive 只用大档双 A。开发探索不用于交易判断。
- 测试命令在本目录执行 python -m pytest -q。人工反例用 python -m scripts.artificial。资格复算用 python -m scripts.support 输入目录 报价档表，全程只做时间与报价算术。
