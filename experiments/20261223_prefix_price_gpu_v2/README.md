# 每次收盘独立读回，最早的价格能记多久

2026-12-23。训练 F01、逐根价格 F02、单行读取 F05、复用边界 F11。需求 N01 至 N05、N07 至 N09。单个研究决定是完整价格主监督在真实同周期月合约上能否给出可复核的历史记忆。上一轮两组局部响应对照未达双种子标准。保留固定架构，价格、相邻收盘变化、长度都从同一行训练，影线、转折只诊断。无继承权重，无辅助选择头，无语义或预测判决。做到一次有界诊断就停。

两个种子独立重置，同一套评测母窗，锁末步，无最佳点挑选。每次更新 4 个 512 根母窗，逐前缀全计。预算首选每种子 8192 步，按预检同时锁 8192、6144 或 4608，最低档也不减少前缀。单卡 32 至 96 GiB，预检预计 60 分钟内，正式估算上限共 12 小时，预检和正式分开启动。预检不承诺精确耗时，不以开发结果调预算。只用训练区的固定行情测梯度、吞吐、恢复、评价管线。预检失败不启动。正式只由用户在 AutoDL 启动。

统一观察同一收盘改变起点、固定起点逐次收盘。原始行情、同字节存储、典型或零影、未训练、只给模长及更换方向都是参照。主判取实际导出后读价。按距离、同根跨时刻、单根改一档、转折召回与误报分开。任一内容底线未过不认完整记忆，样本不足不下结论。即使通过也只准备独立确认，不开最终留出，不晋升。缺陷先定位，禁止换门槛复活。

## 操作

[架构、损失、预算和判据](DECISION.md) · [复查记录](AUDIT.md)

把核对过外部 SHA256 的发布归档解到 /root/autodl-tmp/obson/experiments 下。预期顶层目录为本实验 ID。离线归档含发布回执和档位表，不含行情、模型或 Python 包。复用已有的 torch 2.8.0+cu128、numpy 2.3.3 环境。脚本只借用解释器，启动时会打印代码目录与版本。无匹配时才执行安装命令。原行情在 /root/autodl-tmp/tqdata_2015。自动识别已验证的 babel-event-memory-v3 或 babel-position-memory-v1 缓存，也可指定 BABEL_CACHE。没有缓存时需原数据、pyarrow 26.0.1 和额外磁盘。直接 Git 运行且没有离线档位表时，要求同库 metadata/futures_symbol_info.csv 快照可验。

~~~bash
cd /root/autodl-tmp/obson
EXP=experiments/20261223_prefix_price_gpu_v2
bash "$EXP/scripts/autodl.sh" env
# 仅在缺环境时单独执行 bash "$EXP/scripts/install.sh"
bash "$EXP/scripts/session.sh" preflight
~~~

预检会执行真实训练区的小规模 GPU 更新和独立进程恢复，全部丢弃作正式初值的资格。完成后核实总估时和两个种子共同步数。以下单独启动，原计划下断电恢复也用此命令。每 256 步落盘，保留最近两份。训练持有文件锁。重复调用拒绝双开，完成后不重复训练。正常退出前台日志跟踪不会终止 nohup 下的训练。

~~~bash
cd /root/autodl-tmp/obson
bash experiments/20261223_prefix_price_gpu_v2/scripts/session.sh run
~~~

结果根为 /root/autodl-tmp/babel-prefix-price-v2。以 complete.json 和 download 下的回执为准。prefix-price-review.tar.gz 供审核，包含步骤与梯度记录、按距今位置的原价误差、影线响应、峰谷与误报、固定样例、同一根逐次读回。prefix-price-381.tar.gz、prefix-price-382.tar.gz 各有权重、优化器、随机状态、步数、地址、模型源码、九个视角的开发向量与样例。下载三个包和各自 .json，另行核对离机 SHA。包内含市场样例，私下保存。中断看 download/interrupted-* 和日志，保留整个工作目录。中断信息不作完整包。不开独立留出。

## 本地复核

在项目根目录设置 PYTHONPATH 为本实验绝对路径。运行 python -B -m pytest -q experiments/20261223_prefix_price_gpu_v2/tests。只生成合成数据。部署脚本 scripts/offline.py 从已推送的发布提交打包，参数为经核对的独立档位表和未占用的输出文件名。档位表按 src/data.py 的 ticks 逻辑生成，取缓存中非 final 的月份合约交集，经键排序的紧凑 JSON，无尾换行，校验见 configs/binding.json。

## 本次修正

原版尚未收到正式训练结果。新版纠正批内位置导致的影线因果检查误停，并对 648 个开发母窗的每一次收盘逐根读价。训练网络、目标、数据和预算档位不变。详见 [完整普查](DECISION.md) 和 [人工反例](CHECKS.md)。审查完整率时查 prefix_census。passed_both 仅为原九视角诊断。完整包中 observations 保存九视角全部开发向量，isolated 额外保存首个开发母窗的 512 行。其余母窗的所有收盘仅存普查统计和长度、整段标记。
