# 一条 K 线向量能否直接比较两段行情

第 188 步，F01 数据资格、F02 逐价、F03 先后、F05 表达、F11 关系复用。只检查已有的 873-A、874-A、873-B，全部固定在 17661 步。真实权重仅由用户在 AutoDL CUDA 运行。无参数更新、无新增读取网络、不碰预测或最终留出。旧训练继续暂停。

**核心问题**　早段的高点能否改变模型表示后段行情的方式？这个变化能否直接用于另一品种、另一时期的一条自然行情？假如只有原解码器还原价格后可以比较两个高点，价格记忆仍然有价值，直接复用结构这一项就还需要研究。

## 做一次，留下四份证据

| 检查 | 方法 | 结果位置 |
|---|---|---|
| 分别记住了什么 | 用早、晚两种单独变化的示范，分开比较各自相对窗首的局部高价或低价，列原价格和同构初始网络 | retrieval.single_facts |
| 在哪里开始联动 | 每段独立交换一次影线报价。四个版本逐层求混合差，检查写进 4093 个数后还剩多少。比较换答案与不换答案的配对 | trace.source、later、selectivity |
| 真能用在新行情吗 | 更早、不同品种的示范形成固定查询。新候选只取一次未编辑的内容向量做点积，所有候选先存分再判题 | retrieval.hard、natural |
| 原解码器对它敏感吗 | 分别去掉、增强或移入交互，比较等幅随机、非换答和未改版本，记录目标、供价位置、其余报价、非法输出和循环漂移 | trace.decoder |

本轮只查 512 根一分钟真实月份合约。后 96、192、384 根分别平分，比较两半最后 8 根的最高或最低。共六道题，重用行情，不能当成六批独立证据。例子由明确规则选取，固定点积有示范先验。三项元数据只在还原价格时使用。详细数字、反例边界和停止规则见 [判定协议](DECISION.md)。

## AutoDL 操作

上传离线包到数据盘根目录。先按交付回执核对压缩包 SHA256，初次解压用空目录。默认使用原 Python 3.12 环境和原数据盘，运行目录为解压后的实验根。仅需已有三个父包与原输入，不向旧目录写文件。表格随包提供，父权重不随包分发。

    cd /root/autodl-tmp
    mkdir -p babel-latent-code
    tar -xzkf babel-latent-v1.tar.gz -C babel-latent-code
    cd babel-latent-code/20261229_latent_intervention_gpu_v1
    bash scripts/session.sh verify

无卡核验需 Python 3.11 以上。逐个核对父包 SHA、成员、发布源码、初值、日程、各周期原有结果身份和行情输入。原文件位于 /root/autodl-tmp/babel-write-start-v2 下的 download/write-start-{873-A,874-A,873-B}.tar.gz 及 inputs/{bars.i8,runs.json}。缺失时停止。随后用 GPU 分两步运行。

    bash scripts/session.sh preflight

    bash scripts/session.sh run

预检只在原训练区试算，复原初值与末步、核对原见证、观测前后字节、价格和显存，估算三路总时间。预检通过后才有计划回执。正式运行和续跑使用同一条 run 命令，独占锁防重复。中断时保留全部文件，同一硬件和环境按已核验的题组和每 1024 条候选的分片复用。已完成时复核两包后退出。无强制计时。

默认输出 /root/autodl-tmp/babel-latent-v1。至少空闲 2 GiB 磁盘、10 GiB GPU 可用，显存分配器上限为总量的 85% 与 18 GiB 的较小值，真实峰值看预检。原环境默认从 obson/experiments/20261130_state_allocation_v4/.venv/bin/python 取解释器，只使用当前包的代码。可用 BABEL_PARENT、BABEL_WORK、BABEL_PYTHON 指定等价路径。

complete.json 为完成标记。带回 download/latent-v1-review.tar.gz 及同名 .json。全包 latent-v1-full.tar.gz 及其 .json 另行保存，含新代码、查询、分片与报告。两包均不包含父权重，不能代替父包备份。导出时逐文件复读并核对，离机后仍须独立核对 SHA。

## 独立复核

本地仅允许合成输入和真实行情算术，执行 PYTHONPATH=实验目录 python -m pytest -q 实验目录/tests。训练区固定地址见 configs/matches.json，题源摘要、匹配诊断和父模型身份均随发布封存。实验清单的 train 字段满足仓库对 neural 类型的格式要求，指向拒绝训练命令的诊断入口。没有优化器和训练选项。
