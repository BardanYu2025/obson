# 在同一个历史向量上，换一种读法能解决复杂关系吗

独立 GPU 验证。问题是如何读取早先高点和后来区间的关系（F11），同时检查保存内容与逐价恢复（F05、F02）。需要能独立还原旧主干的两个完整包。用户在 AutoDL 上单独启动，不访问外网。

**冻结**两份 17,661 步价格模型、全部解码器、上一轮 384 步的关系写入与其统计量。只拟合从 4,093 个学习值回答问题的读头。对比八种输入，两个读头每次从相同的位置开始，取两个分数的均值或较小值。对照、统计、过拟合解释和停止条件见 [判定书](DECISION.md)。

## 1　上传离线代码并核对父模型

把离线包传到数据盘根目录。先按交付信息用 sha256sum 核对外包，再解压到独立空目录。保留 /root/autodl-tmp/babel-ordered-context-v2/download 下的 ordered-v2-873-A.tar.gz、ordered-v2-874-A.tar.gz 与各自的 .tar.gz.json。每份约 8.18 GiB。建议在它们之外留 30 GiB 空间。无须另传行情。默认路径已写入脚本，以下命令从解压出的实验目录执行。

```bash
export BABEL_PARENT=/root/autodl-tmp/babel-ordered-context-v2
export BABEL_WORK=/root/autodl-tmp/babel-boundary-read-v1
bash scripts/session.sh verify
```

无卡即可，使用 Python 3.11 以上标准库。核对发布源码、静态报价档、两份正式包及回执、原价格模型包、原计划和权重文件、原统计表。按名单提取约 5.37 GiB 到新目录，旧文件保持只读。检查文件字节不会把模型加载到设备。

## 2　单卡预检

建议 24 GiB 及以上，至少 18 GiB 空闲且分配上限能达到 18 GiB。推荐复用原机和 CUDA 环境。自动查找旧虚拟环境或 python3。自选解释器可通过 BABEL_PYTHON 指定，要求 torch 2.8.0+cu128、numpy 2.3.3。预检时重新验证完整包、行情、地址、读头分层抽样、两个主干及全部写入，实测全档读头、回放、统计和导出开销。在历史拟合窗上临时更新 16 步，独立进程恢复再走一次见证更新，全部丢弃。开发集只查资格与旧缓存的文件身份。

```bash
bash scripts/session.sh preflight
```

预检通过会写 plan.json 和 plan-receipt.json。新目录在提取原料后预检需要至少 20 GiB 可用。时间由试跑外推，包含保守余量，不限制运行时长。预检和正式运行请保持相同卡型、解释器与代码版本。

## 3　手动运行

```bash
bash scripts/session.sh run
```

先重放两个旧模型的逐价精度和六种输入的原线性逐窗统计。任何一项不符即停。通过才从零开始新读头。预检与正式运行都在后台写独立日志，脚本跟随显示。Ctrl+C 仅停止跟踪。掉线后先查进程和日志。退出后重跑相同命令会核对已完成的配对，未完成的一对从起点重算。目录有互斥锁。异常时保留原目录和日志，能写盘时另存中断记录。不要用旧结果目录充当新目录。

```bash
ls -lt /root/autodl-tmp/babel-boundary-read-v1-*
ls -lh /root/autodl-tmp/babel-boundary-read-v1/download
cat /root/autodl-tmp/babel-boundary-read-v1/complete.json
```

以 complete.json 为完成凭证。交回复核包 boundary-v1-review.tar.gz 及同名附加 .json 的回执。每份完整读头包 boundary-v1-873-A.tar.gz、boundary-v1-874-A.tar.gz 及回执须另存并核对 SHA。完整读头包包含读头、优化器、见证数据、发布代码、统计和计划。**旧权重和行情按 SHA 外部引用，仍须长期保留两份 ordered-v2 原包。** 复核包包含四步曲线、两种分组的区间、全档逐窗统计与正确配对写入的全档逐题连续分数。全输入的全档逐题连续分数在完整读头包里。

## 本地复核

从仓库根目录设置 E=experiments/20261229_boundary_read_gpu_v1，运行 PYTHONPATH="$E" python3 -m pytest -q "$E/tests"。只用人工输入。tests/market_arithmetic.py 可另传已固定的行情目录、静态报价档表、上轮轻包解压目录，只复算真值和旧统计，不执行任何真实权重。
