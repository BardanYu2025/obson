# 单根收盘时能保留多少历史

第一版因反向题的原始题量集中而停止，未进行神经更新。本修订按正式评分权重核对三项品种等权任务。反向题日志中的 raw_eligible=False 对应第一版。以全部五项 eligible=True 和最终计划回执共同判定修订版预检。旧输出目录保留。

本轮从零训练两个种子，每个种子成对更新 A 与 B。A 只能保存 48 个数，B 能保存 512 个数。C 是同一份 B 的离线压缩读法。主要问题是增加空间后，能否读准同一个已经发生的转折，同时说清此前的方向、振幅和合约自己的变化。

[判定方法和预算](DECISION.md) · [代码审计](AUDIT.md) · [代码来源](configs/origin.json) · [冻结参数](configs/protocol.json) · [行情地址与批次身份](configs/addresses.json)

## AutoDL 上的三个动作

1. 把随本次交付的 Git bundle 传到 /root/autodl-tmp。已有仓库须包含提交 8f735c1，且处于 codex/babel-next 分支。按随包操作单核对 SHA，用 git bundle verify 和 git fetch 从本机文件导入，快进至发布提交。无需连接 GitHub。包内没有行情、环境或旧权重。保留原始数据 /root/autodl-tmp/tqdata_2015。脚本优先复核 babel-event-memory-v3/cache，找不到时检查 babel-position-memory-v1/cache。可用 BABEL_CACHE 指定同一份缓存。找到而校验失败就停止。重建前需 29 GiB 可用盘，有缓存需 25 GiB，安装缺失依赖的空间另算。建议单张 32 GiB 或更大 CUDA 卡，实际以预检为准。

~~~bash
cd /root/autodl-tmp/obson &&
bash experiments/20261217_capacity_readout_gpu_v2/scripts/autodl.sh env
~~~

环境探测会尝试旧虚拟环境的解释器，代码只从本目录加载。Python 3.11–3.13，PyTorch 2.8.0+cu128，NumPy 2.3.3，重建缓存还需 PyArrow 26.0.1。仅明确报 No compatible environment 时执行以下联网安装。已在本目录安装过则复用。

~~~bash
cd /root/autodl-tmp/obson &&
EXP=experiments/20261217_capacity_readout_gpu_v2 &&
bash "$EXP/scripts/install.sh" &&
bash "$EXP/scripts/autodl.sh" env
~~~

2. 单独预检。两个临时副本各做 8 步成对更新，另核下一步能否精确复现。锁定批次、真实题面覆盖、时间块、代码、设备和软件身份。预检用训练区做神经计算，开发区只校验题目与价格算术。通过后写 plan.json、plan-receipt.json，尚无正式步数。

~~~bash
cd /root/autodl-tmp/obson &&
bash experiments/20261217_capacity_readout_gpu_v2/scripts/session.sh preflight
~~~

3. 看到预检通过后再正式启动。中断后原命令续跑，保留同版本、整份输出目录、缓存和设备环境。不要删除锁文件。脚本用 nohup 启动，Ctrl+C 只退出日志查看。每 249 步保存成对断点，已完成的种子核验后跳过。若在评测阶段断开，重用末步，不续加步数。

~~~bash
cd /root/autodl-tmp/obson &&
bash experiments/20261217_capacity_readout_gpu_v2/scripts/session.sh run
~~~

日志中的一步代表两组各更新了一次。每组的数字依次为价格、差值、遮挡、同窗辨认、独有变化、交叉估计、同期辨认、独立振幅、加权总损失、主网络及独立振幅层的裁剪前梯度范数。分数选择只看开发末步。时间估计超上限时预检停止，正式运行没有关机倒计时。

## 结果与保存

工作目录为 /root/autodl-tmp/babel-capacity-readout-v2。以 Development complete 和 complete.json 为准。在该目录下的 download 里下载 capacity-review.tar.gz 及其 .json 用于复核。两个完整包 capacity-pair-42.tar.gz、capacity-pair-43.tar.gz 及对应 .json 需分别离机备份并核对 SHA，绝不能用轻量包代替。发生中断时保留工作目录、日志和 download/interrupted-*。

轻量包有检查结果、两个种子的逐步轨迹、分项梯度、统计比较、题表与少量例子。大包另外包含半程和末步、完整模型与 AdamW、投影、PCA 均值和基、两种读取矩阵、逐题读数、数据指纹以及独立代码。单时点使用时只输入一张合约的满窗。先以计划里的品种尺度处理相对价格，使用对应权重和正交基输出 FP32 向量。C 只存 (B−pca_mean) @ pca_columns。任何训练区之外的新数据都不重拟合量纲与读取矩阵。样例解码四列依次为收盘变化、开盘缺口、上影、下影。原价回放另需首开。只恢复自己核验过的可信包。
