# 第 190 步｜同一份价格向量，训练为相似行情检索带来了什么

**一次冻结运行，两项问题分开判断。** F01 样本资格、F02 逐价回放、F03 先后与跨段比较、F05 写入、F11 结构复用。仅供用户在 AutoDL CUDA 执行。没有训练入口、优化器、参数更新、新读头、未来标签或留出评测。

| 问题 | 用什么回答 | 输出 |
|---|---|---|
| 普通行情能否直接比 | 一条查询对八条更早、不同品种的历史，只算 4093 维内容余弦 | decision、arms 中每路的 direct |
| 训练改变了什么 | 每份权重比自己的初值及七种单独的价格算法 | direct.contrasts、cells、subgroups |
| 写入有没有影响 | 在同一次前向保存末层比较与写入后比较，写入前后都查初始和训后 | direct.hidden、write |
| 早晚两段能否共同影响保存内容 | 在训练区用已有报价做等尺度干预，逐层记录，同时查变号和原解码器反应 | cells 中每题的 trace、trace.unsigned |
| 旧版指定问题能否迁移 | 用早期示范构造固定方向，开发行情仅交一条记录 | legacy_decision、natural、retrieval |
| 以前的价格恢复还在吗 | 对照旧训练导出的逐窗统计，原解码器只读自己的记录 | price_replay、price |

主问题和边界见 [联合判据](DECISION.md)。原示范检索与编辑保留 [原判据](LEGACY.md)。只能对已用开发区作机制研究。不要另跑第 188 步。

## AutoDL

只上传最新的 babel-geometry-transfer-v1.tar.gz 至 /root/autodl-tmp。先用交付回执校验整个包，解压至新目录。默认使用已有 Python 3.12 和 PyTorch 2.8.0+cu128、NumPy 2.3.3。无卡 verify 只需 Python 3.11 或更高版本。需要已有的 /root/autodl-tmp/babel-write-start-v2/inputs 下 bars.i8 和 runs.json，以及该父目录 download 下 write-start-873-A.tar.gz、write-start-874-A.tar.gz、write-start-873-B.tar.gz。缺文件先停，不自动下载、替代或训练。旧 v4 路径只用于寻找解释器。

    cd /root/autodl-tmp
    mkdir -p babel-geometry-transfer-code
    tar -xzkf babel-geometry-transfer-v1.tar.gz -C babel-geometry-transfer-code
    cd babel-geometry-transfer-code/20261229_geometry_transfer_gpu_v1
    bash scripts/session.sh verify

GPU 上分开执行以下命令，先核对预检估时，再启动正式验证。

    bash scripts/session.sh preflight

    bash scripts/session.sh run

默认输出 /root/autodl-tmp/babel-geometry-transfer-v1。独立文件锁拒绝重复执行。正式运行由 nohup 启动，终端可断开。中断后在同一代码、环境、设备规格和父资产下重跑 run，按已校验的配对题、时间块和整路断点恢复。已完成时验证两个包。不要删除已有断点、回执或价格权重。

GPU 分配器上限 18 GiB 与卡总量的 85% 取小，需至少 10 GiB 可用且上限不少于 10 GiB。按块流式计算，最大块仅 1177 条历史，不保存全库隐藏表。输出盘起步至少 2 GiB，建议 4 GiB 以上。预检以训练期行情测时和验证批次隔离，预留最大图库的隐藏空间。估算按三路各自的图库和查询开销、影线交换与解码干预，加 35% 余量、预检耗时与 180 秒，包含经验估计，非硬时限。实际受路径计算、文件读写及 CPU 评分影响。

完成标志为 complete.json 和两个已逐成员回读的包。发回复核的文件为 download/geometry-transfer-v1-review.tar.gz 与同名 .json。完整的 geometry-transfer-v1-full.tar.gz 及回执也要保留，含代码、原始方向表和分块记录。复核包省去示范矩阵，封分中的逐题摘要对应完整包。两个包均不包含原始权重。单独保留三份父归档。
