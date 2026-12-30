# 第 209 步｜保留五组冻结检索，同时检查价格、段内过程和换库

[比较规则与结论边界](DECISION.md)

给定同一段已经收盘的 512 根一分钟 K 线，直接查找更早、不同品种的历史。比较相对四价、873-A 初始与末步、874-A 初始与末步。只读两个训练包，零参数更新。不加新读头、不输入未来、不打开最后留出。

下列三项单列，不能弥补原主判失败。第 208 步没有运行要求，本包可以独立工作。

| 研究问题 | 如何回答 |
|---|---|
| 普通价格处理能否解释检索优势 | 加入八套固定价格算式，与原四价共九套，逐一比较 |
| 模型找到的片段在段内也像吗 | 排除每 8 根的首尾，另看极值、最大回撤、反复穿越及转折位置。在四价最近五条和其中两条分数最接近的候选上再比 |
| 查找训练没见过的历史时优势还在吗 | 2024 年查 2023 年，再比两个品种构成及规模相同的早期库和新库 |

## AutoDL 单卡

在 /root/autodl-tmp 上传这次的 babel-gallery-v2.tar.gz。用交付回执中的完整 SHA256 核对后，在数据盘新建代码目录。第二次使用完整代码目录可直接从 verify 或 run 开始。

    cd /root/autodl-tmp
    mkdir -p babel-gallery-v2-code
    tar -xzkf babel-gallery-v2.tar.gz -C babel-gallery-v2-code
    cd babel-gallery-v2-code/20261230_gallery_gpu_v2
    bash scripts/session.sh verify

无卡核对需 Python 3.11 以上。已有资产都在 /root/autodl-tmp/babel-write-start-v2。需要 inputs/bars.i8、inputs/runs.json、download/write-start-873-A.tar.gz 和 download/write-start-874-A.tar.gz。不需要 873-B 或上一轮的结果目录，也不会自动安装或重训。离线包内另含已锁定的最小报价表和旧八选一数值回放文件，不含原价磁带和模型。

GPU 使用原环境 Torch 2.8.0+cu128、NumPy 2.3.3，脚本优先检查 BABEL_PYTHON，之后检查原 v4 目录的虚拟环境和系统 Python。仅解释器可复用。预检需空闲显存至少 10 GiB，PyTorch 分配器上限为总显存的 85% 和 18 GiB 中较小者，建议单卡 24 GiB 或以上、主机内存至少 12 GiB 可用。首次需要数据盘空闲 6.5 GiB，建议预留 8 GiB。没有时间截断。

    bash scripts/session.sh preflight

按 16 条一批，逐个核对两种子的参数与训练见证，在训练期样本检查无关同批行情影响，计时编码、解码，用训练期向量复制出同规模的检索矩阵校核精度。开发区只查地址、日期和文件身份。预估综合编码与解码分批耗时第 90 百分位、按八个查询块的耗时估计全库搜索、35% 余量、预检耗时和 420 秒杂项。补充的较小图库按 4093 维全库实测分块时间保守折算。磁盘与 CPU 耗时可能超出预估。预检不启动正式验证。

    bash scripts/session.sh run

默认输出 /root/autodl-tmp/babel-gallery-v2。各方法先分 1,024 条写缓存，再用 128 条查询一块算余弦，不保存完整分数大矩阵。互斥锁保护同一输出。nohup 日志和 PID 会打印，断线后先看日志。确认原进程退出后可重跑 run。已完成片段依照计划、目录、文件名和哈希复用，最后一次未完成的片段可重算。环境、显卡规格或代码版本改变会拒用原计划。遇报错保留日志、工作目录和原资产。正常捕获的异常会尝试写入 download/interrupted-*.json。

完成需要 complete.json 及两套已回读归档。发回 download/gallery-v2-review.tar.gz 和同名 .json 即可。服务器上另留 gallery-v2-full.tar.gz 和回执，包含运行代码、原八选一回放、检索前五、逐题标签和盲图。完整包还包含五组向量分片和对应回执。两套归档都不含原始磁带或父权重。请单独保留两份父包和行情。本轮结果不自动晋升或触发训练。

## 结果文件

- result.json 和 checks.npz 延用原主判。盲图仍只比较原四项训练后与对照的分歧。
- extra-ranks.json 绑定原排名和补充排名。additional 下每个方法的 extra.npz 包含各补充库的前五全局行号和分数。原五组在主库的前五仍从各自 rank.npz 取。
- supplement.json 单列补充统计，包含方法、场景、指标、配对差的索引表。supplement.npz 每库按全局地址保存图库、查询、入选项、四价前五余弦、两条最接近候选在前五里的位置与分差、逐题得分。行号均从零开始，映射到 addresses.npz 的 offsets。主库索引先排历史再排开发查询，换库后仍使用同一个索引。每道题的结果按查询、方法、选择场景、指标排列。
- 复核包和完整包分别有 SHA256 回执。离机另存完整包后再谈清理，不把源码或复核包当成父权重备份。

## 复现与阅图

在项目主目录执行合成测试时设置 PYTHONPATH 指向本实验目录。在已推送提交上，scripts/reference.py 接收第 190 步复核目录与一个新路径，重建只读 replay8.npz。scripts/offline.py 接收旧报价表、replay8.npz 与全新目标包路径。交付包已包含两份校验数据，不需要在 AutoDL 重建。

回收后先仅打开复核包的 blind.html。匿名题每页十题。评分保存在新 JSON 文件，每题三个字符串，依次为相对偏好 L/R/T/?，可引用集合 L/R/B/N/?，至少三个字符的图上理由。用本实验包的 python -m src.blind seal 复核目录 答案文件 封存，随后以同样参数把 seal 换成 join 解盲。只供复核，不写回原归档。图题只讨论可见路径，不把阅图意见当成独立的语义真值。
