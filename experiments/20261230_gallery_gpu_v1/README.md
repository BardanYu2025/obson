# 第 208 步｜同一大库，价格训练让向量更会选历史吗

[比较规则与结论边界](DECISION.md)

给定同一段已经收盘的 512 根一分钟 K 线，直接查找更早、不同品种的历史。比较相对四价、873-A 初始与末步、874-A 初始与末步。只读两个训练包，零参数更新。不加新读头、不输入未来、不打开最后留出。

## AutoDL 单卡

在 /root/autodl-tmp 上传这次的 babel-gallery-v1.tar.gz。用交付回执中的完整 SHA256 核对后，在数据盘新建代码目录。第二次使用完整代码目录可直接从 verify 或 run 开始。

    cd /root/autodl-tmp
    mkdir -p babel-gallery-code
    tar -xzkf babel-gallery-v1.tar.gz -C babel-gallery-code
    cd babel-gallery-code/20261230_gallery_gpu_v1
    bash scripts/session.sh verify

无卡核对需 Python 3.11 以上。已有资产都在 /root/autodl-tmp/babel-write-start-v2。需要 inputs/bars.i8、inputs/runs.json、download/write-start-873-A.tar.gz 和 download/write-start-874-A.tar.gz。不需要 873-B 或上一轮的结果目录，也不会自动安装或重训。离线包内另含已锁定的最小报价表和旧八选一数值回放文件，不含原价磁带和模型。

GPU 使用原环境 Torch 2.8.0+cu128、NumPy 2.3.3，脚本优先检查 BABEL_PYTHON，之后检查原 v4 目录的虚拟环境和系统 Python。仅解释器可复用。预检需空闲显存至少 10 GiB，PyTorch 分配器上限为总显存的 85% 和 18 GiB 中较小者，建议单卡 24 GiB 或以上、主机内存至少 12 GiB 可用。首次需要数据盘空闲 3.5 GiB，建议预留 5 GiB。没有时间截断。

    bash scripts/session.sh preflight

按 16 条一批，逐个核对两种子的参数与训练见证，在训练期样本检查无关同批行情影响，计时编码、解码，用训练期向量复制出同规模的检索矩阵校核精度。开发区只查地址、日期和文件身份。预估综合编码与解码分批耗时第 90 百分位、按八个查询块的耗时估计全库搜索、35% 余量、预检耗时和 240 秒杂项。磁盘与 CPU 耗时可能超出预估。预检不启动正式验证。

    bash scripts/session.sh run

默认输出 /root/autodl-tmp/babel-gallery-v1。各方法先分 1,024 条写缓存，再用 128 条查询一块算余弦，不保存完整分数大矩阵。互斥锁保护同一输出。nohup 日志和 PID 会打印，断线后先看日志。确认原进程退出后可重跑 run。已完成片段依照计划、目录、文件名和哈希复用，最后一次未完成的片段可重算。环境、显卡规格或代码版本改变会拒用原计划。遇报错保留日志、工作目录和原资产。正常捕获的异常会尝试写入 download/interrupted-*.json。

完成需要 complete.json 及两套已回读归档。发回 download/gallery-v1-review.tar.gz 和同名 .json 即可。服务器上另留 gallery-v1-full.tar.gz 和回执，包含运行代码、原八选一回放、检索前五、逐题标签和盲图。两套归档均不含中间向量缓存、原始磁带或父权重。请单独保留两份父包和行情。本轮结果不自动晋升或触发训练。

## 复现与阅图

在项目主目录执行合成测试时设置 PYTHONPATH 指向本实验目录。在已推送提交上，scripts/reference.py 接收第 190 步复核目录与一个新路径，重建只读 replay8.npz。scripts/offline.py 接收旧报价表、replay8.npz 与全新目标包路径。交付包已包含两份校验数据，不需要在 AutoDL 重建。

回收后先仅打开复核包的 blind.html。匿名题每页十题。评分保存在新 JSON 文件，每题三个字符串，依次为相对偏好 L/R/T/?，可引用集合 L/R/B/N/?，至少三个字符的图上理由。用本实验包的 python -m src.blind seal 复核目录 答案文件 封存，随后以同样参数把 seal 换成 join 解盲。只供复核，不写回原归档。图题只讨论可见路径，不把阅图意见当成独立的语义真值。
