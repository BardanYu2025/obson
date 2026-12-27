# 从同一份 K 线向量按位置读出高低顺序

2026-12-27 · 只读冻结验证 · F01 数据、F02 价格、F03 历史结构、F05 细节与对照、F11 换题。唯一决定是当前向量配合原写入参数，能否跳过六层价格解码器，读出远处细节并在不同历史背景中使用它们。[判定与限制](DECISION.md)

## 在原 AutoDL 上操作

上传独立离线包后在新目录解压，进入 20261227_address_transfer_gpu_v2。只用随包代码和原机已有环境。原父目录为 `/root/autodl-tmp/babel-write-start-v2`，从 download 读三个末步包，从 inputs 读原历史。无需重新下载行情、上传权重或拉取 Git。离线包额外包含与原研究摘要相符的静态报价档表和发布凭证。

1. `bash scripts/session.sh verify`。无卡可用，只用 Python 3.11 以上标准库。核对代码、三包整体哈希、内部来源、初始化记录、末步和原评分、行情输入。这里不反序列化神经网络。权重指纹和价格重放在有卡预检完成。
2. `bash scripts/session.sh preflight`。需要 CUDA，沿用原机 Python 环境，torch 2.8.0+cu128 和 numpy 2.3.3。首选 BABEL_PYTHON，再查找旧目录里的虚拟环境、系统 python3。仅复用解释器。通过后写计划和回执，输出保守时间估计，不自动运行。复用已封存计划时不会重复拟合或测速。
3. `bash scripts/session.sh run`。单卡串行，后台运行并跟踪日志。Ctrl+C 只退出跟踪。中断后在同型号、同环境、同目录重发 run，核对计划和已有回执，已完成阶段跳过，单个未完成阶段重做。不要删断点、改计划或重复启动。全程没有人为时限。

建议使用原 GPU 环境或 24 GiB 以上单卡，至少 15 GiB 空闲，分配器上限为 18 GiB 和总量 85% 中较小者。主机建议至少 12 GiB 可用内存，工作盘需空余 3 GiB。预检同时分配五组双精度拟合缓存并执行前向，合成输入另测求解。正式三路各 33,498 个整窗，分别运行训练后模型与同种子初值。预检用每窗实测时间及求解耗时推算，包含安全余量，实际以日志为准。

## 结果

- 默认工作目录为 `/root/autodl-tmp/babel-address-transfer-v2`。预检日志 babel-address-preflight.*，正式日志 babel-address-run.*，都在 /root/autodl-tmp。配置 BABEL_PARENT 或 BABEL_WORK 时三步保持一致。工作目录必须独立于代码与父实验。
- 正常全程共 19 个阶段，先做开发原价检查，再跑三路各六个阶段。complete.json 仅证明包已完成回读。先看 summary.json 中的 status。若开发原价对照失败，只会产出对照阶段和无法评价的报告。没有父模型成绩。若预检失败则不签发计划。
- 回传 download 下的 address-transfer-review.tar.gz 和同名 .json。address-transfer-full.tar.gz 与回执留在服务器。完整包保留代码、方向、预测、逐窗重放和记录摘要，不含三份父权重、原始行情或完整向量库。移机需另外保存父权重并核验。
- 使用新目录发布，旧模型代码逐字节保留。所有依赖和来源在 requirements.lock 与 experiment.json。scripts/offline.py 从已推送的发布提交导出代码，参数依次为核准的静态报价表和全新的目标文件名。正式神经执行由用户在 AutoDL 启动。

## 测试修正

前一封存版尚未上卡。本地编排测试替换了定义模块的 matrices，调用模块已经直接导入，导致替身 Linear 被要求提供 joint。修正测试替换位置，完整原宽度随机网络测试仍执行真实矩阵逻辑。除发布标识、目录、说明和测试外全部与前一版相同。模型、读取、数据、判据和预算均未变化。
