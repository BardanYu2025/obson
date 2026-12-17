# 同一份可逆记忆，比较三种路径监督

2026-12-17 · [事前规则与停止条件](DECISION.md) · [代码审查](AUDIT.md) · [复用与改动清单](configs/origin.json) · [固定批次和题表](configs/panel.json)

每个种子只训练一个共同底座。分叉后 A、B、C 每步用同一批数据、同一遮挡、同一噪声，共同训练原六项任务。两种路径损失都计算，A 均不回传，B 回传固定块，C 回传滑动区间。两种子各自 4,096 步共同底座和 2,048 步三组配对，约 109 万个编码参数。禁止单独调权、换种子择优、开启留出或从旧实验续训。

## AutoDL 准备

已有仓库按随离线包提供的 SHA 和命令更新，或在 codex/babel-next 上快进至包含本次发布的提交。工作区内的发布文件须与提交一致。离线包只包含 Git 更新，无 Python 环境、行情和旧权重。目录固定，系统 Python 3.11 至 3.13。

~~~bash
(
 set -eo pipefail
 cd /root/autodl-tmp/obson
 test "$(git branch --show-current)" = codex/babel-next
 EXP=experiments/20261217_path_supervision_gpu_v1
 git log -1 --oneline -- "$EXP/release.json"
 sha256sum "$EXP/release.json"
 df -h /root/autodl-tmp
 nvidia-smi
 bash "$EXP/scripts/autodl.sh" env
)
~~~

脚本优先找已装的 Python 解释器，兼容旧实验虚拟环境。使用 torch 2.8.0+cu128 和 numpy 2.3.3，仅重建缓存还需要 pyarrow 26.0.1。确实没有匹配环境时在仓库根执行 `bash experiments/20261217_path_supervision_gpu_v1/scripts/install.sh`，安装需要网络。BABEL_PYTHON 可指已有解释器。别处旧目录名只表示虚拟环境。对齐当前用户的数据盘，BABEL_CACHE 可显式指向现有的、哈希完全一致的缓存目录。默认查 babel-event-memory-v3/cache 或 babel-position-memory-v1/cache，找不到则使用 /root/autodl-tmp/tqdata_2015 重建私有缓存。市场配置中的旧网络字段仅用于缓存来源校验，训练按 protocol.json 与本目录源码执行。缓存可用时需 5 GiB，重建前需 9 GiB。建议单卡空闲，脚本使用 FP64，分配器上限 24 GiB 与显存的 88% 取小值，实际以预检为准。

## 预检和启动分别执行

~~~bash
cd /root/autodl-tmp/obson &&
bash experiments/20261217_path_supervision_gpu_v1/scripts/session.sh preflight
~~~

先校验发布、环境、缓存、批次和题表。使用一次性参数作两种子试跑，把三组、优化器和样本打包到临时目录，在新进程解包后复算价格和下一步。按实测打印训练及重放粗估，不含其他评测、保存和导出。只有两种子都通过才写计划回执，正式训练不继承临时权重。预检不会自动开训。

~~~bash
cd /root/autodl-tmp/obson &&
bash experiments/20261217_path_supervision_gpu_v1/scripts/session.sh run
~~~

输出固定在 /root/autodl-tmp/babel-path-supervision-gpu-v1，日志另建于 /root/autodl-tmp 下。训练在后台运行，Ctrl+C 结束日志查看。单进程持锁。进度 base 对应共同步数，branches 对应三组各自已完成的步数。均值顺序为抗噪、差值、遮挡、视图、错位、同源，分支多出固定和滑动两项，最后两列为总损失与梯度范数。没有原 24 小时截止。每 128 步保存，分叉时保留共同底座，三组每次都写进同一断点。保留整个工作目录及同版本同设备环境，机器中断后重用正式命令即可。已完成种子校验后跳过。若在评测中断则从末步重评该种子。

## 交付

以 Development complete 和 complete.json 为准。download/path-review.tar.gz 和同名 .json 是轻量复核材料，保留每题各位置得分、固定法、示例、抽样向量、训练轨迹和比较结果。download/path-trio-42.tar.gz 和 path-trio-43.tar.gz 各自连同 .json 单独下载备份，包含共同底座、辅助头、三组权重、优化器、完整投影、指纹及可独立恢复的封存代码。备份 SHA 核对前保留服务器文件。异常时另查 download/interrupted-* 中的可用材料。完整归档在导出时会用新进程验证。只加载本实验可信包。

在仓库根复核合成测试可运行下列命令。CPU 只用合成数据和市场算术。真实神经执行只由用户在 AutoDL CUDA 启动。

~~~bash
E=experiments/20261217_path_supervision_gpu_v1
PYTHONPATH="$PWD/$E" PYTHONDONTWRITEBYTECODE=1 .venv/bin/python -m pytest -q -p no:cacheprovider "$E/tests"
~~~
