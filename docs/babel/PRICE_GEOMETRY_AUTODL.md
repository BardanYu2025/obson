# 逐价记忆与三种关系读法的 AutoDL 操作

只运行 [20261224_price_geometry_gpu_v1](../../experiments/20261224_price_geometry_gpu_v1/README.md)。代码提交 50060a9e1c57fff5c36f5b022f43a87479b83e54。用一张 96 GB CUDA 卡，建议数据盘预留 14 GiB 以上。只借用旧 Python 环境，不需要更新服务器仓库。预检和正式训练是两次独立调用。

## 导入代码并核对环境

把本机项目 artifacts 里的 babel-price-geometry-v1.tar.gz 上传到 /root/autodl-tmp。若没有完整的 tqdata_2015/main、mapping、month_contracts/bars，或者没有 PyArrow 26.0.1，一并上传同目录的 babel-history-inputs.tar.gz。后一个是私有行情包，约 295 MiB，含本轮所需短段和长段，不要公开。程序会自动验包和展开到独立目录。两种输入方式最终必须通过相同的逐文件校验。

~~~bash
(
  set -euo pipefail
  cd /root/autodl-tmp
  echo "0f03796ed6f0badea7c0c918a9ef6a2cdc37f2877077b0e9e6c4917fe1a63243  babel-price-geometry-v1.tar.gz" | sha256sum -c -
  if [[ -f babel-history-inputs.tar.gz ]]; then
    echo "7d2e66d151690c288acd5b2dadbbb0b9c4f040c46d9327f11e3651dc15676364  babel-history-inputs.tar.gz" | sha256sum -c -
  fi
  mkdir -p babel-geometry-code
  tar -xzf babel-price-geometry-v1.tar.gz -C babel-geometry-code
  cd babel-geometry-code/20261224_price_geometry_gpu_v1
  echo "36967e317853bb6728490f389c2200fd4bb9e6f79e755545016035a60b27f094  release.json" | sha256sum -c -
  bash scripts/prepare.sh
)
~~~

出现 Verified code 后核对提交号和 Python 环境。若提示 No compatible environment，先确认已上传私有行情包，若仍不兼容才联网单独安装。此操作不会改旧环境。

~~~bash
cd /root/autodl-tmp/babel-geometry-code/20261224_price_geometry_gpu_v1 &&
bash scripts/install.sh &&
bash scripts/prepare.sh
~~~

## 单独预检

~~~bash
cd /root/autodl-tmp/babel-geometry-code/20261224_price_geometry_gpu_v1 &&
bash scripts/session.sh preflight
~~~

核对末行显示预检通过。应看到 Preflight passed. 2 seeds x 17661 updates、微批上限、预估训练与评测时长及 guarded total。首次预检先准备数据，接着验证梯度、补齐、精度、显存与新进程恢复。试算权重丢弃。再次预检可能会显示已锁定的计划。失败时保留完整日志和输出目录，不更改阈值或计划文件。

## 正式启动及中断恢复

确认计划与预估费用后执行一次。没有硬性截止时限。

~~~bash
cd /root/autodl-tmp/babel-geometry-code/20261224_price_geometry_gpu_v1 &&
bash scripts/session.sh run
~~~

进程在后台运行。Ctrl+C 退出日志跟随，避免重复启动。遇到关机先检查是否仍有进程，保持数据、环境、GPU 型号与工作目录不变，重复上面的 run 即可按已校验断点续跑。若仅需查看进度，执行以下命令。

~~~bash
cd /root/autodl-tmp &&
ls -t babel-price-geometry-v1-run.* | head -1 | xargs -r tail -n 24
~~~

## 带回复核与备份

看到 Complete 后检查以下文件。先返回 geometry-review.tar.gz 与 geometry-review.tar.gz.json。两份完整种子包及各自 .json 应另行离机留存并核对 SHA256。旧实验、原始行情和这次输出都保留。

~~~bash
cd /root/autodl-tmp/babel-price-geometry-v1 &&
test -s complete.json &&
ls -lh download/geometry-*.tar.gz* &&
sha256sum download/geometry-*.tar.gz
~~~
