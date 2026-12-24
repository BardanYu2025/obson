# AutoDL 操作单｜整窗写入初值对照

本次只需要一张 96 GB 卡。上传 `artifacts/babel-write-start-v1.tar.gz` 到 `/root/autodl-tmp/`。若已有上轮 `babel-price-geometry-v1/inputs`，不需要传模型权重或再传数据。换空机器可一并上传 `artifacts/babel-history-inputs.tar.gz` 至同一目录。程序会按封存哈希核对，不要把压缩包改名。数据盘建议先空出 25 GiB，安装环境另留约 10 GiB。

## 导入和检查

```bash
(
  set -eo pipefail
  cd /root/autodl-tmp
  echo "b07eda3ab3ac9e0fc23b79d94ca906e90ba74baaf6f1201b77226bffed7f6a38  babel-write-start-v1.tar.gz" | sha256sum -c -
  mkdir -p babel-write-code
  tar -xzf babel-write-start-v1.tar.gz -C babel-write-code
  cd babel-write-code/20261224_write_start_gpu_v1
  bash scripts/prepare.sh
)
```

仅当提示缺少兼容 Python 环境时安装依赖。若只是缺少行情数据，补上传行情包并重跑 prepare。

```bash
cd /root/autodl-tmp/babel-write-code/20261224_write_start_gpu_v1 &&
bash scripts/install.sh &&
bash scripts/prepare.sh
```

## 单独预检

```bash
cd /root/autodl-tmp/babel-write-code/20261224_write_start_gpu_v1 &&
bash scripts/session.sh preflight
```

预检结束应出现 `Preflight passed`，报告四路合计更新、评测和含余量预计用时。没有硬时限。预检失败保留日志，不启动 run。

## 正式启动和恢复

```bash
cd /root/autodl-tmp/babel-write-code/20261224_write_start_gpu_v1 &&
bash scripts/session.sh run
```

使用同一条命令从上次完整断点继续。看到的 v4 路径可以是 Python 解释器，Code 路径必须是本次独立目录。启动后 Ctrl+C 退出跟踪。再次查看进度可执行下面的命令。

```bash
tail -n 30 -F "$(ls -t /root/autodl-tmp/babel-write-start-v1-run.* | head -1)"
```

## 核实结束

```bash
cd /root/autodl-tmp/babel-write-start-v1 &&
test -s complete.json &&
ls -lh download/write-start-*
```

回传 `write-start-review.tar.gz` 和 `write-start-review.tar.gz.json`。其余四套权重包和各自回执需原样保留并独立备份。
