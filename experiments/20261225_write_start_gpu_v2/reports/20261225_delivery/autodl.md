# AutoDL 故障回放与修正后对照

在原机器保留数据盘、虚拟环境、旧日志和 /root/autodl-tmp/babel-write-start-v1 全目录。上传新包 babel-write-start-v2.tar.gz 到 /root/autodl-tmp。先在原环境执行以下命令。

```bash
(
  set -eo pipefail
  cd /root/autodl-tmp
  echo "d75c695b9d0d59f2776c3afbcbfd317d882304df2ab93e196300efe74d569fc0  babel-write-start-v2.tar.gz" | sha256sum -c -
  mkdir -p babel-write-code
  tar -xzf babel-write-start-v2.tar.gz -C babel-write-code
  cd babel-write-code/20261225_write_start_gpu_v2
  bash scripts/prepare.sh
  bash scripts/session.sh preflight
)
```

首次预检需看到 Incident verified 和 Preflight passed。若中断，保留日志末尾和 /root/autodl-tmp/babel-write-start-v2/incident.json（如果已生成）。不要重新运行旧版。核对预估耗时后由操作者单独启动。

```bash
cd /root/autodl-tmp/babel-write-code/20261225_write_start_gpu_v2 &&
bash scripts/session.sh run
```

旧版 512 步只用于复现故障。新版四路从各自初值开始，之后同一版本意外断电可用 run 从自己的断点恢复。完成后回传 download 里的 write-start-v2-review.tar.gz 和同名 .json。四份完整包和 .json 另行保留，离机核验前不要删。
