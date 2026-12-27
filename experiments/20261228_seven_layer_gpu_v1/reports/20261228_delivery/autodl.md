# 七层冻结验证 · AutoDL 离线操作

只上传 babel-seven-layer-v1.tar.gz 到 /root/autodl-tmp。原机的三份父包和 inputs 不需要下载。不要先跑旧验证版。各段命令独立执行，前一段通过再进入下一段。只需一张卡。

## 1　无卡导入，核对发布与三路资产

```bash
(
  set -eo pipefail
  cd /root/autodl-tmp
  echo "ed4ceb4813dec44d162232a069b22b157366c5e23b726b97ae5f152eacad6f7c  babel-seven-layer-v1.tar.gz" | sha256sum -c -
  mkdir -p babel-seven-code
  test ! -e "/root/autodl-tmp/babel-seven-code/20261228_seven_layer_gpu_v1" || { echo '已有代码目录，请用下面的重复核对命令'; exit 1; }
  tar -xzf babel-seven-layer-v1.tar.gz -C babel-seven-code
  cd /root/autodl-tmp/babel-seven-code/20261228_seven_layer_gpu_v1
  echo "602d01a957ca37708241bef1dc2a146bf42960991c4eaa50af4fa4d75d665243  release.json" | sha256sum -c -
  export BABEL_PARENT=/root/autodl-tmp/babel-write-start-v2
  bash scripts/session.sh verify
)
```

如果已经解压，只重复下面这段。应看到三份父包均为第 17,661 步，输入校验通过。

```bash
(
  set -eo pipefail
  cd /root/autodl-tmp/babel-seven-code/20261228_seven_layer_gpu_v1
  echo "602d01a957ca37708241bef1dc2a146bf42960991c4eaa50af4fa4d75d665243  release.json" | sha256sum -c -
  export BABEL_PARENT=/root/autodl-tmp/babel-write-start-v2
  bash scripts/session.sh verify
)
```

## 2　上卡预检

```bash
(
  set -eo pipefail
  cd /root/autodl-tmp/babel-seven-code/20261228_seven_layer_gpu_v1
  export BABEL_PARENT=/root/autodl-tmp/babel-write-start-v2
  export BABEL_WORK=/root/autodl-tmp/babel-seven-layer-v1
  df -h /root/autodl-tmp
  nvidia-smi
  bash scripts/session.sh preflight
)
```

检查 Preflight passed、峰值显存和预计总分钟。预检不会启动正式验证。建议至少预留 12 GiB 数据盘，主机内存空余 12 GiB。24 GiB 显存可作为首选。预检的设备重放是实际判据。

## 3　正式运行或恢复

```bash
(
  set -eo pipefail
  cd /root/autodl-tmp/babel-seven-code/20261228_seven_layer_gpu_v1
  export BABEL_PARENT=/root/autodl-tmp/babel-write-start-v2
  export BABEL_WORK=/root/autodl-tmp/babel-seven-layer-v1
  bash scripts/session.sh run
)
```

后台运行。Ctrl+C 只退出日志跟踪。重连先查日志和进程。确认已中断再在原环境重发正式命令。

```bash
tail -n 40 "$(ls -1t /root/autodl-tmp/babel-seven-layer-v1-run.* | head -n 1)"
cat /root/autodl-tmp/babel-seven-layer-v1/complete.json
ls -lh /root/autodl-tmp/babel-seven-layer-v1/download/seven-layer-review.tar.gz*
```

完成时核对 summary.json 的 status 为 completed。若原价对照失败，流程仍会导出诊断，不应当作正常完成。回传 download 目录下的 seven-layer-review.tar.gz 与 seven-layer-review.tar.gz.json 即可。保留完整包、回执、原权重与行情。

## 在原 Mac 工作目录重新生成同一包

已经提供可直接上传的包。本命令仅供重新生成，目标文件必须不存在。

```bash
(
  set -eo pipefail
  cd /Users/bardan/Documents/Codex/来自旧电脑-20261031/obson
  EXP=experiments/20261228_seven_layer_gpu_v1
  TABLE=experiments/20261227_frozen_price_diagnosis_v1/runs/unpack/20261227_frozen_price_diagnosis_v1/delivery-ticks.json
  OUT="$HOME/Downloads/babel-seven-layer-v1.tar.gz"
  test ! -e "$OUT"
  .venv/bin/python "$EXP/scripts/offline.py" "$TABLE" "$OUT"
  shasum -a 256 "$OUT"
)
```
