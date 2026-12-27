# 七层冻结验证第三版，三档同预算对照 · AutoDL 离线操作

代码发布提交为 612bcb2。核对 SHA 需要保留原文件名，若下载工具在文件名加了括号，请先改回。

只上传 babel-seven-layer-v3.tar.gz 到 /root/autodl-tmp。原机的三份父包和 inputs 不需要下载。只用本次版本。各段命令独立执行，前一段通过再进入下一段。只需一张卡。

## 1　无卡导入，核对发布与三路资产

```bash
(
  set -eo pipefail
  cd /root/autodl-tmp
  echo "6080b76c5b72484cc77d7b1e320c1898997e77712213865bfcbe9b3266d3e07b  babel-seven-layer-v3.tar.gz" | sha256sum -c -
  mkdir -p babel-seven-v3-code
  test ! -e "/root/autodl-tmp/babel-seven-v3-code/20261228_seven_layer_gpu_v3" || { echo '已有代码目录，请用下面的重复核对命令'; exit 1; }
  tar -xzf babel-seven-layer-v3.tar.gz -C babel-seven-v3-code
  cd /root/autodl-tmp/babel-seven-v3-code/20261228_seven_layer_gpu_v3
  echo "f57a4a4d162632260513aee5ab98ea2335ae010c0fee434a4966747cda92eafa  release.json" | sha256sum -c -
  export BABEL_PARENT=/root/autodl-tmp/babel-write-start-v2
  bash scripts/session.sh verify
)
```

如果已经解压，只重复下面这段。应看到三份父包均为第 17,661 步，输入校验通过。

```bash
(
  set -eo pipefail
  cd /root/autodl-tmp/babel-seven-v3-code/20261228_seven_layer_gpu_v3
  echo "f57a4a4d162632260513aee5ab98ea2335ae010c0fee434a4966747cda92eafa  release.json" | sha256sum -c -
  export BABEL_PARENT=/root/autodl-tmp/babel-write-start-v2
  bash scripts/session.sh verify
)
```

## 2　上卡预检

```bash
(
  set -eo pipefail
  cd /root/autodl-tmp/babel-seven-v3-code/20261228_seven_layer_gpu_v3
  export BABEL_PARENT=/root/autodl-tmp/babel-write-start-v2
  export BABEL_WORK=/root/autodl-tmp/babel-seven-layer-v3
  df -h /root/autodl-tmp
  nvidia-smi
  bash scripts/session.sh preflight
)
```

预检日志按 1、5、15 分钟显示各库题数和累计样本数，各期限末步依次为 9,216、8,800、7,760。原三份父模型不会更新。检查 Preflight passed、峰值显存和预计总分钟。预检不会启动正式验证。新运行需空闲 32 GiB 数据盘，建议留 40 GiB，主机内存建议空余 16 GiB。24 GiB 显存可作为首选。预检的设备重放是实际判据。

## 3　正式运行或恢复

```bash
(
  set -eo pipefail
  cd /root/autodl-tmp/babel-seven-v3-code/20261228_seven_layer_gpu_v3
  export BABEL_PARENT=/root/autodl-tmp/babel-write-start-v2
  export BABEL_WORK=/root/autodl-tmp/babel-seven-layer-v3
  bash scripts/session.sh run
)
```

后台运行。Ctrl+C 只退出日志跟踪。重连先查日志和进程。确认已中断再在原环境重发正式命令。

```bash
ps -eo pid,etime,args | grep -E '[s]rc.cli (run|preflight)' || true
tail -n 40 "$(ls -1t /root/autodl-tmp/babel-seven-layer-v3-run.* | head -n 1)"
```

确认运行结束后检查结果。

```bash
cat /root/autodl-tmp/babel-seven-layer-v3/complete.json
python3 -c 'import json; print(json.load(open("/root/autodl-tmp/babel-seven-layer-v3/summary.json"))["status"])'
ls -lh /root/autodl-tmp/babel-seven-layer-v3/download/seven-layer-v3-review.tar.gz*
```

完成时核对 summary.json 的 status 为 completed。若原价对照失败，流程仍会导出诊断，不应当作正常完成。正常复核包包含 curves 原择轮曲线和 matched 同预算曲线。打开 matched/fixed.html，查看 matched/fixed.csv 和 matched/effects.csv。回传 download 目录下的 seven-layer-v3-review.tar.gz 与 seven-layer-v3-review.tar.gz.json 即可。保留完整包、回执、原权重与行情。

## 在原 Mac 工作目录重新生成同一包

已经提供可直接上传的包。本命令仅供重新生成，目标文件必须不存在。

```bash
(
  set -eo pipefail
  cd /Users/bardan/Documents/Codex/来自旧电脑-20261031/obson
  EXP=experiments/20261228_seven_layer_gpu_v3
  TABLE=experiments/20261227_frozen_price_diagnosis_v1/runs/unpack/20261227_frozen_price_diagnosis_v1/delivery-ticks.json
  OUT="$HOME/Downloads/babel-seven-layer-v3.tar.gz"
  test ! -e "$OUT"
  .venv/bin/python "$EXP/scripts/offline.py" "$TABLE" "$OUT"
  shasum -a 256 "$OUT"
)
```
