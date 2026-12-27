## AutoDL 离线操作

只用本次的 babel-address-transfer-v2.tar.gz。把它放在 /root/autodl-tmp，下列每一步独立执行。核验通过后才进行下一步。首次导入到空目录，原目录存在就停，避免混用源码。

### 无卡核对

```bash
(
  set -eo pipefail
  cd /root/autodl-tmp
  echo "22bf76ba7fb83c94cc693f2818cf9e45be0e51fe9e5f73b847c6133d240aa0f3  babel-address-transfer-v2.tar.gz" | sha256sum -c -
  mkdir -p babel-address-code
  test ! -e babel-address-code/20261227_address_transfer_gpu_v2
  tar -xzf babel-address-transfer-v2.tar.gz -C babel-address-code
  cd babel-address-code/20261227_address_transfer_gpu_v2
  echo "be223a233a76fb59c5cb79cb255faac547f6b175adc397bce8e15ddb1f9b64e4  release.json" | sha256sum -c -
  export BABEL_PARENT=/root/autodl-tmp/babel-write-start-v2
  bash scripts/session.sh verify
)
```

如已解压，仅重复最后的核对步骤。

```bash
cd /root/autodl-tmp/babel-address-code/20261227_address_transfer_gpu_v2 &&
BABEL_PARENT=/root/autodl-tmp/babel-write-start-v2 bash scripts/session.sh verify
```

### 上卡预检

```bash
(
  set -eo pipefail
  cd /root/autodl-tmp/babel-address-code/20261227_address_transfer_gpu_v2
  export BABEL_PARENT=/root/autodl-tmp/babel-write-start-v2
  export BABEL_WORK=/root/autodl-tmp/babel-address-transfer-v2
  df -h /root/autodl-tmp
  nvidia-smi
  bash scripts/session.sh preflight
)
```

### 预检通过，核对预计时间后正式运行

```bash
(
  set -eo pipefail
  cd /root/autodl-tmp/babel-address-code/20261227_address_transfer_gpu_v2
  export BABEL_PARENT=/root/autodl-tmp/babel-write-start-v2
  export BABEL_WORK=/root/autodl-tmp/babel-address-transfer-v2
  bash scripts/session.sh run
)
```

同一环境中断后重发上面一条。查看最后进度和完成标志可用下列命令。

```bash
tail -n 40 "$(ls -1t /root/autodl-tmp/babel-address-run.* | head -n 1)"
cat /root/autodl-tmp/babel-address-transfer-v2/complete.json
ls -lh /root/autodl-tmp/babel-address-transfer-v2/download/address-transfer-review.tar.gz*
```

仅回传 address-transfer-review.tar.gz 和 address-transfer-review.tar.gz.json。完整包和原权重继续保留在服务器。
