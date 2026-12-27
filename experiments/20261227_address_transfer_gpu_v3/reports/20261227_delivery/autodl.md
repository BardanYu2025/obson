## AutoDL 离线操作

无需先跑上一个包。只用本次的 babel-address-transfer-v3.tar.gz。把它放在 /root/autodl-tmp，下列每一步独立执行。核验通过后才进行下一步。首次导入到空目录，原目录存在就停，避免混用源码。

### 无卡核对

```bash
(
  set -eo pipefail
  cd /root/autodl-tmp
  echo "f0a1b451ff802ace64a21d9a93bcc99eb4f0fe1ad6ddec75566de3e70a11815e  babel-address-transfer-v3.tar.gz" | sha256sum -c -
  mkdir -p babel-address-code
  test ! -e babel-address-code/20261227_address_transfer_gpu_v3
  tar -xzf babel-address-transfer-v3.tar.gz -C babel-address-code
  cd babel-address-code/20261227_address_transfer_gpu_v3
  echo "1632afd17b1450ee8361ab68221d9126cd5654065542433802c9fc09a9105f3d  release.json" | sha256sum -c -
  export BABEL_PARENT=/root/autodl-tmp/babel-write-start-v2
  bash scripts/session.sh verify
)
```

如已解压，仅重复最后的核对步骤。

```bash
cd /root/autodl-tmp/babel-address-code/20261227_address_transfer_gpu_v3 &&
BABEL_PARENT=/root/autodl-tmp/babel-write-start-v2 bash scripts/session.sh verify
```

### 上卡预检

```bash
(
  set -eo pipefail
  cd /root/autodl-tmp/babel-address-code/20261227_address_transfer_gpu_v3
  export BABEL_PARENT=/root/autodl-tmp/babel-write-start-v2
  export BABEL_WORK=/root/autodl-tmp/babel-address-transfer-v3
  df -h /root/autodl-tmp
  nvidia-smi
  bash scripts/session.sh preflight
)
```

### 预检通过，核对预计时间后正式运行

```bash
(
  set -eo pipefail
  cd /root/autodl-tmp/babel-address-code/20261227_address_transfer_gpu_v3
  export BABEL_PARENT=/root/autodl-tmp/babel-write-start-v2
  export BABEL_WORK=/root/autodl-tmp/babel-address-transfer-v3
  bash scripts/session.sh run
)
```

同一环境中断后重发上面一条。查看最后进度和完成标志可用下列命令。

```bash
tail -n 40 "$(ls -1t /root/autodl-tmp/babel-address-v3-run.* | head -n 1)"
cat /root/autodl-tmp/babel-address-transfer-v3/complete.json
ls -lh /root/autodl-tmp/babel-address-transfer-v3/download/address-transfer-review.tar.gz*
```

仅回传 address-transfer-review.tar.gz 和 address-transfer-review.tar.gz.json。完整包和原权重继续保留在服务器。
