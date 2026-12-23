# 已暂停｜AutoDL 四轮远端记忆对照操作单

**2026-12-23 开训前暂停。请勿按下方历史命令启动。** 参见[最新损失复核](BABEL_ROADMAP.md#prefix-loss-audit)。保留原始发布和操作记录。

正式代码提交 fd0a9ccd96cb9c398484000c30f9773b6cb292c5。参见[实验判据](../../experiments/20261223_prefix_distance_gpu_v1/DECISION.md)和[发布复查](../../experiments/20261223_prefix_distance_gpu_v1/AUDIT.md)。以下是仓库外部署方案，代码、行情和训练结果分开。不要同时执行 Git 目录版和离线版。

按 96G 单卡准备。两个训练目标分别用 381、382 从零训练。每路 39,681 次更新，共 158,724 次。仅用新版。预检、正式运行都没有时间截断，正式费用按预检估时评估。举例说，实测每步 1 秒时，光更新约 44.1 小时，另有评测、写盘和恢复。预检成功不会自动开训。

## 上传与核对

把本机 artifacts/babel-prefix-distance-v1.tar.gz 原名传到 /root/autodl-tmp/。不用上传旧权重。默认从现有行情缓存核验，找不到才从 tqdata_2015 重建。缓存保留时建议可用空间至少 10 GiB，重建时建议 16 GiB 以上。环境命令只借用 Python。新机仍需原行情或同一份已核验缓存。

~~~bash
(
  set -euo pipefail
  cd /root/autodl-tmp
  PKG=babel-prefix-distance-v1.tar.gz
  echo "c2ee7f7c039366e92b72a2c3312c636c4343278db0309a4139d68befb533e14f  $PKG" | sha256sum -c -
  mkdir -p babel-prefix-code
  EXP=babel-prefix-code/20261223_prefix_distance_gpu_v1
  if [ ! -e "$EXP" ]; then
    tar -xzf "$PKG" -C babel-prefix-code
  fi
  echo "03b52ddb7c68b31a1b3053c68df15bd8fc0f3d429499a5c66efd4ea2bafade48  $EXP/release.json" | sha256sum -c -
  df -h /root/autodl-tmp
  nvidia-smi
  export BABEL_PYTHON=/root/autodl-tmp/obson/experiments/20261130_state_allocation_v4/.venv/bin/python
  export BABEL_WORK=/root/autodl-tmp/babel-prefix-distance-v1
  bash "$EXP/scripts/autodl.sh" env
)
~~~

如果环境检查明确报告 No compatible environment，单独执行下行，完成后再跑上面的检查。仅安装依赖这一步需要联网，安装环境需要额外磁盘。

~~~bash
bash /root/autodl-tmp/babel-prefix-code/20261223_prefix_distance_gpu_v1/scripts/install.sh
~~~

## 预检

~~~bash
cd /root/autodl-tmp/babel-prefix-code/20261223_prefix_distance_gpu_v1 &&
export BABEL_PYTHON=/root/autodl-tmp/obson/experiments/20261130_state_allocation_v4/.venv/bin/python &&
bash scripts/session.sh preflight
~~~

核对 Preflight passed、2 seeds x 2 arms x 39681 updates、分块大小、估时。guarded 是加上余量的四路总估时，不是停止时间。遇到错误保留日志，不能跳过预检。若已有通过回执会复核身份并复用计划。

## 正式训练或中断后恢复

~~~bash
cd /root/autodl-tmp/babel-prefix-code/20261223_prefix_distance_gpu_v1 &&
export BABEL_PYTHON=/root/autodl-tmp/obson/experiments/20261130_state_allocation_v4/.venv/bin/python &&
bash scripts/session.sh run
~~~

只启动一次。每 256 步及监测点落盘，重复运行有进程锁。链接断开后先检查进度，确实中断才用同一 run 命令恢复。同配置下会复核已完成的包和最新断点。中断保留工作目录、日志和 download/interrupted-*。

## 查看进度

~~~bash
(
  set -e
  cd /root/autodl-tmp
  nvidia-smi --query-compute-apps=pid,process_name,used_gpu_memory --format=csv
  L=$(ls -1t babel-prefix-distance-v1-run.* | head -1)
  test -n "$L"
  tail -n 20 "$L"
  cd babel-prefix-distance-v1
  python3 - <<'STATUS'
import json
from pathlib import Path
for tag in ("original-seed-381","distance-seed-381","original-seed-382","distance-seed-382"):
    p=Path(tag)
    f=p/"latest.json"
    print(tag, json.loads(f.read_text())["step"] if f.exists() else "暂无断点")
    if (p/"learning.json").is_file():
        row=json.loads((p/"learning.json").read_text())["curve"][-1]
        print("最近监测",row["step"],"校准集最早和最近64根",*[row["calibration"][k] for k in ("oldest_eighth","newest_eighth")])
STATUS
)
~~~

## 跑完后取回

~~~bash
(
  set -e
  cd /root/autodl-tmp/babel-prefix-distance-v1
  test -s complete.json
  cat complete.json
  cd download
  ls -lh distance-*
  python3 - <<'VERIFY'
import json,hashlib
from pathlib import Path
files=["distance-review"]+[f"distance-{a}-seed-{s}" for s in (381,382) for a in ("original","distance")]
for name in files:
    p=Path(name+".tar.gz")
    receipt=json.loads(Path(str(p)+".json").read_text())
    with p.open("rb") as f:
        h=hashlib.file_digest(f,"sha256").hexdigest()
    if h!=receipt["sha256"] or p.stat().st_size!=receipt["bytes"]:
        raise SystemExit("包校验失败 "+str(p))
    print(p,h)
VERIFY
)
~~~

先发 distance-review.tar.gz 和它的 .json。这个轻包包含决策、每个收盘的逐根统计、原位影线响应、误报、梯度、曲线和固定样例。另把四个 distance-*-seed-*.tar.gz 及各自 .json 存在独立存储并复核。四个全包有权重、监测点快照、优化器、复算样例和训练代码。实例内核验不能替代离机回执。包内含行情，私下保存。
