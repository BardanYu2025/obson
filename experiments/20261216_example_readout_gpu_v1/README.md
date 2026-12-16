# 固定价格记录上的跨品种示例辨认

**一次只检验示例辨认梯度。** 1 分钟、同合约的 513 根母窗形成相邻两个 512 根窗口。种子 42 与 43 各自从相同初值复制两份新模型。两组共用一份批次，六项全算。control 截断示例损失的梯度，example 让它回传。只用末步开发成绩，不加载旧模型。文档见 [事前判据](DECISION.md)、[代码复查](AUDIT.md) 和 [来源](configs/origin.json)。

## AutoDL 单卡

在已有的 codex/babel-next 工作区分别执行。Git 拉取失败不能继续。release.json 的发布哈希另见仓库路线图。工作目录、断点、日志与其他实验分开。禁止同时启动第二套。

```bash
(
  set -eo pipefail
  cd /root/autodl-tmp/obson
  test "$(git branch --show-current)" = codex/babel-next
  git -c http.version=HTTP/1.1 pull --ff-only origin codex/babel-next
  EXP=experiments/20261216_example_readout_gpu_v1
  git log -1 --oneline -- "$EXP/release.json"
  sha256sum "$EXP/release.json"
  df -h /root/autodl-tmp
  nvidia-smi
  bash "$EXP/scripts/autodl.sh" env
)
```

优先使用已有虚拟环境。路径中可能出现以前实验的目录名，仅复用解释器与已经安装的第三方依赖。启动脚本清除外部 Python 模块搜索路径。无兼容环境才在仓库根执行 `bash experiments/20261216_example_readout_gpu_v1/scripts/install.sh`。需要 Python 3.11–3.13、PyTorch 2.8.0+cu128、NumPy 2.3.3，重建缓存另需 PyArrow 26.0.1。

```bash
(
  set -eo pipefail
  cd /root/autodl-tmp/obson
  EXP=experiments/20261216_example_readout_gpu_v1
  export BABEL_DATA=/root/autodl-tmp/tqdata_2015
  export BABEL_WORK=/root/autodl-tmp/babel-example-readout-gpu-v1
  LOG=$(mktemp /root/autodl-tmp/babel-readout-preflight.XXXXXXXX)
  echo "$LOG"
  bash "$EXP/scripts/autodl.sh" preflight 2>&1 | tee "$LOG"
  test -s "$BABEL_WORK/plan-receipt.json"
)
```

默认只读核验 babel-event-memory-v3/cache，缺目录时也查 babel-position-memory-v1/cache。可通过 BABEL_CACHE 指定同指纹目录。缺少缓存时才使用 tqdata_2015 生成本实验缓存。身份不符会停止。缓存已存在需至少 5 GiB 空间，重建前至少 9 GiB。只用月份合约，主力分钟时钟和官方映射只作资格判断。沿用旧市场清单的字节以核验缓存，market-source.json 中的旧网络字段不控制本轮。正式参数只读 protocol.json。

预检会在临时目录实际做少量训练批更新、导出和新进程恢复。正式模型另从零初始化。检查两种子均通过、耗时与显存后，另行正式启动。预检不会转入正式训练。

```bash
(
  set -e
  cd /root/autodl-tmp/obson
  EXP=experiments/20261216_example_readout_gpu_v1
  export BABEL_DATA=/root/autodl-tmp/tqdata_2015
  export BABEL_WORK=/root/autodl-tmp/babel-example-readout-gpu-v1
  test -s "$BABEL_WORK/plan.json"
  test -s "$BABEL_WORK/plan-receipt.json"
  LOG=$(mktemp /root/autodl-tmp/babel-readout-run.XXXXXXXX)
  nohup bash "$EXP/scripts/autodl.sh" run > "$LOG" 2>&1 < /dev/null &
  PID=$!
  echo "训练 PID=$PID 日志=$LOG"
  tail --pid="$PID" -n 30 -F "$LOG"
)
```

进度一行代表同一种子的两组各更新一次。每 128 步原子保存两组模型及各自优化器。中断后保留完整工作目录，检查 GPU 环境与发布版本未变，再执行同一正式命令。以 latest.json 指向的完整断点为准，无自动延时或截止。已有进程持锁时新命令退出。只关闭 tail 不会停止后台实验。不要手工修改时钟、计划或锁文件。

## 跑完

必须看到工作目录 complete.json 和 Development complete。先取 download/readout-review.tar.gz 与同名 .json。复核包包括两份末步及零步结果、每窗向量、答案、分数、梯度、训练日志、排表和归档清单。另行保存 download/readout-pair-42.tar.gz、download/readout-pair-43.tar.gz 及各自 .json，包含完整参数、优化器、代码、配置、示例、向量及读法。两个种子均在独立解包目录中由新进程检验。确认本机 SHA 与回执前勿删服务器目录。复核包和 Git 均不代替完整权重。

```bash
cd /root/autodl-tmp/babel-example-readout-gpu-v1 && test -s complete.json && python3 - <<'PY'
import hashlib, json, pathlib
root=pathlib.Path('download')
run=json.loads(pathlib.Path('complete.json').read_text())
for ref in [run['review'], *run['archives'].values()]:
    f=root/ref['name']
    assert json.loads(pathlib.Path(str(f)+'.json').read_text())==ref
    with f.open('rb') as stream:
        assert hashlib.file_digest(stream,'sha256').hexdigest()==ref['sha256']
    print('OK', f, ref['sha256'])
print(run['decision']['scope'])
PY
```

真实权重只由用户在 AutoDL CUDA 执行。合成检查在仓库根令 E 指向本目录，使用 `PYTHONPATH="$PWD/$E" .venv/bin/python -m pytest -q "$E/tests"`。合成测试不提供真实性能分数。
