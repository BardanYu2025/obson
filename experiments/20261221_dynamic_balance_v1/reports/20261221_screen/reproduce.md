# 人工行情对照的运行核查

研究源代码和判据已经冻结。[试验设计](../../README.md)给出三类干预和入选条件。一次性封存脚本的批量入口传错了受试任务的位置参数。首次执行完成了人工预检和三条独立参考轨迹，随后在把场景名转成整数时失败，没有进入受试更新。下面给出实际用过的模块调用顺序，取代 README 内直接运行批量入口的重现说明。没有改动封存代码，不能直接重跑 `src.launch`。

仅用于复核人工数据。需在没有旧运行结果的干净副本运行。环境依赖见 [requirements.lock](../../requirements.lock)。根目录设 PYTHONPATH 为当前实验的绝对目录。使用独立 CPU 进程，每进程单线程，固定 OMP_NUM_THREADS、OPENBLAS_NUM_THREADS、MKL_NUM_THREADS、VECLIB_MAXIMUM_THREADS 为 1。所有命令由仓库根执行。

```bash
set -eu
export PYTHONPATH="$PWD/experiments/20261221_dynamic_balance_v1"
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1
test ! -d "$PYTHONPATH/runs/screen"
python -B -m src.execute base
for scene in clean weak noise; do
    python -B -m src.execute schedule "$scene"
done
```

上面对应第一次启动已完成的四个作业。三种参考场景可以并行。下一段完整列出实际受试命令，封存程序按场景、方法、种子接收参数，任务枚举顺序仍按方法、种子、场景。重现时只运行一次，原始失败日志留在本地归档。

```bash
python -B - <<'PY' >"$PYTHONPATH/runs/by-cli.log" 2>&1
import time,sys,subprocess
from concurrent.futures import ThreadPoolExecutor
from itertools import product
from src import launch as jobs
jobs.seal()
jobs.START=time.monotonic()
c=jobs.CFG['screen']
assert len(list((jobs.ROOT/'runs/screen').glob('*')))==4
with ThreadPoolExecutor(max_workers=5) as ex:
    list(ex.map(jobs.launch, (('trial',scene,pol,seed) for pol,seed,scene in product(c['policies'],c['seeds'],c['scenes']))))
with (jobs.ROOT/'runs/verdict.json').open('x') as f:
    subprocess.run([sys.executable,'-B','-m','src.judge'],stdout=f,check=True)
PY
tail -5 "$PYTHONPATH/runs/by-cli.log"
```

## 复核细节

- [原判据的判定明细](verdict.json)由冻结的 `src.judge` 计算。两个动态候选都按事先标准判定。每项样本误差先对同一母对内两条路径和正负镜像平均，再对母对加总分子与分母。前高、前低任务按六类的平均召回，方向和顺序各按两类平均召回。
- [额外复核](audit.json)核对 30 份输出、720 份快照指纹，恢复 120 个末步网络逐母对重算，检查 3000 个更新观测点的梯度开关。辅助比较按冻结的 46531 种子和 4000 次母对自助抽样复核，均值与动态差异区间属于补充解释。它们不改变原判定。
- 在原评分中，遮挡视图将洞内字段清零，但没有排除这些位置的注意力。训练时还屏蔽相应位置。补充复核用同一批末步状态和相同镜像考题，重新给注意力传有效位置。遮挡净位移的两列数值按原评分、训练口径的顺序存放。只复核这一处，不更换原口径，不增加训练。两种情况下均逐对要求可见输入与预测一致、真值互为相反数，且相对误差等于 1 加预测平方和除以真值平方和。
- [曲线数据](curves.json)中各场景 reference 是独立参考网每 64 步的完整统计，weights 是五条系数表。scores 依次按方法、种子、快照、A 至 D、指标排序。gradient_blocks_sampled 仅记录每 16 步抽查的主干梯度份额在每块的平均，只对应宽 32 的遮挡，不能当整段所有宽度的份额。调权用的是参考网络对所有宽度逐步记录的份额。
- [归档回执](archive.json)对应本机打包、逐项重新读取并核验的合成状态、原始记录、日志和封存源文件。没有上传完整包，没有可续训的优化器状态，也没有市场模型离机备份。合成状态仅供复算。
