# Babel 期货行情状态研究

在每根 K 线收盘时，将一个真实合约、一个周期最近 512 根行情编码为一个 768 维向量。先用未见行情验证它记住了哪些位置的四价、影线和转折，再确定可交付的描述与检索用途。现已交付单周期编码器、混训与冻结验收代码，并完成全量原始行情资格核对。AutoDL 已核实数据，在设置显存上限时退出，正式训练为零步。修正版可用原缓存重新进入设备预检。

| 想了解什么 | 从这里开始 |
|---|---|
| 当前走到哪一步，下一个交付物是什么 | [现行路线图](docs/babel/BABEL_ROADMAP.md) · [阶段与交付](docs/babel/BABEL_ROADMAP.md#current-stages) |
| 数据、编码器和同一步训练怎样配合 | [数据与时间](docs/babel/BABEL_ROADMAP.md#current-data) · [架构图与张量](docs/babel/BABEL_ROADMAP.md#current-encoder) · [训练任务与权重](docs/babel/BABEL_ROADMAP.md#current-training) |
| 怎样判断从一个向量读回了真实行情 | [独立验收](docs/babel/BABEL_ROADMAP.md#current-acceptance) · [研究问题与既有证据](docs/babel/BABEL_ROADMAP.md#current-evidence) |
| 运行本次 32G 单卡实验 | [AutoDL 数据盘训练与逐根对照](experiments/20261207_field_readback_alignment_v3/README.md#autodl) · [已锁定的判断条件](experiments/20261207_single_period_memory_v3/DECISION.md) |
| 查阅前期材料 | [早期项目简报（Word）](docs/babel/期货行情还原与识别项目简报.docx) · [早期项目路线（Word）](docs/babel/期货行情模型项目路线图.docx) · [各轮实验实测与原方案](docs/babel/BABEL_ROADMAP.md#current-review) |

工作分支为 `codex/babel-next`。本地项目目录为 `/Users/bardan/Documents/Codex/来自旧电脑-20261031/obson`，唯一原始数据根目录为 `/Users/bardan/private/tqdata_2015`。每个实验独立发布。旧实验的代码、失败记录和数据依据可按提交追溯。[实验目录约定](experiments/README.md) · [分析和回复原则](docs/babel/BABEL_EXPERIMENT_WORKFLOW.md) · [逐次进度](docs/babel/BABEL_PROGRESS_LOG.jsonl) · [分支迁移清单](docs/babel/BRANCH_BASELINE.json)

在仓库根目录运行以下命令可检查实验目录与发布记录。

```bash
python3 tools/experiment_guard.py --base HEAD
python3 -m unittest discover -s tests -v
```
