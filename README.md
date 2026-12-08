# Babel 期货行情状态研究

每根 K 线收盘后，把同一合约、同一周期最近 512 根行情存成一个 768 维状态。本轮用纯价格输入、16 层编码与 16 层解码，在同一步直接训练价位、实体影线和转折。已核定行情、完成代码与开分前验收设计，3.46 亿参数版本由用户在 96G AutoDL 启动，整轮 24 小时，开训前按实测速度锁定两个种子的共同预算。

| 想了解什么 | 从这里开始 |
|---|---|
| 当前走到哪一步，下一个交付物是什么 | [现行路线图](docs/babel/BABEL_ROADMAP.md) · [阶段与交付](docs/babel/BABEL_ROADMAP.md#current-stages) |
| 数据、编码器和同一步训练怎样配合 | [数据与时间](docs/babel/BABEL_ROADMAP.md#current-data) · [架构图与张量](docs/babel/BABEL_ROADMAP.md#current-encoder) · [训练任务与权重](docs/babel/BABEL_ROADMAP.md#current-training) |
| 怎样判断从一个向量读回了真实行情 | [独立验收](docs/babel/BABEL_ROADMAP.md#current-acceptance) · [研究问题与既有证据](docs/babel/BABEL_ROADMAP.md#current-evidence) |
| 运行本次 96G／24 小时试训 | [AutoDL 纯价格训练与导出](experiments/20261208_price_autoencoder_96g_v1/README.md) · [已锁定的判断条件](experiments/20261208_price_autoencoder_96g_v1/DECISION.md) |
| 查阅前期材料 | [早期项目简报（Word）](docs/babel/期货行情还原与识别项目简报.docx) · [早期项目路线（Word）](docs/babel/期货行情模型项目路线图.docx) · [各轮实验实测与原方案](docs/babel/BABEL_ROADMAP.md#current-review) |

工作分支为 `codex/babel-next`。本地项目目录为 `/Users/bardan/Documents/Codex/来自旧电脑-20261031/obson`，唯一原始数据根目录为 `/Users/bardan/private/tqdata_2015`。每个实验独立发布。旧实验的代码、失败记录和数据依据可按提交追溯。[实验目录约定](experiments/README.md) · [分析和回复原则](docs/babel/BABEL_EXPERIMENT_WORKFLOW.md) · [逐次进度](docs/babel/BABEL_PROGRESS_LOG.jsonl) · [分支迁移清单](docs/babel/BRANCH_BASELINE.json)

在仓库根目录运行以下命令可检查实验目录与发布记录。

```bash
python3 tools/experiment_guard.py --base HEAD
python3 -m unittest discover -s tests -v
```
