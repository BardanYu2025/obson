# Babel 期货行情状态研究

每根 K 线收盘后，使用同合约同周期最近 512 根已发生的行情，输出 28 行细节与 4 行独立尺度向量。当前研究移除问答网络以后能否检索和复用，并独立验证价格与转折。普通组与有序汇总组各两个种子，代码已发布，真实训练由用户在 AutoDL 启动。[运行与恢复](experiments/20261214_ordered_geometry_v1/README.md) · [此前专家对照报告](docs/babel/K线行情记忆与语义向量技术报告_时间对齐与专家对照.pdf)

| 想了解什么 | 从这里开始 |
|---|---|
| 当前目标和进度 | [路线图](docs/babel/BABEL_ROADMAP.md#ordered-geometry) · [实验说明](experiments/20261214_ordered_geometry_v1/README.md) |
| 数据、架构与同一步训练 | [模型、数学与训练方法](experiments/20261214_ordered_geometry_v1/README.md) · [配置](experiments/20261214_ordered_geometry_v1/configs/design.json) |
| 怎样验证检索、迁移与历史还原 | [判据和停止条件](experiments/20261214_ordered_geometry_v1/DECISION.md) · [已完成四任务的证据](docs/babel/BABEL_ROADMAP.md#current-evidence) |
| 查看 96G 纯价格试训结果 | [原价与还原图、梯度及开发结论](experiments/20261208_price_autoencoder_96g_v1/reports/20261210_development_8232febd/review.md) · [事前判断条件](experiments/20261208_price_autoencoder_96g_v1/DECISION.md) |
| 查阅前期材料 | [早期项目简报（Word）](docs/babel/期货行情还原与识别项目简报.docx) · [早期项目路线（Word）](docs/babel/期货行情模型项目路线图.docx) · [各轮实验实测与原方案](docs/babel/BABEL_ROADMAP.md#current-review) |

工作分支为 `codex/babel-next`。本地项目目录为 `/Users/bardan/Documents/Codex/来自旧电脑-20261031/obson`，唯一原始数据根目录为 `/Users/bardan/private/tqdata_2015`。每个实验独立发布。旧实验的代码、失败记录和数据依据可按提交追溯。[实验目录约定](experiments/README.md) · [分析和回复原则](docs/babel/BABEL_EXPERIMENT_WORKFLOW.md) · [逐次进度](docs/babel/BABEL_PROGRESS_LOG.jsonl) · [分支迁移清单](docs/babel/BRANCH_BASELINE.json)

在仓库根目录运行以下命令可检查实验目录与发布记录。

```bash
python3 tools/experiment_guard.py --base HEAD
python3 -m unittest discover -s tests -v
```
