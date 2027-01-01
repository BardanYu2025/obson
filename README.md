# 谜底

能否从世界留下的时间序列，学到一份既保留细节、又能揭示结构的高维表征？

[项目愿景](docs/babel/谜底.md) · [研究路线与证据](docs/babel/BABEL_ROADMAP.md#project-requirements) · [当前进度](docs/babel/BABEL_ROADMAP.md#fragment-assignment)

第一项研究是 K 线。每根收盘后，只用当时已经发生的行情，保存一份能展开、能比较、能换个问题继续使用的记录。已有价格模型在同周期窗口上用 4096 维记录还原逐根四价。记录包含长度、首开和尺度，另有 4093 个学习值。能否从中直接利用行情结构，仍在研究。

| 想了解什么 | 从这里开始 |
|---|---|
| 已有价格记忆能做到什么 | [三份冻结权重的复核](experiments/20261227_frozen_price_diagnosis_v1/reports/20261227_review_32be12cb/review.md) · [原模型](experiments/20261225_write_start_gpu_v2/src/model.py) |
| 相同起终点、不同经过怎样进入注意力 | [从路径推导旋转](docs/babel/KLINE_PATH_PROJECTION.md)，目前只做数学与人工序列核对 |
| 第 236 步得到什么结论 | [片段与背景配对](experiments/20261231_fragment_assignment_v1/reports/20261231_screen/review.md) |
| 早期 32 行记忆如何设计 | [有序编码与运行](experiments/20261214_event_memory_v1/README.md) · [配置](experiments/20261214_event_memory_v1/configs/design.json) · [判据和停止条件](experiments/20261214_event_memory_v1/DECISION.md) · [专家对照报告](docs/babel/K线行情记忆与语义向量技术报告_时间对齐与专家对照.pdf) |
| 早期四任务的结果 | [四任务证据](docs/babel/BABEL_ROADMAP.md#current-evidence) |
| 查看 96G 纯价格试训结果 | [原价与还原图、梯度及开发结论](experiments/20261208_price_autoencoder_96g_v1/reports/20261210_development_8232febd/review.md) · [事前判断条件](experiments/20261208_price_autoencoder_96g_v1/DECISION.md) |
| 查阅前期材料 | [早期项目简报（Word）](docs/babel/期货行情还原与识别项目简报.docx) · [早期项目路线（Word）](docs/babel/期货行情模型项目路线图.docx) · [各轮实验实测与原方案](docs/babel/BABEL_ROADMAP.md#current-review) |

Babel 是已有实验和资产的标识。工作分支为 `codex/babel-next`。本地项目目录为 `/Users/bardan/Documents/Codex/来自旧电脑-20261031/obson`，唯一原始数据根目录为 `/Users/bardan/private/tqdata_2015`。每个实验独立发布。旧实验的代码、失败记录和数据依据可按提交追溯。[实验目录约定](experiments/README.md) · [分析和回复原则](docs/babel/BABEL_EXPERIMENT_WORKFLOW.md) · [逐次进度](docs/babel/BABEL_PROGRESS_LOG.jsonl) · [分支迁移清单](docs/babel/BRANCH_BASELINE.json)

在仓库根目录运行以下命令可检查实验目录与发布记录。

```bash
python3 tools/experiment_guard.py --base HEAD
python3 -m unittest discover -s tests -v
```
