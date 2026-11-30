# Babel 期货行情状态研究

每分钟收盘时，把同一合约已发生的价量压成一份可复用的行情状态。首批比较两种模型保留历史和描述当前行情的能力。六层编码器和同一步三任务与方案一致。逐行复审发现，已核实的隔夜跳幅尚未送入模型，共用开盘的可还原价位也有漏计。当前可单独做 AutoDL 设备预检；正式配对训练建议先修订跨段输入、读头初始化及评测口径。[首跑前逐行复审](experiments/20261130_state_allocation_v4/reports/20261130_source_readthrough/review.md)

| 想了解什么 | 从这里开始 |
|---|---|
| 用一页了解项目用途、当前进度与分阶段交付 | [期货行情还原与识别项目简报（Word）](docs/babel/期货行情还原与识别项目简报.docx) |
| 用同一段行情看懂数据处理、模型、数学、混训、评测与应用交付 | [项目推进路线图（Word）](docs/babel/期货行情模型项目路线图.docx) |
| 已经完成什么，接下来做什么 | [路线图](docs/babel/BABEL_ROADMAP.md#current-review) · [研究问题速查](docs/babel/BABEL_ROADMAP.md#research-questions) · [实际工作顺序](docs/babel/BABEL_ROADMAP.md#work-sequence) |
| 怎样启动当前首批训练 | [AutoDL 运行说明](experiments/20261130_state_allocation_v4/README.md) · [代码审计](experiments/20261130_state_allocation_v4/reports/code_audit/review.md) |
| 模型能看什么，怎样学习 | [模型架构与张量](docs/babel/BABEL_MODEL_ARCHITECTURE.md) · [混合训练](docs/babel/BABEL_ROADMAP.md#training-tasks) |
| 哪些品种能验证哪些用途 | [数据资格回执](experiments/20261130_state_allocation_v4/reports/code_audit/qualification.json) · [原价与锚点](docs/babel/BABEL_ROADMAP.md#historical-price-anchors) · [方向分类与技术形态](docs/babel/BABEL_ROADMAP.md#technical-patterns) · [验收条件](docs/babel/BABEL_ROADMAP.md#delivery-criteria) |

工作分支为 `codex/babel-next`。本地项目目录为 `/Users/bardan/Documents/Codex/来自旧电脑-20261031/obson`，唯一原始数据根目录为 `/Users/bardan/private/tqdata_2015`。每个实验独立发布。旧实验的代码、失败记录和数据依据可按提交追溯。[实验目录约定](experiments/README.md) · [分析和回复原则](docs/babel/BABEL_EXPERIMENT_WORKFLOW.md) · [逐次进度](docs/babel/BABEL_PROGRESS_LOG.jsonl) · [分支迁移清单](docs/babel/BRANCH_BASELINE.json)

在仓库根目录运行以下命令可检查实验目录与发布记录。

```bash
python3 tools/experiment_guard.py --base HEAD
python3 -m unittest discover -s tests -v
```
