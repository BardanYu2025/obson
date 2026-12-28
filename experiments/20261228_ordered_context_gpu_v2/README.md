# 同一份价格记忆，能否更方便地读出历史关系

2026-12-28 · 第 173 步 · F01 数据、F02 价格、F03 顺序、F05 细节、F11 冻结复用。仅用于机制验证。先读 [预定判据和数学说明](DECISION.md)。

**本次只训练最后两层写入。** 旧 873-A、874-A 各自冻结，保留原解码器。把 4093 个学习值一起变换后保存，仍是一条 4096 个单精度数的记录。三个元数据用于价格恢复。换一道新问题，先把写入冻结，另拟合线性读头，再到更晚的行情计分。位置排名和距离属于人为选定的学习目标。若成绩提高，证据限于关系更好读。

## 用哪次结果回答问题

正式比较只看 384 步末次。旧 96 步方案在新目录独立重跑，不能拿长日程第 96 步替代。两个日程的第 96 步相比，看学习率衰减快慢的影响。长日程内部从 96 到 384 步，看继续优化的收益。再检查 288 到 384 步是否还有变化。每组都看同一批新行情。原始相对价格组作为独立输入对照，固定随机组一直保持初值。

每个种子在 formal/873-A 或 formal/874-A 中单列以下证据。

|文件|用来判断什么|
|---|---|
|fairness.json|输入、初值、答案、错配次序、日程和实际更新次数是否一致|
|curves.svg 与 curves.csv|训练拟合、新窗口同题、陌生问题、价格、转折和影线怎样变化|
|curves.json|六项误差、逐跨度结果、写入位移、逆变换精度、三组配对比较及区间|
|reader-sizes.csv|换一批独立读头样本以后，迁移是否仍受读取数据量限制|
|long 和 short 下的 relations.json、price.json、signals.json|完整末步关系、三个周期逐价和单根响应，短日程只作参照|

曲线在两条日程完成后统一回放。CSV 中固定组横轴用于对齐，实际更新数恒为零。各组训练地址相同，抽样价格另用同一批开发地址，只有 all 行写入共用值。seen 和 held 行分别列新窗口的原品种、单列品种。曲线缺项留空。原始相对价格组没有旧模型的解码入口。

## 在 AutoDL 的离线目录执行

保留 /root/autodl-tmp/babel-write-start-v2 中的 inputs 和 download 下原两份 A 完整包。本轮离线包名为 babel-ordered-context-v2.tar.gz。解压后进入 20261228_ordered_context_gpu_v2。运行包已包含档位表及冻结配置。依赖沿用原 Python 3.12、torch 2.8.0+cu128、numpy 2.3.3。脚本自动找旧虚拟环境，只借用依赖。需要时可设置 BABEL_PYTHON 和 BABEL_PARENT。输出默认 /root/autodl-tmp/babel-ordered-context-v2。实际权重只能由用户在 AutoDL 执行。不要删除旧目录。

先在无卡模式核对文件。核对不会载入任何模型。

```bash
bash scripts/session.sh verify
df -h /root/autodl-tmp
```

建议 96G 单卡，数据盘至少 52 GiB 可用。预检测速度和显存。预检会重放原始价格，缓存冻结的训练内容，做少量可丢弃的写入更新，验证断点、独立进程下一次更新和原价。只核开发题量，不看开发模型分数。若价格或弱响应保护失败，查看输出目录下 pilot 中的 signals.json、price.json 和 download/interrupted-*/failure-review.tar.gz，不启动正式运行。

```bash
bash scripts/session.sh preflight
```

看完末尾的时长估计和预检通过信息，再单独启动正式运行。两阶段都在后台执行，Ctrl+C 只退出看日志。已有任务运行时不要重复启动。真正中断后，同一台机器保留工作盘和路径，直接重新执行原阶段命令。每八步原子写断点。重启会复核身份并跳过已核验导出，未完成的计分可从末步重新计算。不会自动扩预算或到点杀进程。

```bash
bash scripts/session.sh run
```

完成后给研究复核的是 download/ordered-context-v2-review.tar.gz 及同名 .json。两份 ordered-v2-873-A.tar.gz、ordered-v2-874-A.tar.gz 各含完整父包、价格输入、写入参数、Adam、发布代码、独立读头和结果。每份都要保存在受控的独立存储并核对同名 .json 内的 SHA256，包含行情，不上传公开仓库。成功导出不代表已经离机。轻量包、日志与 Git 均不能替代完整包。

## 恢复和单独读取

完整包已在自动导出时解入空目录复核。要在同规格 AutoDL 再验，先核对整包 SHA，将可信完整包解到新空目录。在解开的 code/ 下用原环境运行以下命令。不得执行来历不明的权重或代码。

```bash
export BABEL_PARENT="$(dirname "$PWD")/parent"
export CUBLAS_WORKSPACE_CONFIG=:4096:8 NVIDIA_TF32_OVERRIDE=0
unset PYTHONPATH PYTHONHOME PYTHONOPTIMIZE TORCH_ALLOW_TF32_CUBLAS_OVERRIDE
/root/autodl-tmp/obson/experiments/20261130_state_allocation_v4/.venv/bin/python -B -m src.train ../run/long/trained
```

短日程可将上文 long 换成 short。接口见 src/train.py 的 replay。推理时可用 exported 仅取末端变换参数，用 src.writer.reconstructed 从单条记录恢复价格。新读头文件是 run/long/reader.pt。其 coefficients 依次为学习内容均值、二维系数矩阵、答案截距。按 keys 和 sizes 分列，调用 src.questions.answer 时只给记录的第 4 至 4096 个数。另加尺度的幅度诊断单列，不送给其他问题。
