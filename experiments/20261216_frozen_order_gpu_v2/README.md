# 每根状态里，高低点的顺序在哪里变得难读

2026 年 12 月 16 日。F02 过去内容、F03 移窗、F05 信息组织、F11 独立用途、F01 零步比较。一次冻结诊断，模型更新为零。设计和分母来自 [独立资格核查](../20261216_order_intervention_v1/reports/20261216_screen/review.md)，沿用 [价格参照发布版](../20261216_reference_gpu_v2/README.md) 的两个完整导出包。独立源文件与来源 SHA 见 [清单](configs/origin.json)。本目录没有训练入口，不会重新训练缺失的模型。

## 为什么单独修复预检

[前一版](../20261216_frozen_order_gpu_v1/README.md)在 AutoDL 已通过两包 SHA 和市场校验。种子 42 的 first 组原样例重放中，U 有 2/2,048 项不等，未进入正式诊断。原模型导出时在推理模式下保留了参数的默认标记。上一版诊断还关闭了每个参数的 requires_grad。PyTorch 2.8 本地合成追踪显示，查询打分从二维矩阵乘法变成批量矩阵乘法。CUDA 误差的具体来源仍待现场对照。

本版对全部模型显式采用原导出的二维乘法。把每个位置的 8 个键值排成 [批量×512, 8]，逐行乘以 [8, 7] 的查询转置，恢复到 [批量, 7, 512]。每个位置的点积只沿 8 个分量求和。模型继续冻结，时间位置、原权重、数据和判据不变。

预检对每个原样例打印 v1_U、H、U、OHLC 与原包不一致的个数。v1_U 只在该处复算旧写法，不参与评测，也不能用于替代新版。要求 H、U、OHLC 逐值相同，任一不符立即停止。两个种子两种参照的结果写入新计划，正式运行前复核。旧工作目录保持原样。

## 具体比较

一个父段取同品种、月份合约、同周期连续 1,023 根，按北京时间所属区间分组。官方映射确认交易日与换月。补平、异常空缺、无效、分区界线和换月会切断序列。正常休市只保留栏序。同一品种同一市场块内按结束时间去重。只分析合格的 1 分钟，排除 IF、lh、sn、OI、SA 和 2025 年起的最终留出。重建缓存时沿用原全文件预处理和哈希，诊断不索引留出。

在原始父段只交换第 255、256 根最高价，另做最低价，两个价格必须不同，两版必须满足 OHLC 约束且交换后高大于低。交换是人为干预，不作实际成交。第 512、513、639 根收盘时各裁独立 512 根，位置变为 255/256、254/255、128/129。第 1,023 根检查两版内容和状态已经相同。这是独立窗口实现，不是增量缓存性能测试。审核时分别报告以下情况。

| 表示 | 怎么看 |
|---|---|
| H | 保存 512×4 FP16，直接对目标两行做线性读取，另从完整 H 逆变换、累计相对价再比较高低 |
| X | 汇总前 512×32 FP32 的两行。完整矩阵 65,536 字节，读取两行 256 字节。它能访问指定位置，不是同容量摘要 |
| U | 已训练的 8×32 FP16 全局摘要，512 字节。另看舍入前的 FP32，检查数值精度 |
| PCA | 对同一 X 固定分组，左对齐补零至 7×32，取两条主成分。128×2 FP16 共 512 字节。共享投影基和中心另计 5,376 字节，不按窗口重复计算 |
| 极值表、原价与收盘 | 同为 512 字节的极值位置表同时报告整表线性读取与能明确读出两个极值时的规则答案。缺一根就弃答计错，尤其是同格两根。原价必须全对，仅收盘应为机会水平 |

四根一格按连续段锚定，最多 129 个片段时合并最老两个片段。每个种子、参照、权重阶段的 PCA 独立拟合，高低两题及三个时点共用。只看训练区预定的前 512 个父窗的首个 512 根原版。该顺序恰好为 AP 217 窗和 CF 295 窗，读法失败不足以否定分段写入。校准取 2022 年第四季度，最高价 225 个父窗、最低价 236 个。开发取 2023–2024，分别 1,898、1,880 个，均覆盖 39 个品种与 27 块。高低题样本可能重合，不相加。

预检和运行的两个种子均为 42、43，各含第 4,096 步 first、current 及相同种子独立生成的零步参照。所有参数禁止梯度。初始参照只从包内复制固定正余弦缓冲区，重新生成的参数和缓冲区必须合在一起通过原始零步指纹。每个完整包在解码前核对外层、39 个成员、计划、检查点及训练地址。随后精确重放原样例 H、U 与 OHLC，检查全模型指纹。预检只用训练区高、低各 64 对做全批量试算。正式运行再次核对计划、投影和试算输出，逐项校验模型未变。规则见 [决策卡](DECISION.md)。

## AutoDL

在当前分支执行。通过离线 Git 包更新到本版时跳过联网 pull 行。先执行核对，必须有上次的两个完整原包，不能用 reference-review 代替。可用 BABEL_PARENTS 指定下载目录，用 BABEL_CACHE 指定已核验市场缓存。显式指定的缓存出错不自动改用其他副本。默认优先本轮缓存，再查 babel-event-memory-v3、babel-position-memory-v1、babel-reference-gpu-v2 的 cache。若都没有，预检从 /root/autodl-tmp/tqdata_2015 重建。缓存已在时留 1 GiB，重建前留 5 GiB，安装环境另计。

```bash
(
set -eo pipefail
cd /root/autodl-tmp/obson
test "$(git branch --show-current)" = codex/babel-next
timeout 60 git -c http.version=HTTP/1.1 pull --ff-only origin codex/babel-next
EXP=experiments/20261216_frozen_order_gpu_v2
export BABEL_DATA=/root/autodl-tmp/tqdata_2015
export BABEL_PARENTS=/root/autodl-tmp/babel-reference-gpu-v2/download
export BABEL_WORK=/root/autodl-tmp/babel-frozen-order-gpu-v2
bash "$EXP/scripts/autodl.sh" verify
bash "$EXP/scripts/autodl.sh" env
LOG=$(mktemp /root/autodl-tmp/babel-order-v2-preflight.XXXXXXXX)
bash "$EXP/scripts/autodl.sh" preflight 2>&1 | tee "$LOG"
test -s "$BABEL_WORK/plan-receipt.json"
)
```

复用兼容的 Python 3.11–3.13、torch 2.8.0+cu128、NumPy 2.3.3 环境。若找不到，在仓库根目录单独执行 `bash experiments/20261216_frozen_order_gpu_v2/scripts/install.sh`，再预检。使用源码目录之外旧环境的 Python 解释器不会导入旧实验模块。PyTorch 显存分配上限取 8 GiB 与总量 88% 的小者。上限不代表实测占用。

```bash
(
 set -e
 cd /root/autodl-tmp/obson
 EXP=experiments/20261216_frozen_order_gpu_v2
 export BABEL_DATA=/root/autodl-tmp/tqdata_2015
 export BABEL_PARENTS=/root/autodl-tmp/babel-reference-gpu-v2/download
 export BABEL_WORK=/root/autodl-tmp/babel-frozen-order-gpu-v2
 test -s "$BABEL_WORK/plan-receipt.json"
 LOG=$(mktemp /root/autodl-tmp/babel-order-v2-run.XXXXXXXX)
 nohup bash "$EXP/scripts/autodl.sh" run > "$LOG" 2>&1 < /dev/null &
 PID=$!
 echo "PID=$PID  LOG=$LOG"
 tail --pid="$PID" -n 40 -F "$LOG"
 wait "$PID"
 test -s "$BABEL_WORK/complete.json"
)
```

同一工作目录用文件锁排除重复运行。可在同环境下重复正式命令，从已核验的整项记录继续。读取与判定完成后，程序在新目录重读两个包，完整包额外在新进程复算，成功后才写 complete.json。重新执行会验证完成记录。请把 download 下的 order-review.tar.gz 和同名 .json 交回复核。另保存 order-full.tar.gz 和同名 .json 作离机备份，完整包包含两个原始导出包、封存源代码与本次逐项预测，不包含市场库。Git 不能代替权重备份。

本地测试只用合成行情和自造权重。根目录执行 `PYTHONPATH="$PWD/$EXP" .venv/bin/python -m pytest -q "$EXP/tests"`。
