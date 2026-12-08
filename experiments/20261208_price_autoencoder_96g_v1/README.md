# 96G 单卡上的 512 根纯价格重建

检验同一架构加宽后，一个 768 维末状态能否兼顾价格与分钟转折。16 层因果编码器宽 1,024，16 层位置解码器宽 768，共 345,616,900 个参数。两个种子从零开始。训练前用实卡速度选定两个种子的相同步数，从第一次启动起共用一个 24 小时窗口。[事前判据](DECISION.md) · [训练与验收路线](../../docs/babel/BABEL_ROADMAP.md#current-training)

## AutoDL 启动

已有仓库和行情在数据盘时，执行下面这一段。开关 `--confirm-if-qualified` 明确允许双种子开发验收完成后，对共同入围且市场支持充足的项目自动做一次独立确认。整个流程在同一个计时器内。只需开发结论时，可省略这个开关。

```bash
cd /root/autodl-tmp/obson && git pull --ff-only origin codex/babel-next && (
  EXP=experiments/20261208_price_autoencoder_96g_v1
  nohup bash "$EXP/scripts/autodl.sh" run --confirm-if-qualified \
    > /root/autodl-tmp/babel-price-96g.log 2>&1 < /dev/null &
  echo "训练 PID=$!"
) && tail -f /root/autodl-tmp/babel-price-96g.log
```

- 工作目录是 `/root/autodl-tmp/babel-price-autoencoder-96g`。建议在行情缓存外再留 **24 GiB**。程序用本卡实际保存的断点大小复核空间。缺缓存时制备约 2.6 GiB 行情，首次安装软件也需要空间。使用其他目录可传 `--work`。
- 同盘优先查找 `babel-price-autoencoder-v1`、`babel-single-period-v3`、`babel-single-period-v2` 的行情缓存。只取通过 SHA 核验的行情、目录与资格清单。全新实例应先准备 `/root/autodl-tmp/tqdata_2015`，或用 `--reuse-prepared /已有工作目录` 提供这三项完整缓存。真实月份行情、官方映射与时钟按固定清单核对。
- 入口优先复用固定的 PyTorch 2.8.0/cu128 环境，缺少时调用本版安装脚本。系统 Python 3 先启动计时器，因此装环境、制备数据、预检、训练、评测、导出、进程内恢复都占同一笔时间。显存分配器最多使用 84 GiB，另受可见物理显存 90% 约束。设备与速度以实例实测为准。[NVIDIA RTX PRO 6000 规格](https://www.nvidia.com/en-us/products/workstations/professional-desktop-gpus/rtx-pro-6000-family/)
- 想先只测速度时可把 `run --confirm-if-qualified` 换成 `preflight`。预检会锁步数；之后用同一命令 `run` 继续，等候、关机和重启时间也计入原来的截止时刻。每 256 步保存可续跑断点。按 Ctrl+C 退出看日志的 `tail`，后台工作继续。

## 24 小时能训多少

先实测每微批 16、8、4、2、1 个窗对。每档做两步预热（含梯度核对）和四次完整逻辑更新计时，选能通过检查且第 90 百分位更新耗时最短的档。再用选中的微批重放两次更新后的优化器、单状态和 512 根报价。丢弃预检权重。以 P90 加 20% 余量，单列断点写盘与哈希耗时、训练期拟合检查，并为评测和打包预留三小时。依次检查 **32,768、24,576、16,384、12,288、8,192 步／种子**，选剩余时间容得下的最大档；选档只读工程计时。写入 `plan.json` 后固定两种子的步数、微批和学习率终点。

例如，仅假设前置环节已用 15 分钟、一次断点写入与核验为 6 秒。若完整更新 P90 是 1.0、1.5、2.0、3.0 秒，分别选 24,576、16,384、12,288、8,192 步／种子。实际数字由日志中的 `Locked both seeds` 给出。最小双种子档也放不下时，在正式训练前给出时间预算报告。若运行中降速，训练在断点边界检查收尾时间。截止前五分钟开始终止，最晚对本次进程组发出强制退出。工作目录保留所有已完成的断点和验收阶段。脚本结束后，AutoDL 实例的关机和平台计费仍由实例持有人管理。

## 跑完看什么

- **先看开发包。** `download/development-review.tar.gz` 和同名 `.json` 回执。含两个种子的原价、还原价、全窗与距今 200 根附近的图、按周期／距离的收益和误报、固定数学压缩与错配状态。先看 `decision.json` 中的 `primary_one_minute_65_to_256`。真实价格与同位峰谷都通过才记为主问题通过，影线单列。
- **若触发独立确认。** `download/final-review.tar.gz` 及其回执。只打开共同入围的 1 或 5 分钟、距离和能力。开发结果与独立结果分别记录。
- **若因时间停止。** 取 `download/time-budget-stop.json`、`plan.json`（若已生成）和日志结尾。停止记录列出最后断点及已完成的开发或确认文件。缺少完整科学阶段时记为未完成。
- **保留资产。** `download/seed-42.tar.gz`、`download/seed-43.tar.gz` 及各自回执包含模型、AdamW、运行计划、代码、环境和价格重放样例。程序核验独立进程恢复，再发布压缩包。另存到实例外并核对 SHA 才完成离机备份。

实际使用由 `src.inference.encode_prices` 从同一合约、同一周期的 512 根已收盘四价及有效分钟时间生成单状态。用 `decode_quotes` 加一个窗首开盘恢复报价单位。第 513 根到来时独立编码第 2～513 根。[网络](src/model.py) · [价格输入与坐标](src/prices.py) · [封存面板](configs/panels.json)
