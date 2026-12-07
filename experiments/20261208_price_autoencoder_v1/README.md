# 从一个 768 维状态重画同周期 512 根 K 线

这轮检验一个可复用的历史状态能保留多少价格细节。16 层因果编码器和 16 层位置解码器一起从零训练。训练数据来自已收盘的真实月份合约。开高低收是监督来源。训练与使用共用同一个解码器。两个独立种子各 8,192 步，只有最后一步进入开发评测。[开分前的决定](DECISION.md) · [模型](src/model.py) · [三组损失](src/loss.py)

## AutoDL 单卡启动

在带 32G 显存的支持 BF16 的 NVIDIA 实例上执行以下命令。已有仓库位于数据盘。拉取成功才会启动。脚本自动找已装好的 PyTorch 2.8.0/cu128、NumPy 2.3.3 和 PyArrow 26.0.1。首次使用、缺少匹配环境时，会用 PyTorch 官方 CUDA 源与清华 PyPI 镜像安装本实验环境。

```bash
cd /root/autodl-tmp/obson && git pull --ff-only origin codex/babel-next && (
  EXP=experiments/20261208_price_autoencoder_v1
  nohup bash "$EXP/scripts/autodl.sh" run \
    > /root/autodl-tmp/babel-price-autoencoder-v1.log 2>&1 < /dev/null &
  echo "训练 PID=$!"
) && tail -f /root/autodl-tmp/babel-price-autoencoder-v1.log
```

默认工作目录和结果都在 `/root/autodl-tmp/babel-price-autoencoder-v1`。优先复用该目录或同盘 `babel-single-period-v3`、`babel-single-period-v2` 的已核行情缓存，只取行情与资格清单并核对 SHA。缺缓存时从 `/root/autodl-tmp/tqdata_2015` 按封存的原始文件清单重建。已有缓存后建议再留 12 GiB，重新制备缓存另留约 3 GiB；首次安装独立环境还要为依赖留空间。自定义原数据路径用 `BABEL_DATA_ROOT`。自定义输出用 `--work /绝对路径`。复用自定义缓存可加 `--reuse-prepared /已有工作目录`。

程序先测两次完整优化器更新，检查三组损失到状态的梯度、保存后恢复优化器、状态和 512 根报价。日志给出本卡实测显存和两种子的更新耗时估计，另计评测和打包。自动尝试每个微批 8、4、2、1 个窗对，逻辑批量始终为 16 对。每 256 步保存模型和 AdamW 动量并核对样本链。中断后执行同一启动命令即可从已完成的断点续跑。仅需跑预检时，把 `run` 改为 `preflight`。关闭 `tail` 后后台作业继续。发生异常或收到正常终止信号时，`download/interrupted-*/` 会记录失败位置，有断点时用同盘硬链接保全权重。

## 跑完取哪些文件

- 审阅用 `download/development-review.tar.gz` 和同名 `.json`。包内有双种子决定、分周期／距离／品种指标、固定训练窗监测、开发窗原始价和逐根还原价、固定样本与最大误差样本的叠图。
- 可恢复资产是 `download/seed-42.tar.gz`、`download/seed-43.tar.gz` 及各自 `.json`。分别含冻结源码、权重、AdamW 状态、实测预检及重放样本。程序在独立进程重放后发布。离开实例前另存完整包并在目标机器核对 SHA。大包无需一起发来判读。
- `download/development-decision.json` 列出两种子共同通过的周期、距离、能力与可确认范围。仅有合格范围时，可在同一目录显式运行 `bash "$EXP/scripts/autodl.sh" confirm`。最终留出只评事前入选的格子，产出 `download/final-review.tar.gz`。恢复命令与两种子报表均可重复执行。

## 怎样在手里使用这个状态

先用 `src/inference.py` 中的 `load_checkpoint` 载入本发布的末步权重。`encode_prices` 接收一批已核合约与日历的同周期满窗，四价顺序为开、高、低、收，形状为 `[B,512,4]`，另给北京时间分钟索引和每窗原生栏长以算休市间隔。返回 `[B,768]`。输出相对形态时直接调用 `net.decode(z)`；恢复报价单位时调用 `decode_quotes(net,z,first_open)`，返回 `[B,512,4]`。窗首开盘在编码器与解码器外保存。第 513 根来到时，独立编码第 2～513 根。

数据、模型、应用与约束的整条路线见[项目路线图](../../docs/babel/BABEL_ROADMAP.md#current-encoder)。确定性输入反算与同容量数学压缩的实测结果见[制备核对](reports/prescore/input-inverse.json)。科学结论须等两个种子的真实输出。
