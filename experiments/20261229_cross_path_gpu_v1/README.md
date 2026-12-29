# 用一段行情提问，直接比较两份历史向量

第 181 步。给出一段真实行情，两个候选前后两段的涨跌方向分别相同。只看候选已经保存的一份向量，能否判断谁与例子更像，尤其是高点和低点的先后次序？以先后题为主，保留形状对照。只做机制研究。

## 复用哪些能力

使用服务器上两份旧的完整归档 `ordered-v2-873-A.tar.gz` 和 `ordered-v2-874-A.tar.gz` 以及各自同名追加 `.json` 的回执。程序会在新目录恢复各自第 17,661 步的价格模型、训练前的写入矩阵、旧 384 步写入对照和原行情。无需另传行情、拟合读取网络或找回旧代码目录。旧权重和工作目录只读。

每个种子的 43,361,380 个价格参数全部冻结。原网络保留时间和价格旋转、路径注意力、有序折叠、展开和解码。每个新任务组都载入同种子原始固定写入的两层参数，清空优化器，更新 33,513,484 个参数。旧 384 步的写入只作历史参照。下图省略批量维。

```text
同周期有效四价 [512,4]
        ↓ 首开价相对对数，按本窗振幅和开盘跳动定尺度
原价格网络 [512,512] → 正交折叠 → 内容 [4093]
        ↓ 仅用早期训练窗口固定均值与整体均方根
两次正交混合和可逆非线性 → 新内容 [4093]
        ↓
一份 FP32 [4096] = 长度、首开价、尺度、新内容
  ├─ 恢复价格    逆写入 → 原解码器 → [512,4]
  └─ 比较候选    只取新内容，与例子的提问方向做点积
```

要问“前后两段的高低点顺序关系像不像”，需要例子的原行情。程序只在例子上改变前段、后段或两段，用同一网络编码。原例子与三个变化的向量合出一个提问方向。任何候选只编码一次，所有问题共用，不看它的原图或逐根还原值。固定解码器仍负责价格。两份存量向量直接做余弦另列对照。详见[数学、对照与停止条件](DECISION.md)。

## 用户操作

离线包使用已推送提交和固定报价档表。上传到 AutoDL 的 `/root/autodl-tmp`，核对交付记录中的压缩包 SHA256。下列首次解包命令拒绝覆盖已有代码。重复启动直接进解压目录。

```bash
(
  set -eu
  cd /root/autodl-tmp
  mkdir -p babel-cross-path-code
  tar -xzkf babel-cross-path-v1.tar.gz -C babel-cross-path-code
  cd babel-cross-path-code/20261229_cross_path_gpu_v1
  bash scripts/session.sh verify
)
```

无卡模式可以核对。默认父目录 `/root/autodl-tmp/babel-ordered-context-v2`，读取其 `download`。输出固定到新目录 `/root/autodl-tmp/babel-cross-path-v1`。如更改路径，在各阶段一致设置 `BABEL_PARENT` 和 `BABEL_WORK`。首次核对复制约 4 GiB，预检要求复制后另有 16 GiB 空间，建议开始前留 25 GiB。离线包不含真实模型、训练数据或 Python 运行库。

沿用 CUDA 12.8 版 PyTorch 2.8.0、NumPy 2.3.3 和原 Python 环境。需要时用 `BABEL_PYTHON` 指定解释器。默认优先找到的旧实验虚拟环境只提供解释器。建议原 96G 卡或先用 32G 卡预检，进程要求开始时至少 22 GiB 空闲，分配上限为总量的 90% 和 64 GiB 二者较小值。显存与时间看预检，无硬时限。

```bash
cd /root/autodl-tmp/babel-cross-path-code/20261229_cross_path_gpu_v1 &&
bash scripts/session.sh preflight
```

两份模型都要通过重放、训练期价格保护、试更新、保存和新进程恢复。检查 `Preflight passed`、总估时与峰值。开发集只核对地址与题量。预检不会转入正式运行。确认费用后另行启动。

```bash
cd /root/autodl-tmp/babel-cross-path-code/20261229_cross_path_gpu_v1 &&
bash scripts/session.sh run
```

进程有互斥锁，日志路径启动时打印。Ctrl+C 退出跟踪。机房中断后同台环境重跑 run，重新核验并生成内存中的提问样本，按最新完整轮重放，每轮 125 步，最多重算一个未落盘轮。归档成功的种子跳过。代码、卡型、运行版本、父包或计划变化会被拒绝。失败保留已有断点与日志，切勿删除原目录或把部分结果当最终结果。

## 拿回什么

只有 `complete.json` 和对应 SHA256 一致才算完整。先取输出目录 `download/cross-path-v1-review.tar.gz` 与对应 `.json`。每个种子有 `support.json`、`extra.json` 及逐题分差与标签 NPZ、`price.json`、`signals.json`、各组 `curve.csv` 和训练记录。曲线列 common_loss 为统一的正确提问损失，own_loss 为该组自己的训练目标。每步 history 依次为学习率、总损失、三跨度各形状与先后两项、矩阵与偏置的梯度范数、两者实际位移。

完整包 `cross-path-v1-873-A.tar.gz` 和 `cross-path-v1-874-A.tar.gz` 及回执另行离机备份。含代码、原价格包和四个训练末步含 Adam 的断点。原始行情、旧写入对照仍按父包哈希引用，需保留原归档。小包和 Git 无法替代权重。

## 复用接口

从完整包校验并解压后，在其 code 目录按原环境运行，使用 `src/use.py`。restore_export 接收解压根路径、873-A 或 874-A 和 CUDA 设备，返回价格模型及本轮正确配对组参数。remember 生成固定 4096 维记录，recover 只从记录恢复价格。ask 接受一个原始四价例子、回看根数和 order 或 bow，compare 比较该方向与已存候选。同一次比较使用同一份写入模型。分数只表示在同一问题下的排序。
