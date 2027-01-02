# Babel｜从 K 线出发，研究时间序列的高维表征

[巴别塔与谜底](BABEL_VISION.md) · [项目愿景](谜底.md) · [当前 K 线研究](#segment-action-251) · [路径与投影的数学推演](KLINE_PATH_PROJECTION.md)

长期目标是研究不同时间序列能否共享表示经历、组合片段和读取结构的方法。**当前只研究 OHLC 时间序列。** 跨领域应用保留为远期愿景。项目名 Babel 取自巴别塔，寄托着从不同表达中探寻共同规律的愿望。

<a name="project-requirements"></a>

## 我们最终要拿到什么

[关系学习原则](BABEL_EXPERIMENT_WORKFLOW.md#relation-evidence) · [片段与背景配对](#fragment-assignment) · [一次转折与反复](#shared-state) · [公式复现与自主学习](#shared-order-bits) · [同一份记忆的两种用途](#chart-clock) · [连续动作和时间顺序](#ordered-moves) · [一根价格在全段中的作用](#anchor-role) · [先看整体再选历史](#history-zoom) · [现价与历史的关系](#close-context) · [无卡回传核验](#position-saved) · [不同图之间的关系迁移](#independent-recurrence) · [同一份记忆的有限读取](#progressive-record) · [骨架与细节](#predictive-skeleton) · [一份记录与两种提问](#shared-shape) · [逐根与片段交换](#dual-recall) · [多尺度编码与逐级还原](#scale-memory) · [逐级恢复](#nested-ohlc) · [四处变化和共同关系](#joint-edits) · [同形不同过程](#hidden-path) · [注意力与相似性](#view-gates) · [四段配对核验](#position-contrast) · [同图换问题](#single-record-questions) · [跨周期和单条记忆](#clock-binding) · [单条替换的机会](#single-witness) · [共同复述](#collective-recall) · [固定引用次数的核对](#query-exchange) · [自动偏好的捷径](#pair-transfer) · [跨行情关系监督](#interval-votes) · [五组检索复核](#gallery-expanded) · [大库冻结验证](#gallery-gpu) · [历史检索](#history-search) · [检索奖励](#reward-information) · [直接检索](#direct-neighbors) · [按问题比较](#question-condition) · [重访先后](#visit-order) · [跨阶段观察](#level-crossing) · [重返与盲审](#revisit-transfer) · [背景与配对](#context-rotation) · [历史与成交](#activity-context) · [标注与组合反例](#unseen-binding) · [看图预标注](#chart-annotation) · [前后文反证](#context-binding) · [时间配对筛查](#shared-clock) · [复杂震荡](#recurrence) · [历史补段筛查](#history-completion) · [冻结验证结论](#geometry-transfer-review) · [抽象、组合与量仓复用](#transfer-tests) · [三份权重联合冻结验证](#geometry-transfer-gpu) · [价格自身能解释多少](#geometry-transfer) · [此前三份原模型诊断](#latent-gpu) · [价格与潜空间干预](#latent-intervention) · [去趋势后的无读头检验](#conditional-geometry) · [冻结定位训练奖励](#supervision-gap) · [直接余弦的边界](#single-record-screen) · [一个向量回答不同长度](#span-compatibility) · [去掉趋势捷径与预测核算](#order-identification) · [跨行情直接比较上机方案](#cross-path-gpu) · [不用额外网络比较不同历史](#cross-path) · [直接比较与同源局限](#native-geometry) · [双条件读取结果](#boundary-read-review) · [冻结向量的双条件读取](#boundary-read-gpu) · [前收参照与读取预算](#adjacent-reader-budget) · [历史关系验证结果](#ordered-context-review) · [两档写入训练与迁移](#ordered-context-v2) · [更新预算审计](#ordered-budget-audit) · [冻结价格后学习写入](#ordered-context-gpu) · [按范围读行情关系](#ordered-context) · [单份行情向量的价格与关系](#joint-price-context) · [过程与价区写入](#path-context) · [七层开发结论](#prediction-fixed-budget) · [同预算对照](#matched-explanation) · [扩大读头训练集](#prediction-curves) · [原七层验证](#seven-layer-gpu) · [开机前审查](#blind-audit) · [同窗四项验证](#joint-transfer-gpu) · [前版冻结读取验证](#address-transfer-gpu) · [按位置读出历史](#address-transfer) · [冻结三路诊断](#frozen-price-diagnosis) · [写入初值故障回放](#write-start-stability) · [写入初值正式对照](#write-start-gpu) · [写入初始化与顺序](#write-start-training) · [逐价与关系训练](#price-interaction-training) · [保存前回看](#memory-return-query) · [整窗联合写入](#joint-window-write) · [已暂停的分区训练](#general-training) · [此前的分区架构](#general-architecture) · [此前价格汇总与逐根回看](#reciprocal-attention) · [此前凭印象选择细节](#shared-query) · [此前第一眼与高低点位置](#first-read) · [此前记住价格与使用背景](#protected-context) · [此前背景补价与反常细节](#context-update) · [此前第一印象与回看修正](#impression-revision) · [此前按关注顺序记住波动](#ordered-attention) · [此前印象与实际观察](#expectation-observation) · [此前逐价与价格组合](#joint-price-information) · [此前背景写入和选边判断](#context-read-value) · [此前印象和主动回看](#impression-access) · [此前价格误差与历史选择](#landmark-price) · [此前保存前写入有方向的历史区间](#path-write-transfer) · [此前条件路径与两轴旋转](#conditional-path) · [此前镜像与滑窗定位](#mirror-roll) · [此前价格尺度与按内容找历史](#price-scale-context) · [此前长窗写入与影线分辨率](#candle-resolution) · [此前长窗结果](#price-geometry-review) · [此前发布方案](#price-geometry-gpu) · [此前长窗验证资格](#long-window-readiness) · [此前先后与解码定位](#order-resolution) · [此前区间梯度对照](#interval-gradient) · [此前多跨度价格问题](#multiscale-price-questions) · [此前末根回看与历史写入](#attention-write) · [此前收盘向量复审](#window-contract) · [此前价格与顺序复核](#ordered-price) · [此前跨距离复核](#order-transfer) · [此前历史关系复核](#context-detail) · [此前 4096 维架构复核](#intrinsic-length) · [此前逐价与长度复核](#price-state-evidence) · [此前损失复核](#prefix-loss-audit) · [暂停的逐根读价 GPU 诊断](#prefix-price-gpu) · [上轮梯度与转折结论](#price-gradient-review) · [前次训练核对](#price-training-checks) · [架构与原训练设计](#price-first-design) · [架构原推导](#independent-price-geometry) · [前稿有限层可逆注意力](#finite-attention) · [前稿连续可逆更新](#unified-geometry) · [前稿时间读写](#tied-time-readout) · [前稿路径写入](#path-conditioned-write) · [前稿矩阵写入](#distributed-state) · [前稿可逆边界](#minimal-reversibility) · [前稿固定单行](#fixed-state) · [前稿并行读回](#parallel-memory) · [前稿交叉写入](#context-memory) · [前稿起点与路径](#prefix-architecture) · [上轮分级读价](#nested-price) · [上轮联合读价](#joint-price) · [上轮路径检验](#affine-path) · [上轮地址复核](#history-address) · [上轮价格写入](#observed-recall) · [上轮读价定位](#length-readback) · [注意力能否切换历史](#path-memory) · [有限读价](#progressive-recall) · [分组和历史背景](#order-geometry) · [逐时点还原](#prefix-price-update) · [以往证据](#prefix-evidence) · [逐级展开与误差定位](#prefix-transformer-screen) · [前次参数估算](#direct-decoder-budget) · [容量与算术对照](#price-first-512) · [主动回看开发结论](#active-history-result) · [原协议](#active-history-gpu) · [关键历史的定位与回看](#selective-history) · [四组开发结论](#price-relation-result) · [150 分钟预检](#budget-150) · [正式预检前复查](#fixed-preflight-review) · [人工行情调权对照](#dynamic-balance) · [预检校准与四组实验](#price-relation-calibrated) · [学习曲线](#price-relation-curves) · [首版反例](#price-relation-gpu) · [可逆价格与行情关系](#price-relation) · [滑窗差值和背景](#sliding-innovation) · [价格与语义](#price-emergence) · [价格精度约束](#precision-contract) · [单向量与相似度](#single-vector-geometry) · [逐根与整窗](#stable-patch-context) · [时间与价格](#time-price-research) · [暂停的四组对照](#clock-gpu) · [上机依据](#disjoint-clock) · [上次机制复核](#capacity-readout) · [变长研究](#growing-history) · [前次跨窗检查](#boundary-audit) · [回看与联合振幅](#causal-revisit) · [前次跨合约研究](#market-process) · [此前逐根可逆方案](#reversible-sequence) · [已暂停的三组实验](#path-supervision-gpu) · [逐根注意力与分块影响](#temporal-attention) · [可逆向量和按示例查询](#reversible-views) · [完整相对价与单向量](#relative-embedding) · [旧小模型如何评测](#small-reader-eval) · [旧版 GPU 入口](#example-readout-gpu) · [上机依据](#price-evidence) · [冻结诊断结案](#frozen-order-gpu) · [诊断依据](#asof) · [上一批示例检索](#interval-search) · [上轮开发结论](#reference-review) · [已执行的 GPU 方案](#reference-gpu) · [上机依据](#stable-content) · [上轮路径与末端结论](#path-reading) · [上次合成检查结果](#cross-fit-result) · [本轮原提案](#cross-fit-plan) · [此前互补观察提案](#disjoint-proposal) · [上轮结论](#position-review) · [该轮方案](#position-memory) · [上机依据](#conditional-capacity) · [上轮条件检索](#conditional-memory-audit) · [上轮训练结果](#consensus-review) · [已执行方案](#price-consensus) · [已封存的上轮结果](#single-row-review) · [同题复核](#same-window-review) · [开训判断](#pre-gpu-review) · [分支复核](#route-review) · [换题与定位验证](#conditional-result) · [原始检索验证](#disjoint-result) · [时间分组验证](#anchored-result) · [容量分配](#residual-result) · [冻结诊断](#frozen-address-result) · [压缩验证](#basis-result) · [滑窗验证](#sliding-result) · [有序记忆验证](#cpu-interval-result) · [上一轮训练方案](#event-memory) · [单行能记住什么](#interval-geometry) · [怎样减少人工定义](#low-prior-research) · [上一版有序汇总](#ordered-geometry) · [为何换题](#geometry-and-order) · [此前专家对照](#queryable-memory) · [此前报告](K线行情记忆与语义向量技术报告_时间对齐与专家对照.pdf) · [可编辑 Word](K线行情记忆与语义向量技术报告_时间对齐与专家对照.docx) · [12 月 12 日提案](#structure-proposal) · [已完成实验](#single-period-sequence) · [开发结果](#current-evidence) · [早期提案与复算](#representation-design)

**每当一根 K 线收盘，用当时已经发生的行情生成一个可保存、可比较、可复用的向量。** 这个向量叫 K 线 embedding。希望固定同一套编码器，既能从向量中读出行情怎样走到这里，也能换一个用途，判断当前处在怎样的行情中。模型在定好的保存和读取方式下学习如何表达行情。每轮都要说明哪些含义由设计者指定。

看两段简化的收盘序列。甲是 `100 → 96 → 104 → 101`，乙是 `100 → 104 → 96 → 101`。两段的起点、终点、最高和最低收盘价都一样。甲最后从高处回落，乙最后从低处反弹。**能记住高低点出现的先后，是历史记忆。能据此区分回落和反弹，是当前描述。** 这两件事都可以在收盘当下核对，无须知道下一根怎么走。

回看原行情就能算出这道例题的答案。向量的价值要看换到新行情、提出训练时没有教过的问题后，能否继续利用同一份状态。还要和直接读取原行情、使用简单统计量的办法比较，说明压缩节省了什么，又丢掉了什么。

| 优先级 | 希望拿它做什么 | 怎样才算有证据 |
|---|---|---|
| 核心目标一 · 历史记忆（N01–N04） | 按原顺序找回走势和逐根细节，知道哪里跳空、哪里转折、离现在多远 | 同一段真实行情逐根对照，整段看走势，局部看四价、实体、影线、峰谷位置与误报。明确哪些周期、哪些距离可靠，允许有损 |
| 核心目标二 · 当前描述与复用（N05） | 识别趋势、震荡、波动和回撤，检索相似历史，解释技术形态 | 固定编码器，用新行情逐项核对。相似片段要说明像在哪里，避开相邻窗口大量重叠造成的假象。头肩顶、缠论等要写明规则版本、关键 K 线、首次可确认时刻和反例 |
| 条件用途 · 概率预测（N06） | 将状态与当时已可得的舆情、市场等信息结合，估计未来的可能路径 | 单独验证未来分布与增益。当前编码器不接收未来标签，基础状态的交付不取决于预测或交易收益 |

**保留已验证的价格记忆，按具体用途选择读取方式，检查同一份向量能否帮助判断眼前行情。现有历史记忆与部分过程描述的证据仍限定在开发集。** 即使还原图很像，也需要另行证明同一个向量适合描述与检索。反过来，画平只能说明这套编码、解码与训练方法没有把细节还原出来。要定位问题，须在同一段行情、同一个转折上区分输入、压缩和读出各自的影响。

<a name="segment-action-251"></a>

## 当前｜第 251 步，同一记录怎样合并和读取区间

[数学和结构](KLINE_SEGMENT_ACTION_251.md) · [结论](../../experiments/20270102_segment_action_v1/reports/20270102_action/review.md) · [逐项数字](../../experiments/20270102_segment_action_v1/reports/20270102_action/tables.md) · [事前协议](../../experiments/20270102_segment_action_v1/README.md)

**第 251 步，两个边界能读出片段偏向，但加入价格间交互在 65,106 段里只改变 7 次读数符号。加法摘要的顺序上限已证明。让前段改变后段写入方向，在同宽下分开了三对人工反例。** 保留原逐价模型、时间价格旋转、路径注意力与固定时间对照。关闭本次加法摘要的训练配方。只考虑价格自监督能否在同等访问量下选出有用的历史作用。暂不安排 GPU。

真实训练区只做价格算术。少读的全面优势、额外交互及全体精度均未达线。新的旋转只做了数学核验。原模型不变。

<a name="paired-observation-250"></a>

## 第 250 步，同一个方向能否保留价格和关系

[数学和结构](KLINE_PAIRED_OBSERVATION_250.md) · [结论](../../experiments/20270102_paired_observation_v1/reports/20270102_pair/review.md) · [逐项数字](../../experiments/20270102_paired_observation_v1/reports/20270102_pair/tables.md) · [事前协议](../../experiments/20270102_paired_observation_v1/README.md)

**第 250 步，同一记录的一个方向可以同时承担跨段关系和必要的价格信息，已有构造证明。人工自监督可识别关系。真实历史两观察能配对，但固定累计几何已达到该类原始一致分样本上界的 99% 以上。** 保留原逐价模型、价格方向互换证明和固定几何对照。关闭本轮两次观察一致及扣除局部匹配的训练方案。下一步只考虑相同读取预算下单份记录能否复用到多项未教问题。不安排 GPU。

同宽旋转的人工学习、完整互换的数学证明和训练区价格统计分开记账。尚未在原模型上实现。99% 是固定公式所得一致分相对于样本内同类最优值的比例，不是准确率。

<a name="inverse-assignment-249"></a>

## 第 249 步，看完能否识别关系，与提前能否猜到要分开

[数学和结构](KLINE_INVERSE_ASSIGNMENT_249.md) · [结论](../../experiments/20270102_inverse_assignment_v1/reports/20270102_inverse/review.md) · [逐项数字](../../experiments/20270102_inverse_assignment_v1/reports/20270102_inverse/tables.md) · [事前协议](../../experiments/20270102_inverse_assignment_v1/README.md)

**第 249 步，五分钟粗图与接缝相同后，简单活跃程度在原组后期和另一组分别配对命中 59.57% 与 61.26%，随机为 50%。多根顺序没有稳定增益。十五分钟另一组只有 74 对，覆盖不足。** 保留单份逐价记录与原解码器。结束用前后互猜决定结构学习的做法。下一步只核对同一段已发生行情的两份观察能否共同辨认跨段关系，同时排除活跃程度、同价复制和固定非线性。不启动 GPU。

本轮只复算同合约训练区价格，没有运行原权重。两段完全独立，仍能在读完后辨认顺序是否重复。相应的自监督原理和只乘活跃程度就能通过的反例，见数学推导第六节。

<a name="inverse-path-248"></a>

## 第 248 步，从价格反推状态，先排除简单拼接

[数学和结构](KLINE_INVERSE_PATH_248.md) · [结论](../../experiments/20270102_joint_path_v2/reports/20270102_path/review.md) · [逐项数字](../../experiments/20270102_joint_path_v2/reports/20270102_path/tables.md) · [事前协议](../../experiments/20270102_joint_path_v2/README.md)

**第 248 步，人工反例中交叉相加排除了简单拼接，保留三段共同作用。真实两档两板均未通过，完整方向表比加法胜算对照每条多花 0.014 至 0.032 比特。** 结束两侧方向填空，保留原逐价模型与拼接检验。只研究粗图尚未确定的细节能否由历史给出更好的概率，先排除聚合恒等式。不安排 GPU。

首版在评分前拦住跨休市的同母窗配对，独立版本只修复时间资格。原模型没有重跑。粗细记录强行对齐可能惩罚真实细节，见数学反例。

<a name="order-residual-247"></a>

## 第 247 步，逐对检查价位会漏掉哪些整体规律

[数学和结构](KLINE_ORDER_RESIDUAL_247.md) · [结论](../../experiments/20270102_order_residual_v2/reports/20270102_order/review.md) · [逐项数字](../../experiments/20270102_order_residual_v2/reports/20270102_order/tables.md) · [事前协议](../../experiments/20270102_order_residual_v2/README.md)

**第 247 步，遮住四根时，两侧单独线索相加能帮助辨认次序，去掉首尾后证据不稳。额外联合项在原品种后期和另八品种均增加误差。三段反例证明，逐对核对价格也会遗漏共同规律。** 保留原逐价模型及人工乘性写入证据。关闭两侧方向解释中间逐对高低的目标。先查整段联合分布能否排除简单拼接、边界与波动解释，不安排 GPU。

首版因八根的三个早期背景为空停止。后期两板同样没有请求这些背景。独立修复只重新编号，八根作补充。原模型未执行，三段乘性调幅仅为可复核的数学构造。

<a name="joint-write-246"></a>

## 第 246 步，两段历史共同产生的影响有没有进入向量

[数学和结构](KLINE_ATTENTION_INTERACTION_246.md) · [结论](../../experiments/20270102_joint_write_v1/reports/20270102_joint/review.md) · [逐项数字](../../experiments/20270102_joint_write_v1/reports/20270102_joint/tables.md) · [事前协议](../../experiments/20270102_joint_write_v1/README.md)

**第 246 步，人工市场中乘法写入让同一记录能盲读四价并直接比较两段交互。原位置两种子均 1024 组全对，换位后未迁移。真实价格频数不支持该题。** 保留已有逐价架构和四组合检验，保留乘法写入的可行性证据。关闭固定位置和用两段峰谷回推同向的配方。先核对扣除单段及共同背景后是否还有可重复的价格信息，不上 GPU。

仅合成 16 根、64 维。自监督代价来自两条记录的直接内积，迁移比较用原向量余弦，价格由可逆结构保证。真实训练区只做独立算术。原 4096 维模型没有改动或重跑。

<a name="attention-law"></a>

## 第 245 步，学到的历史关系能省多少信息

[数学和结构](KLINE_ATTENTION_LAW.md) · [结论](../../experiments/20270102_attention_law_v1/reports/20270102_synthetic/review.md) · [逐项数字](../../experiments/20270102_attention_law_v1/reports/20270102_synthetic/tables.md) · [事前协议](../../experiments/20270102_attention_law_v1/README.md)

**第 245 步，合成注意力只从逐价记录代价找回两套未知配对，每窗净省 0.63 至 0.88 字节。镜像组离已知规则仍有差距。真实训练区的固定反向借用未过。** 保留逐价模型与因果重放。停止单根形状计数和硬套反向关系。先区分有序历史的交互与整窗共同偏向，不安排 GPU。

末步整数表和逐窗记录分别计费。合成 512 根四价无损由编码保证。真实分钟行情只比较一种条件位的历史频数，未运行真实模型。原 4096 维逐价能力按旧证据保留。

<a name="shared-law"></a>

## 第 244 步，基点能够解释多少未见价格

[数学和结构](KLINE_SHARED_LAW.md) · [结论](../../experiments/20270102_shared_law_v1/reports/20270102_arithmetic/review.md) · [逐项数字](../../experiments/20270102_shared_law_v1/reports/20270102_arithmetic/tables.md) · [事前协议](../../experiments/20270102_shared_law_v1/README.md)

**第 244 步，两个合成系统可从前八根识别等价的演化坐标。真实 54,381 个连续片段中，至少 45,023 段超过这类 12 维仿射系统的逐价精度上限。两个早期片段的方向合读未通过。** 保留原逐价模型和盲还原核对。停止本次方向合读，不单独奖励交互差。先查同一经历从不同入口能否恢复共同事实，同时保留新出现的变化。不开 GPU。

真实片段是训练区内连续 64 分钟。下界只约束给定观察坐标和没有额外输入的仿射转移，要求每根四价都在 0.5 对数基点内。未执行真实神经网络，不能据此决定 Transformer 宽度。

<a name="seed-dynamics"></a>

## 第 243 步，一个初态展开 512 根，历史能少写多少数字

[数学和反例](KLINE_SEED_DYNAMICS.md) · [结论](../../experiments/20270102_seed_dynamics_v1/reports/20270102_arithmetic/review.md) · [逐项数字](../../experiments/20270102_seed_dynamics_v1/reports/20270102_arithmetic/tables.md) · [事前协议](../../experiments/20270102_seed_dynamics_v1/README.md)

**第 243 步，九种规则均从单份变长记录恢复了 12,060 窗四价。历史幅度有助于缩短记录，额外两个位置按序合读未胜过合并次序。** 保留原逐价模型和初态展开的研究方向。两种间距的有序查表到此结束。下一步先区分两个片段的独立、重复与共同贡献。不开 GPU。

训练区整数编解码核对，开头已携带未展开的细节。没有调用真实权重。公共表由各窗共用，若候选单独支付整张表，两个面板各自的预定增量比较均未回本。

<a name="history-signal"></a>

## 第 242 步，旧行情给出的调整方向能否迁移

[数学和反例](KLINE_HISTORY_SIGNAL.md) · [结论](../../experiments/20270101_history_signal_v1/reports/20270102_arithmetic/review.md) · [逐项数字](../../experiments/20270101_history_signal_v1/reports/20270102_arithmetic/tables.md) · [事前协议](../../experiments/20270101_history_signal_v1/README.md)

**第 242 步，整段关系方向在原品种后期通过两种控制，另八品种未过。八根和相邻顺序的专门方向均未稳定复现。** 保留原逐价模型与整段价格对照，停止把本项固定参照分数直接作为通用自监督目标。先区分两段交互本来可计算和训练使它更容易直接读取。不开 GPU。

本次沿用训练区，检查原始价格向量上数学目标的一阶变化。未调用真实模型，区间允许正负时不判无信息。

<a name="observable-state"></a>

## 第 241 步，从 OHLC 能反推多少状态和演化规律

[巴别塔与谜底](BABEL_VISION.md) · [可观测性、架构与自监督原理](KLINE_OBSERVABILITY.md) · [结论](../../experiments/20270101_ohlc_observability_v1/reports/20270101_arithmetic/review.md) · [逐项核对](../../experiments/20270101_ohlc_observability_v1/reports/20270101_arithmetic/tables.md) · [事前协议](../../experiments/20270101_ohlc_observability_v1/README.md)

**第 241 步，给足每分钟开收和全部滚动五分钟图，4083389 个分钟位置中 19.40% 的高低两价都可唯一确定。回到同价的配对可能制造历史关联。** 保留原逐价编码解码，停止把同价配对直接作为关系监督。先核对不按价格选时点、扣除简单解释后能否跨环境复现。没有真实训练或 GPU 入口。

这个比例限于原训练区的粗图反推，和用原模型读回看过的价格属于两个问题。即使每步独立，只抽取回到同价的片段也能出现前后联系。架构和自监督部分只完成数学推演，未运行真实模型。

<a name="price-route"></a>

## 第 240 步，从时间聚合留下的观察回看市场过程

[项目思想理解稿](KLINE_OBSERVATION.md) · [局部数学推导](KLINE_PRICE_ROUTE.md) · [结论](../../experiments/20270101_price_route_v1/reports/20270101_arithmetic/review.md) · [全部价格对照](../../experiments/20270101_price_route_v1/reports/20270101_arithmetic/tables.md) · [冻结规则](../../experiments/20270101_price_route_v1/README.md)

**第 240 步，将 OHLC 视为市场过程经时间聚合留下的一层表征。局部核对 12060 窗，连续回看过早汇总会混淆价区。开收分区无法同时胜过三等分的地址与状态读取。** 保留同价回看算术作为局部反例，结束分区替代方案。保留现有逐价架构，先厘清哪些过程差异可由观察支持。未新增语义标签、训练或 GPU 任务。

改变时间粒度可以得到同一段经历的不同观察。共同事实应相容，细图独有的信息仍要保留。理解稿供讨论，不把某一种观测等同于真实买卖意图。没有调用真实模型或打开独立留出。

<a name="history-budget"></a>

## 第 239 步，历史能否补准价格、选对优先展开的位置

[数学推导](KLINE_HISTORY_BUDGET.md) · [结论](../../experiments/20270101_history_budget_v1/reports/20270101_screen/review.md) · [全部价格对照](../../experiments/20270101_history_budget_v1/reports/20270101_screen/tables.md) · [冻结规则](../../experiments/20270101_history_budget_v1/README.md)

**第 239 步，原训练区 12060 窗。前八段振幅、缺口与当前形状的组合让盲补逐价平方误差减少 1.78% 至 3.20%。额外有序配对在补价和选择先读哪里两问各为 0/4。** 保留尺度与缺口组作补价对照，停止本次有序交叉和选择一半段的方案。保留原逐价架构，不开 GPU。

按 32 根分段，哪怕事后知道答案并专选最能减少平方误差的一半，最强转折命中仍低于按振幅选段。8 根时方向相反。先后关系与独有转折需要分别核对。没有调用真实模型或打开独立留出。

<a name="local-relation"></a>

## 第 238 步，哪些历史真的能解释当前的价格误差

[数学推导](KLINE_LOCAL_RELATION.md) · [结论](../../experiments/20270101_local_relation_v2/reports/20270101_arithmetic/review.md) · [全部价格对照](../../experiments/20270101_local_relation_v2/reports/20270101_arithmetic/tables.md) · [冻结规则](../../experiments/20270101_local_relation_v2/README.md)

**第 238 步，价格还原能给历史注意力提供梯度。12060 个训练区复核窗中，形状配对盲读和对称混写均为 0/4。盲读沿当前方向即使事后挑整体强度，收益上界也都低于按时间间隔加权。** 关闭这两个具体配方，保留原逐价架构。保留旧价不动、先按共同背景读、最后纠正独有细节的设计要求。先核对历史内容对时间基线剩余误差的新增解释力，暂不上 GPU。

保留已知旧价来补出目标，和允许目标提前混入旧价，得到的判断不同。联合写入可能在历史完全无关时仍降低中途误差，且会在旧行情里造出假峰谷。只核查价格算术和合成反例，未运行真实神经网络或读取独立留出。

<a name="history-read"></a>

## 第 237 步，同样的读取量下，写入时就用历史能否更准确还原价格

[数学推导](KLINE_READ_PRESSURE.md) · [结论](../../experiments/20270101_history_read_v1/reports/20270101_arithmetic/review.md) · [全部价格对照](../../experiments/20270101_history_read_v1/reports/20270101_arithmetic/tables.md) · [冻结规则](../../experiments/20270101_history_read_v1/README.md)

**第 237 步，分级读回价格能给历史交互提供梯度。真实训练区 12060 窗，统一按早段二阶矩改变后段写法，八格中七格输给固定价格方向，唯一误差下降的格也增加误报与非法栏。** 关闭整窗统一转轴配方。保留原逐价与时价注意力基准，按每级相同读取预算比较。先问固定法还原错误里，是否有具体历史片段能额外解释的部分。暂不上 GPU。

前 256 根和后半每四根的首栏在所有组同样可见。只比较剩余价格怎样写、何时读。按历史挑地址的能力也给固定组。增加相同冗余后，第一次读价相对直接存数的表面优势消失。真实网络没有运行，未读取独立留出。

<a name="fragment-assignment"></a>

## 第 236 步，能否把一次局部变化与发生背景联系起来

[结论](../../experiments/20261231_fragment_assignment_v1/reports/20261231_screen/review.md) · [写入和监督原理](../../experiments/20261231_fragment_assignment_v1/reports/20261231_screen/design.md) · [人工和市场核对](../../experiments/20261231_fragment_assignment_v1/reports/20261231_screen/tables.md) · [判定规则](../../experiments/20261231_fragment_assignment_v1/README.md)

**第 236 步，片段配对损失改善，但单影、反复跨图读取未过。随机函数和简单乘积也能单独全对。理想输入下，新增的局部平均可完全漏掉相隔较远的先后。** 保留原价格主干、路径和时间价格旋转、可撤回性质。关闭三状态教师和无序汇总的配方。先讨论时间关系怎样进入写入，以及如何把新增项与原价投影分开核对，暂不上 GPU。

[编码器注意力的数学候选](KLINE_ORDER_ATTENTION.md)用两个已有的注意力头比较历史证据的先后，以及当前根是否处在两处证据之间。只核对了表达条件和前缀计算。改动压缩前的特征后，原来可撤回写入的保价证明不再适用。旧实现和结论保留，尚无训练结果，暂不上 GPU。

[只从架构看，价格还原能否迫使模型理解背景](KLINE_ROLE_COMPARISON.md)给出能绕过背景的时间旋转反例。保留逐根的一阶响应，把新增关系比较收窄至首次跨根混合之前。只证明当前根变化与历史交换可在同一分数中发生交互。尚不能保证写入后保留或形成自主语义，原模型未动。

[让还原价格必须用到历史的条件](KLINE_HISTORY_NECESSITY.md)把注意力的有序输出写入同一份记录，约束解码器能独自补回的整窗价格偏移。六张往返图上忽略顺序有严格误差下界。快速反转仍能绕开，简单累计也有精确表达解。保留推导，不变更原架构，不认定已学到语义。

[同一段经历怎样留下不同投影](KLINE_PATH_PROJECTION.md)推导了按先后组合的时间与价格旋转。两张图的逐根四价集合与整段 OHLC 相同，调换两次往返后，构造的投影可分开两条路径。保留原逐根读价、路径修正与联合写入。沿收盘旋转可能完全漏掉孤立影线，价位与时间双链也不能仅靠还原确定哪次经过最重要。这里只确认数学表达能力，保留第 236 步的结论与原实验安排。

[四价与历史怎样共同写入](KLINE_OHLC_PATH_WRITE.md)在最后一个编码块用开盘缺口、实体及高低相对开盘的距离连接原有旋转平面。构造中可以同时保存逐根四价和远处两次改动之间的交互。仿射读价可以完全忽略这项交互，非线性读法保留。只完成数学推演和人工算术，原模型及训练方案未变，暂不上 GPU。

[何时忽略历史交互就一定还原错](KLINE_REQUIRED_INTERACTION.md)把每种时间比较的幅度交给同一份记录线性读出后取正部，保留原六层读法来决定方向。给出四图误差下界、任意两对影线交换的覆盖检查和趋势震荡下的通用界。固定算式也能精确读回，某些影线组合的下界始终为零。保留数学工具与原价模型，不认定自主语义，不启动 GPU。

[何时需要在保存价格时就结合历史](KLINE_HISTORY_INFORMATION.md)给出两种信息量相同的人工行情。只有在值得优先保留的细节随历史改变时，结合历史写入才在本例的有限读取中占优。即使解码器知道正确历史，连续首读的最优误差也能从 6/7 降到 3/4。完整读取两边均可无误。保留候选与绕过它的反例，先查自然行情能否支持这种变化。原架构和 GPU 安排未变。

[把 K 线看作时间与价格平面上的图形](KLINE_VISUAL_COORDINATES.md)取代上一稿把自然行情统计收益作为继续推演前提的安排。四价可以直接参与旋转。人工图的跨段响应可以进入单个向量，与逐价读回共存，但在长背景中可能被稀释。所有滑动区间的最高价无法从 4093 项固定线性读回，保留逐级非线性还原方向。固定极值树只作反例与对照。尚无训练结果。

[全图注意力与逐段展开](KLINE_ATTENTION_DETAIL.md)保留全局 Softmax，同时记录左右的分数差与内容差。人工构造能从同一表示恢复局部响应，四价和四套相对分数有放进 4093 项的构造。注意力分数单独读回可找回 99.61% 的震荡峰谷却漏掉全部植入转折。精确解开时价格梯度可以沿合并分数通路完全抵消。保留读写候选，先与同等容量和读取限制下直接存值、均匀合并比较。未训练，不改原价格基准。

<a name="shared-state"></a>

## 第 235 步，单次转折和多处复用能否兼得

[结论](../../experiments/20261231_shared_state_v1/reports/20261231_screen/review.md) · [架构与信息论](../../experiments/20261231_shared_state_v1/reports/20261231_screen/design.md) · [人工和市场核对](../../experiments/20261231_shared_state_v1/reports/20261231_screen/tables.md) · [判定规则](../../experiments/20261231_shared_state_v1/README.md)

**第 235 步，单次转向三项同中随人工起点从 89.55% 变为 3.13%。同一状态能用前根方向同时解释连续涨与连续跌。** 关闭三状态指导写入的配方。保留可撤回写入和逐价路径。局部即可解背景组合题，时点得分还会排斥靠窗尾的事件。禁止据此启动真实训练。

<a name="shared-order-bits"></a>

## 第 234 步，让一条线索解释多处真实行情

[结论](../../experiments/20261231_shared_order_bits_v1/reports/20261231_screen/review.md) · [架构与信息论](../../experiments/20261231_shared_order_bits_v1/reports/20261231_screen/design.md) · [逐题复算与分块结果](../../experiments/20261231_shared_order_bits_v1/reports/20261231_screen/tables.md) · [判定规则](../../experiments/20261231_shared_order_bits_v1/README.md)

**第 234 步，局部题配对约 98% 与监督公式一致。真实训练区的四个面板都没有证实简单涨跌顺序在近处之外稳定复用。** 保留价格记忆和可撤回写入，固定关系回归只作基准。上一步的人工用途判定保留，按自主发现的目标暂停这套 GPU 计划。先查跨区间净信息收益和独立组合迁移。

<a name="chart-clock"></a>

## 第 233 步，同一份记忆能否按不同问题保留两种关系

[结论](../../experiments/20261231_chart_clock_v1/reports/20261231_screen/review.md) · [同样四张图换问题](../../experiments/20261231_chart_clock_v1/reports/20261231_screen/view.html) · [架构与推导](../../experiments/20261231_chart_clock_v1/reports/20261231_screen/method.md) · [结果](../../experiments/20261231_chart_clock_v1/reports/20261231_screen/tables.md) · [下一次 GPU 的研究范围](../../experiments/20261231_chart_clock_v1/reports/20261231_screen/gpu.md)

**第 233 步，人工行情的局部节奏与全段时序需要相反配对时，只学读取方向约 20% 两问同对，联合写入达到 55.58% 和 56.54%，简单算术为 61.89%。** 达到一次受限的真实写入验证条件。保留原价格主干。验证全长回读、跨品种和没教过的组合。没有证据说明语义已自主涌现。未启动或授权 GPU。

<a name="ordered-moves"></a>

## 第 232 步，能写入节奏，未必保留它发生的顺序

[结论](../../experiments/20261231_ordered_moves_v1/reports/20261231_screen/review.md) · [两段图的反例](../../experiments/20261231_ordered_moves_v1/reports/20261231_screen/intuition.html) · [架构和数学](../../experiments/20261231_ordered_moves_v1/reports/20261231_screen/method.md) · [对照和曲线](../../experiments/20261231_ordered_moves_v1/reports/20261231_screen/tables.md) · [原判据](../../experiments/20261231_ordered_moves_v1/README.md)

**第 232 步，保持父价格读法后，同一人工记录直接比较涨跌次数配平的行情，在训练所见间隔由约 49% 升到 70%，换间隔只有约 54%。** 保留可撤销的正交写入与有限的局部节奏用途。结束以相邻两段替代全图结构的配方。检查同一记录能否同时表达变化所处的整体位置与局部关系。不上 GPU。

<a name="anchor-role"></a>

## 第 231 步，同一根 K 线在整张图中的作用

[结论](../../experiments/20261231_anchor_role_v1/reports/20261231_screen/review.md) · [架构和数学](../../experiments/20261231_anchor_role_v1/reports/20261231_screen/method.md) · [对照和曲线](../../experiments/20261231_anchor_role_v1/reports/20261231_screen/tables.md) · [同价压力](../../experiments/20261231_anchor_role_v1/reports/20261231_screen/shift.md) · [真实滚动](../../experiments/20261231_anchor_role_v1/reports/20261231_screen/natural.md) · [原判据](../../experiments/20261231_anchor_role_v1/README.md) · [判定修复](../../experiments/20261231_anchor_role_v2/reports/20261231_recovery/review.md)

**第 231 步，分开观察一根 K 线前后的整段历史有用。人工短窗再学注意力权重比始终等权提高 0.49 至 0.99 个百分点，但两个起点均未通过远处换序应变。** 保留原真实价格能力、前后分开和可撤销写入的机制证据。停止直接用频率表高分证明主动选择。先查可见概览之外的旧细节对另一处有没有额外作用。暂不上 GPU。

压力图的标准答案变化有 93.61% 落在涉及同价的格子。事后核对 5,681 对真实滚动历史，选同两根的事后最优上限约 96% 至 98%。只看高分不能证明模型主动换看了关键历史。真实价格只作算术，原模型未改。

<a name="history-zoom"></a>

## 第 230 步，先看整体，再选两段历史细读

[结论](../../experiments/20261231_history_zoom_v1/reports/20261231_screen/review.md) · [交互反例](../../experiments/20261231_history_zoom_v1/reports/20261231_screen/example.html) · [架构与推导](../../experiments/20261231_history_zoom_v1/reports/20261231_screen/method.md) · [曲线与复核](../../experiments/20261231_history_zoom_v1/reports/20261231_screen/tables.md) · [事前规则](../../experiments/20261231_history_zoom_v1/README.md)

**第 230 步，按参照选择细读区间有用，单段展开收益却没有要求理解其他历史。人工联合回传只增加 0.35、0.18 个百分点，打乱旧段顺序的影响没有稳定方向。** 终止按单段展开收益更新编码器。保留现有真实 A 和按用途选择历史的思路。不能用单一阶段分代替反复，不上 GPU。

真实训练期 2,324 个后期复杂往返窗，按阶段分最优挑两段只覆盖 38.41% 的往返收益。仅看参照价在候选区间内有多居中能覆盖 53.11%。两项是价格算术，没有训练或执行真实网络。

<a name="close-context"></a>

## 第 229 步，哪些关系值得写进同一份行情记忆

[结论与取舍](../../experiments/20261231_close_context_v1/reports/20261231_screen/review.md) · [拖动现价看两段历史](../../experiments/20261231_close_context_v1/reports/20261231_screen/guide.html) · [张量和数学](../../experiments/20261231_close_context_v1/reports/20261231_screen/math.md) · [六路曲线与对照](../../experiments/20261231_close_context_v1/reports/20261231_screen/tables.md) · [事前规则](../../experiments/20261231_close_context_v1/README.md)

**两起点、三组人工短窗训练完成。强制线性读出历史收盘与现价的距离，同题误差降 55.8% 和 40.7%，四价误差却比价格单训高 15.2% 和 16.7%。换一个高低范围问题，误差只降约 2.4%。** 不采用直接距离联合损失。保留原有价格记忆与读取时简单计算的参照，转向具体用途需要选择哪些历史证据。未改真实模型，不启动 GPU。

只替换早期行情，后 16 根逐价不变。在 1,024 对人工图中，461 对应当改变答案。冻结向量后用 512 个示例拟合二次核回归，三组预测变化量的均方误差都高于恒答不变。这个结论只针对上述读取方式和人工图，不重判真实 512 根的历史记忆。

<a name="position-saved"></a>

## 第 228 步，保存的向量能否直接比较四段高低先后

[服务器回传与复核](../../experiments/20261231_position_contrast_v1/reports/20261231_saved_8fa58612/review.md) · [24 项差值](../../experiments/20261231_position_contrast_v1/reports/20261231_saved_8fa58612/effects.md) · [事前规则](../../experiments/20261231_position_contrast_v1/README.md) · [原无卡安排](#position-contrast)

**第 217 步无卡回传已核对。8,657 个可评真实开发窗中，两份训练后 A 向量按历史示例线性配对均为 33.49%，复杂往返中同样接近随机。24 项对照没有一项达到稳定增益。** 保留逐价还原和逐位置取用证据。停止以此配对题续训或验收通用语义。不因一种读法的低分否定记忆，不启动 GPU。

同一种读取方法，直接给八段真实先后符号只有 33.33%，给这些符号的两两乘积则为 100%。该差异说明组合步骤会决定可读性。上下文关系需要另外的独立依据，不能由这份高低先后题单独证明。

<a name="independent-recurrence"></a>

## 第 227 步，从一段行情学到的关系，换个问题还能用吗

[研究结论](../../experiments/20261231_independent_recurrence_v1/reports/20261231_screen/review.md) · [架构与数学](../../experiments/20261231_independent_recurrence_v1/reports/20261231_screen/method.md) · [八路人工对照](../../experiments/20261231_independent_recurrence_v1/reports/20261231_screen/tables.md) · [真实历史条件重排](../../experiments/20261231_conditional_path_v1/reports/20261231_arithmetic/review.md) · [事前约定](../../experiments/20261231_independent_recurrence_v1/README.md) · [旧模型无卡核对](../../experiments/20261231_position_contrast_v1/README.md)

**第 227 步，人工图之间没有共享轨迹，学习后能以超过 93% 的正确率匹配重复位置。换到两种未教过的关系只有约 37% 至 38%，均未达到事前标准。** 保留原有价格能力和可逆变化的数学工具。停止这套重复来源监督。真实训练区的价格分数在大幅重排后几乎不变。先用第 217 步无卡核对旧记录，缺少独立迁移证据时不上 GPU。

<a name="progressive-record"></a>

## 第 226 步，同一份记忆能否先给出走势，再恢复细节

[研究结论](../../experiments/20261231_progressive_record_v2/reports/20261231_screen/review.md) · [交互曲线](../../experiments/20261231_progressive_record_v2/reports/20261231_screen/chart.html) · [架构与数学](../../experiments/20261231_progressive_record_v2/reports/20261231_screen/method.md) · [人工对照](../../experiments/20261231_progressive_record_v2/reports/20261231_screen/tables.md) · [关系判据更正](../../experiments/20261231_progressive_record_v2/reports/20261231_screen/audit.md) · [反馈差分](../../experiments/20261231_feedback_floor_v1/reports/20261231_arithmetic/review.md) · [价格容量反例](../../experiments/20261231_variable_steps_v1/reports/20261231_arithmetic/review.md) · [事前约定](../../experiments/20261231_progressive_record_v2/README.md)

**第 226 步，同一份人工记忆的首读覆盖提高约 5 个百分点，完整价格保持，但两个起点都输给同位宽的直接价格对照。真实训练区算术表明，保住大起伏仍可能抹平相邻涨跌。** 保留原 A、单份记忆和逐价解码，停止只重排读取次序的方案。关系题对照已近满分，撤回不可能达到的合格判定。优先用第 217 步无卡核对原向量，独立判断何时应随背景改选。暂不上 GPU。

<a name="predictive-skeleton"></a>

## 第 225 步，去噪生成的骨架能否约束逐根恢复

[结论和保留项](../../experiments/20261231_predictive_skeleton_v2/reports/20261231_screen/review.md) · [分解示意](../../experiments/20261231_predictive_skeleton_v2/reports/20261231_screen/example.html) · [数学反例与下一方向](../../experiments/20261231_predictive_skeleton_v2/reports/20261231_screen/proof.md) · [架构训练](../../experiments/20261231_predictive_skeleton_v2/reports/20261231_screen/method.md) · [全部对照](../../experiments/20261231_predictive_skeleton_v2/reports/20261231_screen/tables.md) · [真实行情容量核算](../../experiments/20261231_swing_budget_v1/reports/20261231_bound/review.md) · [事前约定](../../experiments/20261231_predictive_skeleton_v2/README.md)

**第 225 步，骨架独占指定价格投影，细节确实使用它。但固定投影允许相反的多次折返拥有相同骨架。两次人工短窗的逐价误差比直接解码高 22.25% 和 19.11%，跨题复用未达线。** 停止本次固定四方向与遮挡组合。保留原 A、完整逐价和一份记录。研究首次受限读取能否先画主要收盘起伏，精修再恢复全部四价，按显著价差的保护范围核验。第 217 步真实向量无卡复核仍独立待办，暂不申请 GPU。

<a name="shared-shape"></a>

## 第 224 步，同一份记录能否保留价格并回答两种相似

[阶段总结与取舍](KLINE_RESEARCH_SUMMARY_20261231.md)。保留价格还原和一份完整记录。先查现有向量能否在不同历史间复用，再区分比较时使用波动尺度与编码时使用尺度的价值。尚未启动新训练。

[结果与决定](../../experiments/20261231_shared_shape_v1/reports/20261231_screen/review.md) · [切换同一组图的问题](../../experiments/20261231_shared_shape_v1/reports/20261231_screen/compare.html) · [数学和训练设计](../../experiments/20261231_shared_shape_v1/reports/20261231_screen/method.md) · [全部对照](../../experiments/20261231_shared_shape_v1/reports/20261231_screen/tables.md) · [判据纠错](../../experiments/20261231_shared_shape_v2/reports/20261231_audit/review.md) · [事前约定](../../experiments/20261231_shared_shape_v1/README.md)

**两种初始化各五组人工短窗。正反配对续训后，独立历史的先后配对为 34.05%、33.40%，最早八根价格误差比纯价格组高 28.96%、24.12%。真实训练区按开收极值已能答对约 95% 至 96% 的这类题。** 保留原 A、单条记录与逐价解码。停止本次同源镜像配对，不上 GPU。均价门槛误含答案公式，独立复算后决定不变。先按第 217 步核对已有真实向量的增量。区分固定排名与指定用途下的改选和保持。

<a name="dual-recall"></a>

## 第 223 步，逐根与片段两种读法互相帮助了吗

[结果与决定](../../experiments/20261231_dual_recall_v1/reports/20261231_screen/review.md) · [比较两张图和八组结果](../../experiments/20261231_dual_recall_v1/reports/20261231_screen/compare.html) · [数学和训练设计](../../experiments/20261231_dual_recall_v1/reports/20261231_screen/method.md) · [全部对照](../../experiments/20261231_dual_recall_v1/reports/20261231_screen/tables.md) · [事前约定](../../experiments/20261231_dual_recall_v1/README.md)

**两次初始化各八组人工短窗训练。逐根预测能帮片段纠错，片段回传无稳定逐根收益。双向模型的独立片段误差是用其自身逐根结果合成的 3.76、4.45 倍。新来源三选一，直接余弦 33.79%、33.85%，逐根解码再用明示规则为 86.23%、86.02%。** 保留原来两份 A、一份完整记录和逐根读价，片段以直接合成为基准。停止本次双向消息组合，不加步、不上 GPU。先按第 217 步无卡核对已有向量与初值、原相对四价和简单涨跌组合的差异。

<a name="scale-memory"></a>

## 第 222 步，怎样让整体判断帮助还原，又能纠正早期误差

[结果与决定](../../experiments/20261231_scale_memory_v1/reports/20261231_screen/review.md) · [交互曲线](../../experiments/20261231_scale_memory_v1/reports/20261231_screen/curves.html) · [数学和训练设计](../../experiments/20261231_scale_memory_v1/reports/20261231_screen/method.md) · [全部对照](../../experiments/20261231_scale_memory_v1/reports/20261231_screen/tables.md) · [事前约定](../../experiments/20261231_scale_memory_v1/README.md)

**两种初始化各十四组人工短窗对照。多尺度编码接直接解码使价格误差下降 3.28% 和 2.97%。父级参与预测有帮助，但锁定粗价并逐级开放内容的主候选误差达到原来 23.96 和 20.60 倍，远端利用和直接配对没有过线。** 保留原价格结构、两份 A 和完整内容。多尺度共同更新仅作候选。关闭本次逐级组合，不续步也不上 GPU。若继续，分开验证能改判的轮廓和跨来源关系是否有超出近邻与尺度的可用证据。第 217 步无卡核对保留。

<a name="nested-ohlc"></a>

## 第 221 步，如何让细节服从同一段的整体结构

[构造检查与局限](../../experiments/20261231_nested_ohlc_v1/reports/20261231_mechanics/review.md) · [编码、逐级还原和联合训练方案](../../experiments/20261231_nested_ohlc_v1/reports/20261231_mechanics/design.md) · [事前约定](../../experiments/20261231_nested_ohlc_v1/README.md)

**后一级只补左收、右开、两边最高差和最低差。在五个价位的 11,025 对合法子段中，给足真值可全部复原。65,625 组任意细化都合回父级，父级高点少报一档时细节也无法补救。** 仅人工算术。保留原有 A 和单份记录。新候选联合逐价、截断前细化、局部变化的分层去噪。先区分公式继承和网络主动利用背景，再判单条内容能否跨行情复用。只有构造核查，不上 GPU。第 217 步原记录核对独立保留。

<a name="joint-edits"></a>

## 第 220 步，哪些变化能让不同历史中的同一关系自然靠近

[结果和架构取舍](../../experiments/20261231_joint_edits_v1/reports/20261231_screen/review.md) · [六对关系和两个反例](../../experiments/20261231_joint_edits_v1/reports/20261231_screen/method.md) · [事前约定](../../experiments/20261231_joint_edits_v1/README.md)

**四处分别保留或倒放，训练区有 9,179 个窗口可检查配对，单靠前后均价就能复现其中 58.05% 的配对。合成网络用一份记录做三选一，跨行情对齐为 33.66% 和 33.69%，两次均比打乱位置少答对一问。** 真实训练区仅做算术。保留两份 A 和原架构。替换可用于检查应改变和应保持的关系。此关系损失在近似可加的价格记录处激励很弱，且零损失仍允许整条记录按无关因素相近。关闭本配方，不上 GPU。先核对第 217 步已有记录及独立用途依据。

<a name="hidden-path"></a>

## 第 219 步，同形 K 线内部的差异能否由早期背景解释

[对照与棉花实例](../../experiments/20261231_hidden_path_v1/reports/20261231_screen/review.md) · [数学依据](../../experiments/20261231_hidden_path_v1/reports/20261231_screen/method.md) · [一次近期来源定位](../../experiments/20261231_recent_sources_v1/reports/20261231_screen/review.md)

**同合约同相对四价的五分钟线，后期 51,331 对和另八品种 7,823 对中，把更早十四根从前后两半改成逐位置，内部分配得分分别变化 +0.13、−0.29 个百分点。控制时刻、开价和尺度后，近两根形状提供额外信息。但保留两根各自位置比平均形状只多 0.08、0.04 个百分点。** 保留原价格结构和两份 A，不用本任务推动长程关系训练。近期形状保留为简单对照。先核对原记录的可读性与独立用途，不安排 GPU 或额外同题训练。

<a name="view-gates"></a>

## 第 218 步，辨认同一段行情的不同抽样能否让不同历史靠近

[结果和架构取舍](../../experiments/20261231_view_gates_v1/reports/20261231_screen/review.md) · [保价与相似度的数学条件](../../experiments/20261231_view_gates_v1/reports/20261231_screen/method.md) · [事前约定](../../experiments/20261231_view_gates_v1/README.md)

**合成行情中，按内容调节注意力并加入抽样一致性和异图去相关，两次初始化在 1,024 组里净多答对 7 组、少答对 4 组。与同门纯价格组比，平均价格误差增加 13.04% 和 19.40%。尺度门未扭转。** 真实训练区只做算术，余弦立方在不改变任一排名的情况下就能使该项损失下降约一半。保留两份 A、原价格结构和三项固定信息。关闭这一版关系训练，不安排 GPU。先查不同来源的历史有无独立的相似依据，再区分换距离与编码器学习。第 217 步完整向量核对仍待服务器结果。

<a name="position-contrast"></a>

## 第 217 步，固定四段以后能否分清哪两段相配

[回传已在第 228 步核对，以下保留发布时记录](#position-saved)

[本地核验和无卡操作](../../experiments/20261231_position_contrast_v1/reports/20261231_controls/review.md) · [推导与事前判据](../../experiments/20261231_position_contrast_v1/README.md) · [离线文件身份](../../experiments/20261231_position_contrast_v1/reports/20261231_controls/delivery.json)

**同四段换配法，8,657 段开发行情可评，其中复杂往返 2,267 段。只看分段涨跌的组合对照得到 76.84%。完整学习向量尚待服务器只读核对。** 保留两份 A 和现有逐价能力。优先在无卡模式核对原向量、初值及价格对照。不启动训练，不把辅助题当作通用语义。

<a name="single-record-questions"></a>

## 第 216 步，同一份记录换问题

[结果](../../experiments/20261231_single_record_questions_v1/reports/20261231_screen/review.md) · [组合发生在何处](../../experiments/20261231_single_record_questions_v1/reports/20261231_screen/method.md) · [事前判据](../../experiments/20261231_single_record_questions_v1/README.md)

**同一份未修改的记录换问题，11,349 张原图未见两段关系读出比价格或初值稳定改善。已知单段符号的点积及共同明确段数，可以严格复现全部两两乘积的点积。** 固定候选后换查询也未见价格训练带来增益。只复算历史分数，没有执行网络。保留两份 A 和价格恢复，停止用八图示例或关系汇总分续训。完整向量与八个分数的能力分开检验。

<a name="clock-binding"></a>

## 第 215 步，跨周期哪些事实能对齐，谁提供了位置

[结果](../../experiments/20261230_clock_binding_v1/reports/20261230_screen/review.md) · [反例和续训条件](../../experiments/20261230_clock_binding_v1/reports/20261230_screen/method.md) · [事前判据](../../experiments/20261230_clock_binding_v1/README.md)

**真实训练区有 13 处往返，倒序并交换开收后整份五分钟价格相同，一分钟极值先后相反。四次改图的 3,112 道双位置题，只留全窗一个计数也能全对。** 其中 643 个原窗换位置存在相反答案。两组后期覆盖不足。只做训练区数据算术，未执行原网络。保留原逐价能力，关闭无条件跨周期对齐及四版相消监督。后续须在只保存一次的原记录上换问题，并用独立用途证据验收。

<a name="single-witness"></a>

## 第 214 步，前五里有更合适的历史，怎样找到它

[结果](../../experiments/20261230_single_witness_v1/reports/20261230_screen/review.md) · [数学推导与训练含义](../../experiments/20261230_single_witness_v1/reports/20261230_screen/method.md) · [事前判据](../../experiments/20261230_single_witness_v1/README.md)

**在两份原排名中，约 29% 的查询能从前五找到顺序、区间背景和局部峰谷都更接近的历史。用三种高低价证据一致决定更换首名时，复杂往返中约 86% 的替换至少损失一项。** 24 项校正下界仅 13 项为正，限定方向验证的条件也未满足。只复算原行情与归档结果，未更新权重或开启独立留出。停止用现有自动偏好训练，不继续调整相似度公式。保留逐价模型、历史前五和换查询两问对照。先明确借用另一段历史时需要保留的关键经过。

<a name="collective-recall"></a>

## 第 213 步，其他历史共同复述时，单条是否也能引用

[结果](../../experiments/20261230_collective_recall_v1/reports/20261230_screen/review.md) · [训练信号与局限](../../experiments/20261230_collective_recall_v1/reports/20261230_screen/method.md) · [事前判据](../../experiments/20261230_collective_recall_v1/README.md)

**随机两条同权时，多尺度变化比单条价位曲线更常同时答对该改选与该保持的两问。原模型前五中，复述负梯度最大者的前一区间外净停留分与局部峰谷分都低于原首名。** 按奇数根高低价形成信号，以偶数根开收查顺序，原开发区再算旧短转折。只在归档分数上做算术，不是训练结果。关闭组合复述单项损失，保留原逐价模型和双查询检查。限定查一次现有候选中的共同改善空间，不调温度或追加候选。

<a name="query-exchange"></a>

## 第 212 步已复算，模型把历史选给了谁

[新研究原则](BABEL_EXPERIMENT_WORKFLOW.md#relation-evidence) · [证据与取舍](../../experiments/20261230_query_exchange_v1/reports/20261230_screen/review.md) · [配对分解](../../experiments/20261230_query_exchange_v1/reports/20261230_screen/method.md) · [训练设计和记忆答案表的反例](../../experiments/20261230_query_exchange_v1/reports/20261230_screen/design.md)

**组内固定历史引用频率后，两份 A 的实际配对优于重分。相对各自初值，净顺序分下降，净转折分提高。首名的归一化变化特征百分位上升，与未用于训练的第 211 步自动标签偏向不同。** 在原 12,093 题上，训练后比初始的净顺序分分别低 1.041 和 0.802 分，净转折分高 0.126 和 0.094 分。仅对同品种同时间组内的归档首名做算术交换。不同方法各自保留引用频率，不能由此认定某种重排干预的效果。

训练前检查单边候选、换查询、顺序、背景、品种尺度、全库集中度。训练标签不能独自证实语义。应改选、应保持和拒绝引用单列验证。保留逐价记忆和短促转折收益。停止把压低热门候选当首要方案。优先核对同一用途下有依据的改选与保持，并检验新图库上的迁移。无自动开训、预测、留出或晋升。

<a name="pair-transfer"></a>

## 第 211 步已复算，自动选择的历史能否解释另一段经过

[真实行情复算和决定](../../experiments/20261230_pair_transfer_v1/reports/20261230_screen/review.md) · [数学边界与时间单位勘误](../../experiments/20261230_pair_transfer_v1/reports/20261230_screen/reading.md) · [事前方案](../../experiments/20261230_pair_transfer_v1/README.md) · [完整统计](../../experiments/20261230_pair_transfer_v1/reports/20261230_screen/arithmetic.json)

**两端共同偏好产生 15,816 对。候选确定后只看其自身归一化变化大小即可复现 82.39% 的选择。中段误差胜率 49.36%，早段复杂往返 48.91%。22 项校正区间均覆盖无优势参照。** 本次只用训练期内已收盘的一分钟行情。每题在选出的五条历史中比较，前后两段独立计算价格尺度，中段没有参与选题。不能推断完整可见行情没有结构。缓存采用北京时间的本地分钟编号，事前卡末段误写 UTC，已于复算前更正说明。

四项误差同向的比较中，只有 154 对在十二个细分项上全部没有反对。把相似度误差相加就能复现这些偏好。停止把两端共同偏好用作整段通用训练答案。保留现有逐价模型。若继续关系监督，优先检查同一对候选在查询改变后是否有证据支持选择翻转。无自动训练、预测、晋升或留出。

<a name="interval-votes"></a>

## 第 210 步已复算，哪些跨行情关系值得参与向量学习

[结果与决定](../../experiments/20261230_interval_votes_v1/reports/20261230_screen/review.md) · [训练推导和保价条件](../../experiments/20261230_interval_votes_v1/reports/20261230_screen/mechanism.md) · [事前筛选条件](../../experiments/20261230_interval_votes_v1/README.md) · [统计](../../experiments/20261230_interval_votes_v1/reports/20261230_screen/arithmetic.json)

**五条相近历史中按跨时段方向选一条，全体及复杂往返顺序分比相对四价高 1.64、1.52 分。复杂往返相对单曲线仅多 0.03 分，区间跨零，短促转折的四个比较也未达标。** 这是直接执行价格规则的结果，未训练模型。仅查第 209 步相对四价前五条的重排，不替换原全库结论。

保留同一份价格记录。新思路是让三条不同历史各自编码、回读价格，在有充分偏好证据时，直接用查询与两条候选的余弦之差约束编码器。整体与局部支持不同候选时不强行指定唯一答案。已证明单条记录的一阶保价空间很大，也存在完全无法改变所问排名的反例。尚未验证共享模型能否在保价下使用这些方向。

结束单用九种跨度方向监督检索的提案。保留原逐价模型和直接比较同一份向量的思路。先查不同证据支持同一段历史的难题是否足够，能否排除简单价格计算。没有自动训练、晋升、预测或留出。

<a name="gallery-expanded"></a>

## 第 209 步已复核，保留价格记忆，收束直接余弦检索

[结果与取舍](../../experiments/20261230_gallery_gpu_v2/reports/20261230_review_635ed13b/review.md) · [八项主判](../../experiments/20261230_gallery_gpu_v2/reports/20261230_review_635ed13b/primary.json) · [补充分数](../../experiments/20261230_gallery_gpu_v2/reports/20261230_review_635ed13b/scenes.csv) · [原判据](../../experiments/20261230_gallery_gpu_v2/DECISION.md) · [发布复审](../../experiments/20261230_gallery_gpu_v2/reports/20261230_delivery/review.md)

**在原解码器下，两份 A 都能高精度回读价格。直接用 4,093 个学习值找历史，价格训练后反而选得更差。** 同一批 12,093 个查询，873、874 训练后的三尺度顺序分比初值低 1.12、0.85 分，比相对四价低 1.30、1.03 分。复杂往返的 2,969 题方向相同。八项主比较的校正上界都小于零。第 207 步扩充图库的价值保留。

限定四价前五条重选仍无改善。段内转折对应有所增强，但四价逐根差分的对应更高。对四价分数最接近的两条，转折收益相对初值不稳定。更换图库未扭转主方向，只有 14 个时间块，仅供探索。没有证实普遍语义，也无法定位某一层的因果责任。

若再立项，先考虑外形相近但过程不同的行情如何分辨，以及何时应当拒绝引用。保持逐价精度。没有自动训练、预测或留出。已核小包及逐题统计，服务器完整包、父权重和行情须继续保留。

<a name="gallery-gpu"></a>

## 第 208 步（未单独运行），在同样大的历史库中，价格训练让选图更准了吗

[运行入口](../../experiments/20261230_gallery_gpu_v1/README.md) · [判断标准](../../experiments/20261230_gallery_gpu_v1/DECISION.md) · [发布审查](../../experiments/20261230_gallery_gpu_v1/reports/20261230_delivery/review.md) · [离线包回执](../../experiments/20261230_gallery_gpu_v1/reports/20261230_delivery/delivery.json)

**保留协议，运行入口已移至第 209 步。** 保留 873-A、874-A 原权重。每段已收盘的 512 根一分钟 K 线只形成一份记录。检索直接比较其中 4093 个学习值，完整记录另交给原解码器核对价格。两种子的训练前后和相对四价，全部在相同的更早跨品种库里独立找历史。每路同样 12,093 个查询、270,807,210 对有效比较。没有新训练、预测或晋升。

主判看首名在 8、32、128 根三个尺度上的涨跌先后，整体与复杂往返分开。排名固定后，再在四价最接近的五条中挑一次，区分找不到与选不对。盲图另问哪段更接近及两段是否都不值得引用。旧八选一和价格误差仅用于回放核验。若两份训练后向量都超过自身初值与四价，才支持本题的直接检索增益。成绩相近时看区间，不据此判断普遍语义。只由用户在 AutoDL 核验两份 A、预检和正式运行。先看各自首名是否改善、是否超过同库四价，再看近似图内选择、可引用性与价格保护。未开启新训练。

[上机前复审](../../experiments/20261230_gallery_gpu_v1/reports/20261230_preflight_audit/review.md)纠正了图库的训练经历。按两种子的原排程，23,004 条候选全部参加过训练，12,093 条查询均未参加。分段涨跌幅直接比较也能提高平均顺序分，段内反转还能让原位峰谷大量消失而三档标签不变。**保留五路对照，只判新行情检索已见历史时的分段涨跌对应。** 尚未取得大库模型结果。若运行，请保留服务器五路向量分片及回执，导出包未包含这些文件。

<a name="history-search"></a>

## 第 207 步，找到更相似的历史，训练贡献了多少

[复核结果](../../experiments/20261230_history_search_v1/reports/20261230_screen/review.md) · [检索收益的归因](../../experiments/20261230_history_search_v1/reports/20261230_screen/method.md) · [事前协议](../../experiments/20261230_history_search_v1/README.md)

12,093 段开发行情中，固定相对四价算法，把候选从 8 段扩至中位 22,215 段，扣除乱序期望的涨跌顺序分提高 9.89 个百分点，复杂往返提高 10.70 点。固定同样八条，873-A、874-A 训练后相对各自初值分别下降 0.25、0.15 点。

保留逐价记忆。扩大检索范围的改善目前仅由价格算法验证。下一项有价值的比较是让两个种子的初值、训练后向量和相对四价在同一大库直接检索，分别检查过程先后和是否值得引用。不把助手初读或价格首名作为语义标签，不自动开训。

<a name="reward-information"></a>

## 第 206 步，给检索奖励能否教会模型辨认先后

[复核结果](../../experiments/20261230_reward_information_v1/reports/20261230_screen/review.md) · [数学推导与偏好检验](../../experiments/20261230_reward_information_v1/reports/20261230_screen/method.md) · [事前协议](../../experiments/20261230_reward_information_v1/README.md)

12,060 次训练区跨品种八选一。31 品种全体中，单看分段振幅和跳价大小便能取得成交量奖励可得增量的 80.95%。每次选成交量或持仓变化最相似者，涨跌顺序得分相对均匀选择分别变动 −0.03、+0.11 个百分点，直接比较相对四价为 +3.80 点。

保留已验证的逐价记忆和直接余弦检索。停止将这两种单独的量仓奖励用作学习涨跌先后的主要依据。另列八品种复杂往返证据仍不足。先查不同检索结果是否有可复现的独立偏好和实际参考价值，不自动训练。

<a name="direct-neighbors"></a>

## 第 205 步，认出自己与找到相似行情

[复核结果](../../experiments/20261230_direct_neighbors_v1/reports/20261230_screen/review.md) · [数学推导](../../experiments/20261230_direct_neighbors_v1/reports/20261230_screen/method.md) · [事前协议](../../experiments/20261230_direct_neighbors_v1/README.md)

复核 14,110 组旧开发查询，八个跨品种候选中，两份 A 权重与各自初值首选重合 90.31% 和 92.37%。重合度不代表正确率。人工同源加反转能认回原件，但遇到相同干扰与相反变化时，八选一仅 29.7% 和 29.9%。

保留单份价格记录和直接检索。停止同源加方向反转训练提案。跨记录排序须能让变化相似的另一段行情排在表面相同而演变不同的行情前面。先找独立配对依据，保留都不像的选项。暂不安排 GPU。

<a name="question-condition"></a>

## 第 204 步，同一段行情如何按问题回答

[真实与人工结果](../../experiments/20261230_question_condition_v1/reports/20261230_screen/review.md) · [提问与训练原理](../../experiments/20261230_question_condition_v1/reports/20261230_screen/method.md) · [共同背景的反例](../../experiments/20261230_question_condition_v1/reports/20261230_screen/boundary.md) · [事前判据](../../experiments/20261230_question_condition_v1/README.md)

同一批 1,752 道必须换答案的题，例题法换了 580 次，430 次两问都对。另有 2,251 道同答题，两问都答对的题比固定回答少 299 道。这里是训练区价格算术。真实模型与权重未改。

普通行情可按问题区分，复杂往返和跨品种相对简法的优势证据不足，人工弱背景未过。保留单份价格记录。人工构造中用点积平方即可利用共同背景，不能仅凭超过直接作差的成绩就判断模型学到了结构。停止这套自动监督，不安排 GPU。

<a name="visit-order"></a>

## 第 203 步，价格重访的先后能不能用同一个分数表达

[真实与人工结果](../../experiments/20261230_visit_order_v1/reports/20261230_screen/review.md) · [方向、表达上限与训练原理](../../experiments/20261230_visit_order_v1/reports/20261230_screen/method.md) · [事前判据](../../experiments/20261230_visit_order_v1/README.md)

后期普通 4,113 道自然四图题中，问首次与问末次重访有 1,752 道明确相反。两问若强制共用同一个配对答案，平均分至多 77.81%。保留单份记录。旧价格模型、已有权重和原解码器均未改动。

普通与复杂往返的顺序测量有信号，另列八品种、跨尺度和成交增量未过。可学习的转动强度只在人工机制上通过。关闭本轮自动监督的 GPU 建议，先讨论同一份记录如何区分问题。暂不改变架构或训练。

<a name="level-crossing"></a>

## 第 202 步，后面哪一段又走过了早期哪些价格区域

[样本、对照和结论](../../experiments/20261230_level_crossing_v1/reports/20261230_screen/review.md) · [标注原理与表达上限](../../experiments/20261230_level_crossing_v1/reports/20261230_screen/method.md) · [事前约定](../../experiments/20261230_level_crossing_v1/README.md)

阶段关系有可复算信号。后期复杂往返子集的跨价位观察与折返题一致率 79.51%，忽略阶段内顺序仍为 77.89%。615 题只有 14 题明确分歧。四主方向在该子集折返题相对最强简单或削弱对照的保守下界为负 2.01 个百分点。随机游走也能得到类似分数。

保留阶段关系、原价格模型、单份记录和独立盲审。停止这套自动监督的上机计划，暂不续调目标或扩容。先分清真实看图依据与价格分布捷径、真实记录的可达性。人工答卷未收集，不能报告模型进步。

<a name="revisit-transfer"></a>

## 第 201 步，能否从价格接近推断在旧区停留与重返

[第一套标注与离线盲审](../../experiments/20261230_revisit_transfer_v1/reports/20261230_screen/review.md) · [实例与推导](../../experiments/20261230_revisit_transfer_v1/reports/20261230_screen/method.md) · [事前约定](../../experiments/20261230_revisit_transfer_v1/README.md)

普通后期同一道题换观察得 95.60%，换成在旧价区停留和重新进入分别只有 51.11%、50.68%。原标签对最细段内换序无反应。

关闭价差接近程度的监督候选。保留自然四图配对、负三角核查与独立盲审材料。没有人审或新模型成绩。

<a name="context-rotation"></a>

## 第 200 步，保存一份历史，能否让差异体现之前的背景

[人工验证与限制](../../experiments/20261230_context_rotation_v1/reports/20261230_screen/review.md) · [结构、数学与训练设计](../../experiments/20261230_activity_context_v1/reports/20261230_screen/design.md) · [事前约定](../../experiments/20261230_context_rotation_v1/README.md)

同一条人工记录可独立恢复。改变依据背景转动的方式后，未见连续方向的配对正确率为 99.02% / 98.51%，错配答案对照为 64.04% / 66.70%。两种子均通过反向输入和三角组合检查。只支持人工规律可学。

真实价格模型、旧读法和三份资产保持原样。保留可逆的新角度与四图配对候选。原角度有已知反例。暂不重训、增加层数或把成交量当语义答案。下一道决定是独立观察者对自然图的同一问题是否意见稳定、超出单项价格算法且能支持多种差异。

<a name="activity-context"></a>

## 第 199 步，相同当前价格变化下，历史能否解释成交活跃程度

[样本和两层对照](../../experiments/20261230_activity_context_v1/reports/20261230_screen/review.md) · [事前约定](../../experiments/20261230_activity_context_v1/README.md)

同一合约同一分钟时刻匹配当前根四价相对前收的报价差，再匹配历史两半的各自波动。早期 32 根历史位置对相对成交量得 60.07%，倒序 52.01%。后期只剩 517 对，128 根后期仅 39 对。无一尺度通过全部要求。

成交活跃度只作外部对照。位置和顺序保留为要解释的现象，不把距离公式写成训练答案。原价网络、已有权重和留出不动。

<a name="unseen-binding"></a>

## 第 198 步，标注全答对，哪类历史关系仍可能漏掉

[棉花实例和核对结果](../../experiments/20261230_unseen_binding_v1/reports/20261230_screen/review.md) · [为什么不能只看整窗相似度](../../experiments/20261230_unseen_binding_v1/reports/20261230_screen/math.md) · [事前约定](../../experiments/20261230_unseen_binding_v1/README.md)

原训练区 17,867 组换序对照中，13,878 组局部高低先后翻转而五个尺度的事实不变。新的一分钟两处顺序题共 17,290 个原窗，知道位置后仅比收盘均价在早、后两段分别得 94.46%、94.59%，平手计半。

保留原价和事实核对。顺序题只作机制诊断，触边题停止扩展。暂不把标注用于训练。优先核对自然行情中同一问题的独立判断及其证据能否超出简单价格算法。另留整类未教用途检验迁移。

本轮核对题目本身，未训练、执行真实权重或使用开发和最终留出。三个换序版本只作算术反例。

<a name="chart-annotation"></a>

## 第 197 步，先把价格事实、看图判断和独立复核分开

[结果和第 8 组图例说明](../../experiments/20261230_chart_annotation_v1/reports/20261230_pilot/review.md) · [候选判断](../../experiments/20261230_chart_annotation_v1/reports/20261230_pilot/draft.json) · [标注字段](../../experiments/20261230_chart_annotation_v1/reports/20261230_pilot/fields.md) · [事前约定](../../experiments/20261230_chart_annotation_v1/README.md)

生成 40,478 个训练窗的 202,390 条可复算事实和 2,000 张匿名图。12 组三图完成单个助手两遍初读。6 组两问均明确，其中 4 组换了选择。整窗明确的 8 组中，7 组与净位移差选法一致。尚无人审。

交付离线盲审、带解释样例和事实表。保留问题范围和关键区间，不能把相反偏好一起压进无条件相似度。全部草稿暂不参与训练。若继续，优先独立盲审能否提供超出净位移、振幅和末段走势的信息。

另有 17,867 条同价往返的次序对照，几乎全为一分钟，15 分钟无覆盖。原价模型不动，没有运行真实权重、启用 GPU 或打开留出。含图页面与表格只在本机保存。

<a name="context-binding"></a>

## 第 196 步，切断前后文后，时间配对还能拿多少分

[结果与决定](../../experiments/20261230_context_binding_v1/reports/20261230_screen/review.md) · [公式与四段反例](../../experiments/20261230_context_binding_v1/reports/20261230_screen/math.md) · [事前判据](../../experiments/20261230_context_binding_v1/README.md)

撤回第 195 步日期配对上机建议。停止用时间配对或相邻身份奖励历史理解，保留已验证的价格模型。只以交换背景应改答与应保持的双向反例审查新任务，反例本身不充当训练答案。

原训练区 512 根的跨品种同期配对为 76.84%，把两品种的后半比较一起换到另一天仍为 76.31%。同一合约两日接续只看波动可达 66.21%，只看涨跌次序为 51.78%，四根成组打乱后仍有 51.29%。

三档原配对和分钟变化成绩复算一致。只做训练区算术，没有运行真实模型或开启留出。下方第 195 步的训练建议由本步取代。

<a name="shared-clock"></a>

## 第 195 步，两个品种同期发生的变化能否监督跨段关系

[结果和决定](../../experiments/20261230_shared_clock_v2/reports/20261230_screen/review.md) · [数学与限制](../../experiments/20261230_shared_clock_v2/reports/20261230_screen/math.md) · [事前判据](../../experiments/20261230_shared_clock_v2/README.md) · [首版建表故障](../../experiments/20261230_shared_clock_v1/reports/20261230_screen/review.md)

跨品种同日配对在三档训练区都有可检测信号。512 根低净位移题上，前后两半共同作用的价格算法为 76.00%，错位 50.09%，直接比较收盘变化 93.46%。两份人工模型接受时间监督后，在新组合上用自然向量直接配对接近满分。

同日题容易靠分钟同步涨跌作答。人工 64 根小模型不能代表真实 512 根主干，人工两种配对训练的末步都接近满分，尚未证明四格干预有必要。

当时建议一次真实 GPU 机制训练（第 196 步已撤回），保持原架构，优先普通时间配对，以保价和异日跨品种复用决定去留。无真实模型更新、无启动授权，预测梯度与独立留出仍关闭。

<a name="recurrence"></a>

## 第 194 步，复杂震荡的重复结构能否变成训练目标

[结果和反证](../../experiments/20261230_recurrence_v1/reports/20261230_screen/review.md) · [数学推导](../../experiments/20261230_recurrence_v1/reports/20261230_screen/math.md) · [事前判据](../../experiments/20261230_recurrence_v1/README.md)

真实行情低净位移子集的排序一致率 66.11%，随机游走全体 67.17%。人工关系组在未见组合的相邻关系题为 60.17%、60.22%，一个种子落后相似度平方 4.10 点。

关闭把多尺度关系表当成指定训练目标的组合。保留跨观察、随机游走、移位和单段异常对照。

<a name="history-completion"></a>

## 第 193 步，较远的背景能帮我们认出缺段形状吗

[结果与反证](../../experiments/20261230_history_completion_v1/reports/20261230_screen/review.md) · [架构与自监督推导](../../experiments/20261230_history_completion_v1/reports/20261230_screen/theory.md) · [事前判据](../../experiments/20261230_history_completion_v1/README.md)

在 31 个品种的 4,755 对训练期行情中，三种遮法的形状和方向六项相对近邻都改善，但六项都输给等权。只减弱近邻和交换背景相似分都优于真实背景。可见尺度与边界已能解释部分振幅。没有执行真实模型。

保留原价格编码和解码，关闭本次跨行情补段方案。停止调整孔长、温度或种子。仅保留已见两段的联合关系假设，不启动训练或独立留出。

冻结后与直接使用相对四价比较的目标保留。历史预测 18 项中，只要求两份 A 都超过同读法四价有 7 项，加上同构初值剩 2 项，按原定全部必要对照仍为 0 项。前两项为事后拆解，不改变原判。预测不参与编码器训练和选择。

<a name="geometry-transfer-review"></a>

## 第 192 步，价格记忆通过复核，直接检索未见训练增益

[三路复核](../../experiments/20261229_geometry_transfer_gpu_v1/reports/20261229_review_8013ffca/review.md) · [抽象、组合与量仓](../../experiments/20261229_transfer_tests_v1/reports/20261229_review_8013ffca/review.md) · [复算记录](../../experiments/20261229_geometry_transfer_gpu_v1/reports/20261229_review_8013ffca/verification.json)

**第 190、191 步共用的一次冻结验证已结束。** 同一批高低点配对，三路从完整记录还原价格后再算，3,057 对全部排对。用早期其他品种示例提取跨段关系方向直接读，两份 A 只有 50.38% 和 51.88%。原始浮点输出仍需另验最高、最低与开收价的大小关系。

不给示例，只用 4093 维内容比较，同一批 14,110 条查询的九题均分在两份 A 分别从 56.72% 到 56.53%、56.73% 到 56.57%。写入前也未改善。约 95% 的候选对在不同问题下有相反偏好。复用同一张表，变速轮廓、两段组合、成交量和持仓四项覆盖达标，均未显示超出初值的重复增益。限于开发集同窗比较。

保留原价格记录和解码器，关闭本次固定余弦和示范方向验证。先讨论不同问题需要何种相似关系，再决定跨历史自监督是否立项。无新训练排队，不开留出。

<a name="transfer-tests"></a>

## 第 191 步事前方案，沿用同一次检索检查抽象、组合与跨任务复用

[训练期检查](../../experiments/20261229_transfer_tests_v1/reports/20261229_screen/review.md) · [事前口径](../../experiments/20261229_transfer_tests_v1/README.md) · [原 GPU 入口](../../experiments/20261229_geometry_transfer_gpu_v1/README.md)

**已按原 GPU 排序复核，结果见[第 192 步](#geometry-transfer-review)。** 寻找速度与幅度变化后仍然相近的轮廓，检查两段方向的组合，并用未进入价格编码器的成交量与持仓变化独立判题。不能把单个公式可答的题，或者同一交易时段引起的相似，直接解释为自主理解。

训练期 9901 条查询上，归一化收盘路径在变速压力题已达 91.78%，简单分段波动对成交量分布达 78.59%。涨跌符号相乘可解全部两段延续题。新增检查只作解释，不能由高分直接认定普遍语义。上述数字只来自训练期工具检查。

<a name="geometry-transfer-gpu"></a>

## 第 190 步事前方案，价格训练让哪些相似行情排得更准

[运行入口](../../experiments/20261229_geometry_transfer_gpu_v1/README.md) · [联合判据](../../experiments/20261229_geometry_transfer_gpu_v1/DECISION.md) · [原诊断判据](../../experiments/20261229_geometry_transfer_gpu_v1/LEGACY.md) · [代码审计](../../experiments/20261229_geometry_transfer_gpu_v1/reports/20261229_delivery/review.md) · [离线包回执](../../experiments/20261229_geometry_transfer_gpu_v1/reports/20261229_delivery/delivery.json)

**本步骤的执行记录已归入[第 192 步](#geometry-transfer-review)。** 让同一条 4093 维内容向量在八段更早的其他品种行情中排一次顺序。全部分数保存后，才看波动集中在哪里、段内谁先谁后、相邻段的相对位置，分别按 8、32、128 根复核。相同的查询和候选也交给原始初值和七种价格算法。两份 A 都要逐项超过对照，才能说训练改善了平均排序，873-B 仅查初始化影响。

同一次前向还检查写入前的末层表示。逐层响应、有示范检索和改变向量后的价格反应独立报告，任何一项不能代替无示范检索。若角度改善在写入后消失，先查写入。若两处均看不到实质增益，先看题目能否分辨和偏好是否冲突，再决定是否值得引入跨历史自监督。旧价回放是独立硬检查。

已核定 14110 个查询的候选地址和 27 个时间块，训练期价格对照复算通过。三份原权重均由用户在 AutoDL 完成冻结验证，已按事前判据结案。第 188 步无须单跑。

<a name="geometry-transfer"></a>

## 第 189 步，怎样知道相似行情的排序是训练改善的

**第 190 步已交付独立联合程序，下文保留当时的准备结论。**

[自然行情与反例](../../experiments/20261229_geometry_transfer_v1/reports/20261229_screen/review.md) · [数学边界](../../experiments/20261229_geometry_transfer_v1/reports/20261229_screen/mechanism.md) · [冻结验证与训练选择](../../experiments/20261229_geometry_transfer_v1/reports/20261229_screen/decision.md) · [核算](../../experiments/20261229_geometry_transfer_v1/reports/20261229_screen/audit.json)

**保留三份价格权重，暂停单独启动第 188 步。值得准备一次独立的零更新冻结诊断，比较自然排序的训练净增益与跨段作用在写入前后的变化。当前不租卡、不训练、不启动旧包。** 在 9901 个训练期查询上，九项等权成绩由原价的 56.87% 到固定均价差的 60.24%，两者都没有训练。把九份答案拼进同一向量，整体余弦在 8 根波动分布上仍只有 50.53%。原示范方向还可能抵消理想二元回答。没有运行真实模型。

同一条内容向量先在其他品种、较早市场的八个候选中排序，再分别核对波动分布、段内先后、前后相对位置。8、32、128 根三档全部报告。下一次要核对训练改变了多少排序，哪些改对、哪些改错，以及写入前后的关系是否还在。诊断中用于判题的规则不直接改成训练标签，预测与独立留出继续分开。

<a name="latent-gpu"></a>

## 第 188 步，一条新行情的向量能直接比较两段高低点吗

**第 189 步更新。下述旧启动安排暂停，代码与原判据封存。**

[运行入口](../../experiments/20261229_latent_intervention_gpu_v1/README.md) · [先定怎样判断](../../experiments/20261229_latent_intervention_gpu_v1/DECISION.md) · [代码审计](../../experiments/20261229_latent_intervention_gpu_v1/reports/20261229_delivery/review.md) · [离线包回执](../../experiments/20261229_latent_intervention_gpu_v1/reports/20261229_delivery/delivery.json)

**先用原来三份权重做冻结诊断。** 看一个具体问题，后面八根的最高价有没有超过指定历史区间的最高价。低点反向同验，历史距离取三档。先追踪两段何时开始互相影响，再看这种影响是否写进保存的 4093 个数。拿更早时期、其他品种的示范形成查询，新行情只用一条原始内容向量直接打分。最后单独看改变向量会让原解码器怎样反应。

12 组训练期配对达到覆盖和平衡要求。两份 A 共同判定，873-B 只作初值敏感性检查。未运行真实权重，无新模型结论。先由用户无卡核对父包，通过后在 AutoDL 做预检，再单独启动冻结诊断。只按已封存的双种子判据解释局部关系，不启动训练、预测或最终留出。

<a name="latent-intervention"></a>

## 第 187 步，怎样区分价格输入联动与模型学到的关系

[四项反例和逐层定位](../../experiments/20261229_latent_intervention_v1/reports/20261229_screen/mechanism.md) · [构题与训练区计数](../../experiments/20261229_latent_intervention_v1/reports/20261229_screen/review.md) · [核算结果](../../experiments/20261229_latent_intervention_v1/reports/20261229_screen/audit.json)

**保留原价格模型，暂停新增训练。** 固定权重时，末层到 4093 个内容值的写入是线性的。只要两次改动不影响整窗尺度，输入上的交互差为零，就能逐层定位两段历史从哪里开始相互影响。仅改影线会通过整窗定标在输入端制造微小交互。两期真实训练区共 100301 组构造题，改用半段内已有报价交换后，尺度不变，归一化输入交互差全部为零。两类题源广度达线，最少 60 个换答母窗。 这些组合跨跨度和方向重复使用窗口，不是独立样本量。

下一项只准备冻结诊断。先分别检查单段事实，再看哪些跨段响应进入了同一份存量向量，最后检查是否能跨时段、跨品种直接用在未编辑的候选上。向量移植和消除仅作原解码器的敏感性检查。三份真实权重本步未执行，尚无 AutoDL 启动入口。

<a name="conditional-geometry"></a>

## 第 186 步，去掉趋势捷径后，能否直接从同一份向量认出行情先后

[训练、价格与两种无读头比较](../../experiments/20261229_conditional_geometry_v1/reports/20261229_screen/review.md) · [只用交互分数会看漏什么](../../experiments/20261229_conditional_geometry_v1/reports/20261229_screen/meaning.md) · [独立预测保留范围](../../experiments/20261229_span_compatibility_v1/reports/20261229_screen/next.md)

**暂停 GPU，关闭当前训练配方。** 人工两种子、普通和跳价长影线均未通过。新跨度的直接余弦为 48.75% 至 50.97%，带问题比较为 48.67% 至 51.59%。存盘后相对原人工解码未新增四价错误或转折改变。 直接余弦只用两份记录。带问题比较允许对示例按指定长度重新编码，历史候选始终只给同一份记录。两者都没有额外训练的读取网络。真实权重本轮未执行。不要重复启动第 181 步。

前后都先冲高回落，和前后都先下探回升，在当前同序题上得到相同答案。保留已验证的逐价能力。下一项研究须分别证明前段与后段各自发生了什么，以及把两段放在一起后有没有超出单段判断的背景作用。未来价格方向、收盘与波动仍独立评估，不能选择写入、决定语义或启封留出。

<a name="supervision-gap"></a>

## 第 185 步，训练分数主要奖励了什么

[冻结复核与推导](../../experiments/20261229_supervision_gap_v1/reports/20261229_screen/review.md) · [核对数值](../../experiments/20261229_supervision_gap_v1/reports/20261229_screen/summary.json)

冻结人工模型，交换配对和改用独立人工行情时，原监督分数的相关下降均不到 0.02。真实训练区只用两半趋势方向是否一致就能与目标达到 0.837 和 0.844 的相关。 人工模型对独立行情的整表相关是 0.470、0.460。扣除两边按这个方向符号分组能解释的部分后，相关只有 0.060、0.064。单凭趋势拿高分和真正识别先后可以同时存在。旧训练奖励不能把两者分清。

<a name="single-record-screen"></a>

## 第 184 步，同一条记录能否跨回看长度回答

[两类无需训练读头的用法与价格核对](../../experiments/20261229_single_record_screen_v1/reports/20261229_screen/review.md) · [跨长度上界](../../experiments/20261229_single_record_screen_v1/reports/20261229_screen/ceiling.json)

两种子均能拟合单批且保住人工价格精度。同跨度换行情和未训练跨度上的结构比较均未过。静态单一排序存在跨长度答案冲突。 三段真实行情中只改变回看范围。至少两档有唯一答案时，两个训练时期各有约 56% 的组会改变答案。单一余弦看不到提问跨度。允许例子改变后再与存量内容做点积，也须另证能够泛化。人工模型在新长度上的逐题正确率为 49.76% 至 51.67%。

<a name="span-compatibility"></a>

## 第 183 步，问不同范围的行情，用同一份历史向量回答

[推导与边界](../../experiments/20261229_span_compatibility_v1/reports/20261229_screen/review.md) · [下一次验证要带回什么，含独立预测](../../experiments/20261229_span_compatibility_v1/reports/20261229_screen/next.md)

**暂缓原 GPU 版。** 保留已有价格网络和每段历史一份 4096 维向量。问最近 128 根时，优先验证只给例子的 128 根，候选仍交 512 根时保存的同一个向量。整窗提问在允许所有变换也当候选时有数学冲突，尚不能据此断定真实训练失败。

用同题手算，截取例子在两期均进入较复杂差分方案的两点以内。严格两答全对没有稳定上升。只给三个指定范围预留手算信息，换到未列出的长度，较晚训练期资料逐题仅 51.12%。手算构造只用于说明维度和表达边界，不准装入模型。先用双种子 512 根人工行情核对目标是否学得动、原价格是否保得住。下次真实试验需分别查训练拟合、跨时间与未学跨度迁移、跨品种、冻结预测。尚未发布新正式程序。

<a name="order-identification"></a>

## 第 182 步，趋势一致时还认得出高低点先后吗

[控制趋势的成对题及预测对照](../../experiments/20261229_order_identification_v1/reports/20261229_screen/review.md) · [逐项核算](../../experiments/20261229_order_identification_v1/reports/20261229_screen/signals.json)

两段例子涨跌、趋势、前后均价差方向相同，正确答案却相反。原先后公式在两期逐题 51.50%、51.90%，比较一系列高低价区间的平均出现时刻后为 57.85%、58.97%。短档严格双答仍弱。原人工模型未过，正对照本身也弱。以上未运行真实神经网络。

按用户要求把预测纳入后续同次上机的独立检查。原第 164 步预测双种子通过 0/18。本次只对真实训练区原行情先生成预测再开标签。结构公式没有改善主预测指标，未来波动对历史尺度敏感。真实向量需要与仅尺度及近期统计分别比较。未来标签不反传、不选模型、不影响价格与结构结论。

<a name="cross-path-gpu"></a>

## 第 181 步，给一段行情作例子，用一个已存向量识别先后关系

[操作说明](../../experiments/20261229_cross_path_gpu_v1/README.md) · [数学与判定书](../../experiments/20261229_cross_path_gpu_v1/DECISION.md) · [审计](../../experiments/20261229_cross_path_gpu_v1/reports/20261229_release/audit.md) · [交付身份](../../experiments/20261229_cross_path_gpu_v1/reports/20261229_release/delivery.json)

**开训前复审建议暂缓这版正式训练。** 预检在磁盘检查处停止，没有试更新。[复核报告与反例](../../experiments/20261229_cross_path_gpu_v1/reports/20261229_preflight_audit/audit.md) · [计算明细](../../experiments/20261229_cross_path_gpu_v1/reports/20261229_preflight_audit/numbers.json)

普通组训练时两种问题共用一个预测，平均损失至少约 0.296。仅用每半段一个趋势投影，在训练期后段的同向题上平均答对 79.00%。此为原行情算术，尚无本轮模型成绩。三档均已构造趋势、波动与跳动相同但高低点先后相反的例子。需要另行区分趋势利用、局部次序和训练是否充分。保留原判据，不改发布包。

**原方案。** 保留 873-A、874-A 已学到的价格编码、折叠和解码。只重学两层可逆写入。每个种子四组从同一初值开始，每组 24 轮共 3,000 步。先后与形状同一步训练，不再拟合读取网络。需要原始提问例子，候选只提供一条 4,096 维记录。先守住逐价、影线与转折，再查先后关系。

两个候选前后半段涨跌符号都相同的题，常规品种三档有 230、224、247 道。原表另列八品种只有 59、67、67 道，最短档低于事前最低题量。补充表只按日期和品种重排，分开披露。方向误导、连续波动与跳动差异、换跨度时应切换答案以及直接用相对四价都保留。此前价格与读取结论不变。只作开发机制判断，未打开最终留出。

<a name="cross-path"></a>

## 第 180 步，先后关系值得做一次真实验证，形状未过，方向捷径仍在

[推导与反例](../../experiments/20261229_cross_path_v1/reports/20261229_screen/math.md) · [结果复核](../../experiments/20261229_cross_path_v1/reports/20261229_screen/review.md) · [事前协议](../../experiments/20261229_cross_path_v1/README.md)

保持架构。两份 32 根人工模型都保住原四价，先后题 61.47%–62.58%，形状题 54.09%–54.41% 未过。两个候选两段涨跌方向均相同时，先后题事后分解为 56.64%–59.38%，净方向误导时仅 42.55%–43.95%。只算旧向量余弦仍接近一半。

只建议准备先后关系的 GPU 机制验证，保留形状作为失败对照。候选只读一个向量，提问须有行情例子。未证明超出相对四价或净方向，不晋升，未运行真实模型。

<a name="native-geometry"></a>

## 第 179 步，同源辨认有信号，跨行情比较未过事前线

[推导与反例](../../experiments/20261229_native_geometry_v1/reports/20261229_screen/math.md) · [结果复核](../../experiments/20261229_native_geometry_v1/reports/20261229_screen/review.md) · [事前协议](../../experiments/20261229_native_geometry_v1/README.md)

两个人工模型按事前规则保住价格。交错采样同源比较 65.59%–67.18%，三段独立行情只到 52.34%–53.14%，未达 55%。倒序加价格反射保留高低点先后，该问题不能直接验先后。

停止同源辨认，保留四格相消和价格保护。只用独立人工样本检验换问法与训练来源，未运行真实模型。

<a name="boundary-read-review"></a>

## 第 178 步，双条件读法提高了复杂判断，表征本身还没有胜过强对照

[复核报告](../../experiments/20261229_boundary_read_gpu_v1/reports/20261229_review_1497b273/review.md) · [学习曲线](../../experiments/20261229_boundary_read_gpu_v1/reports/20261229_review_1497b273/curves.svg) · [配对区间](../../experiments/20261229_boundary_read_gpu_v1/reports/20261229_review_1497b273/intervals.csv) · [归档记录](../../experiments/20261229_boundary_read_gpu_v1/reports/20261229_review_1497b273/execution.json)

**冻结读取已完成。** 两份模型在相同开发窗上把困难四问全对从 3.27% / 3.33% 提高到 22.12% / 23.15%，四个预定分组都通过读法门槛。相对四价同预算写入达到 28.97% / 29.10%。保留原价格恢复与基础关系结论，复杂关系的额外表征优势仍未证实。

拟合与开发曲线出现较大差距。前收变化直接读取约 3%，显式估端点再比较达到约 46%，坐标与读取方式需分开归因。本批结案，保留双条件对照。不自动改主干、加训或开放独立留出。完整读头包及其引用的父包仍需保留并核对离机 SHA。

<a name="boundary-read-gpu"></a>

## 第 177 步，同一份向量换读法，逐项区分读头和表征的贡献

[操作说明](../../experiments/20261229_boundary_read_gpu_v1/README.md) · [判定书](../../experiments/20261229_boundary_read_gpu_v1/DECISION.md) · [逐文件审计](../../experiments/20261229_boundary_read_gpu_v1/reports/20261229_release/audit.md) · [交付身份](../../experiments/20261229_boundary_read_gpu_v1/reports/20261229_release/delivery.json)

**已交付独立 GPU 代码，待用户核对两份旧权重和预检。** 价格还原与写入不再训练。只允许读头读取 4,093 个学习值，比较同样的两个分数取均值或取小值。保留原岭回归、显式端点和价格解码诊断。八种输入包括前收、同字段两种相邻坐标。为定位过拟合，三种样本量都保留训练与开发曲线。

只看 9,901 窗、384 步的末次结果判定。原品种和另列八个品种分别判，两个父模型都要过线。只换读法有收益，不能归因于表征。价格原结论不变，旧复杂关系结论不改，不启动留出或自动加训。

<a name="adjacent-reader-budget"></a>

## 第 176 步，同一个向量换种读法，能认出哪些关系

[样本压力结果](../../experiments/20261229_reader_ratio_v1/reports/20261229_limit/review.md) · [真实验证范围](../../experiments/20261229_reader_ratio_v1/reports/20261229_limit/gpu.md) · [执行核验](../../experiments/20261229_reader_ratio_v1/reports/20261229_limit/execution.json)

**值得准备一次冻结真实资产、只训练读头的 GPU 验证。** 旧真实模型复杂配对只有约 3% 的四问全对率，逐格连续分数未保留。人工模型以 612 窗拟合 253 维内容，匹配真实 9,901 窗与 4,093 维的比例。原单线性头在常规题为 6.42% / 7.83%，两分数同时过线为 21.28% / 18.26%。两个种子在常规和跳价压力下均过预定线。直接相对四价做同预算写入仍达 33.33% / 27.03%。读法改变的收益和表示改变的收益要分开判定。

保留第 174 步价格与基础关系结论。上一轮真实分数没有更新。本轮只生成 CPU 证据与真实研究设计，没有正式 GPU 入口，不自动排队。2025 年起独立留出继续封存。两份 ordered-v2 完整包仍须保留并核对离机副本。

<a name="adjacent-price-reference"></a>

## 第 175 步，改用前收能补充多少位置关系

[输入与监督](../../experiments/20261229_adjacent_reference_v1/reports/20261229_screen/review.md) · [数学反例](../../experiments/20261229_adjacent_reference_v1/reports/20261229_screen/math.md) · [执行核验](../../experiments/20261229_adjacent_reference_v1/reports/20261229_screen/execution.json)

原月份数据逐根核对的训练窗里，20,061,385 对连续一分钟线本开都等于前收。用前收作统一分母的变化已包含在常规单根形状中。时间不连续时需额外一个带方向的本开与前收价差。人工实验直接替换开盘坐标损伤长程精度，保留原输入再追加价差可保价，但复杂关系没有达标。附加多尺度相邻价格监督能恢复部分局部变化可读性，未达到替换门槛。保留旧主干，关闭直接改价入口，读法只做一次样本量定位。

<a name="ordered-context-review"></a>

## 第 174 步，价格保住了，哪些关系更容易读出

[开发复核](../../experiments/20261228_ordered_context_gpu_v2/reports/20261229_review_b11a3bd6/review.md) · [各组与各跨度](../../experiments/20261228_ordered_context_gpu_v2/reports/20261229_review_b11a3bd6/metrics.csv) · [预算曲线](../../experiments/20261228_ordered_context_gpu_v2/reports/20261229_review_b11a3bd6/budgets.csv) · [执行与证据](../../experiments/20261228_ordered_context_gpu_v2/reports/20261229_review_b11a3bd6/execution.json)

**基础关系能迁移，复杂配对仍不可靠。** 用户在 AutoDL 完成两套日程，共 2,880 次更新。冻结 873-A、874-A 的价格主干与解码器，学习重新组织同一份向量。按 384 步末次判定，一分钟逐根四价同时在半对数基点内仍为 99.92% / 99.89%。在 14,110 个开发窗上，换读头询问新跨度的前高是否落在后段区间内，均衡准确率从约 55% 提至 62.65% / 62.86%。原品种和单列品种分别通过基础判据。

**保留能复现的部分。** 两个前高与两个区间的四种配对要同时判对，只有 3.27% / 3.33%，负例识别变差。相对四价同预算写入的基础题达到 63.49% / 63.52%，背景误差也更低。不能把改进归给旧主干独有的语义。最后 96 步基础分变化不到 0.04 个百分点。按 384 步末次结案。保留两份 A 价格模型、基础关系写入和相对四价同预算对照。停止本配方加训，不晋升，不打开最终留出，不自动排队。两份完整包服务器回放有记录，离机副本待核。

<a name="ordered-context-v2"></a>

## 第 173 步，换一段行情还读得出同样的关系吗

[AutoDL 入口](../../experiments/20261228_ordered_context_gpu_v2/README.md) · [预算和判据](../../experiments/20261228_ordered_context_gpu_v2/DECISION.md) · [发布核对](../../experiments/20261228_ordered_context_gpu_v2/reports/20261228_release/execution.json)

**已完成，结果见[第 174 步](#ordered-context-review)。** 第 172 步的预算建议已落实。原 873-A、874-A 和逐价解码器冻结，保留 4096 维单条记录。仍比较正确配对、错配、固定随机与原始相对价格。三个优化组从同一种子初值独立跑 96 和 384 步，每步 24,012 窗。固定组核对一次，零更新。总计 2,880 次 Adam 更新。

**从结果怎样判断。** 对比两条日程第 96 步看学习率衰减。看长日程从 96 到 384 步、从 288 到 384 步还有多少收益。训练目标下降后，先看原读头在新窗上的六项误差，再换读头问陌生跨度、历史背景和交叉关系。2,048、6,144 和 9,901 窗三档均覆盖同一批 31 品种与 7 季度。单列八品种在关系写入和独立读头中都未参与。它们此前参加过价格主干训练。

只判 384 步末次，保留原逐价、影线、转折与关系标准。预检失败保留现场。没有结果时不宣称进步，曲线不能当选模依据。短日程仅作机制对照，不再运行旧目录。发布提交 `fb8e8cd79a`，离线包 `babel-ordered-context-v2.tar.gz`，SHA256 `d8e56561e82feffa392a9f3d758fb535209a69dd53a47d0661e30bbd0fb3b948`。输出 `/root/autodl-tmp/babel-ordered-context-v2`。最终留出继续封存。

<a name="ordered-budget-audit"></a>

## 第 172 步，写入只更新 96 次够吗

[逐行复审与人工对照](../../experiments/20261228_ordered_budget_audit_v1/reports/20261228_pre_gpu/review.md) · [训练和新窗曲线](../../experiments/20261228_ordered_budget_audit_v1/reports/20261228_pre_gpu/budget.svg) · [协议](../../experiments/20261228_ordered_budget_audit_v1/README.md) · [结果记录](../../experiments/20261228_ordered_budget_audit_v1/reports/20261228_pre_gpu/execution.json)

**建议暂缓使用第 171 步离线包。** 每步看完 24,012 个窗口，三组实际各更新 96 次，固定对照不更新。此前人工试验为 512 次更新。单凭曝光增加无法判断长日程有没有收益。原版只支持短日程配方判断。人工模型原地延长后新窗同题误差下降 3.52% 和 4.03%，错配后反升 1.26% 和 1.46%。真实模型是否同样受限未知。

保留双种子、四组、价格与影线保护、原关系判据。拟保留 96 步参照，另做 384 步慢衰减，分别看训练目标、原读头在新窗上答同题和独立读头换题。三档读头样本应按品种与季度分层，避免品种数从 8 变到 31。预算建议尚未实现，正式代码和原始离线包未改，未执行真实权重。

<a name="ordered-context-gpu"></a>

## 第 171 步，冻结价格后学习写入

[AutoDL 入口](../../experiments/20261228_ordered_context_gpu_v1/README.md) · [判据和数学](../../experiments/20261228_ordered_context_gpu_v1/DECISION.md) · [发布核对](../../experiments/20261228_ordered_context_gpu_v1/reports/20261228_release/execution.json)

**原发布记录，开训建议已由第 172 步取代。** 冻结 873-A、874-A。用同一份价格记忆学习不同历史范围的相对高低和距离。只判断更容易读出哪些关系。 每个种子比较正确配对、打乱对应、固定随机与原始相对四价同预算写入，另列原表示、纯旋转和原价。每组计算 96 次，每次同时使用 24,012 个历史窗。9,901 个另期历史窗拟合新读头。读头和写入均不使用单列的八品种。价格主干此前见过这些品种。

**判断依据。** 开发期 14,110 个一分钟满窗中，单列品种有 2,898 窗，三个未教给写入的时间范围各有 1,463、1,503、1,553 个母窗可问困难交叉题。先验价格和影线，再分别看背景、先后、交叉四问、困难正负例能否迁移。价格失守即停。不能因总分提高就称复杂关系成立。

发布提交 `5090f56646`，离线包 `babel-ordered-context-v1.tar.gz`，SHA256 `86d3261f8f2037c58075e6b164f9d370d708b1b509cc82561d9bc520af740e21`。用户单独启动核验、预检和正式执行。新输出在 `/root/autodl-tmp/babel-ordered-context-v1`。完整包与轻量复核包分开，最终留出继续封存。

<a name="ordered-context"></a>

## 第 170 步，一份价格记忆能否按观察范围表达行情关系

[验证结果](../../experiments/20261228_ordered_context_v1/reports/20261228_screen/review.md) · [数学与信息路径](../../experiments/20261228_ordered_context_v1/reports/20261228_screen/math.md) · [三段真实行情](../../experiments/20261228_ordered_context_v1/reports/20261228_screen/market.md) · [GPU 验证边界与取舍](../../experiments/20261228_ordered_context_v1/reports/20261228_screen/decision.md)

**值得准备一次 GPU 机制验证。** 先保持价格主干、解码器和整份记录大小。保存前对学习内容整体做可逆变换，不给某几维规定用途。三个观察范围同时监督每个开、高、低、收在各自历史中的相对高低与平均距离。读取时指定要比较的范围。真实训练区单列八品种的 1,056 组三段行情中，510 组在不同观察范围下明显偏好不同候选。只算原始价格，未运行真实权重。

**证据限于两个 32 根人工模型。** 保持原逐根精度，独立读头换题的均衡准确率从 73.31%、74.16% 升至 86.91%、87.07%，也超过随机写入与打乱答案。最难交叉四问全部答对仅 6.14%、6.91%，区间外的负例只认对约 43%。结论限定为同一份信息更容易读出部分关系，未证明通用语义或前段注意力进步。

**上机先核真实价格，再决定是否训练写入。** 拟用原两份 A 检查单档影线、弱交互、逆变换和重载后的价格误差。精度不过即停。通过后再比较原内容、旋转、随机、打乱和正确配对，并核对等预算的原始报价。跨背景、不同跨度、未参与关系训练的品种和困难负例分开判。正式实现与预算尚未锁定，未启动 GPU，最终留出继续封存。

<a name="joint-price-context"></a>

## 第 167 至 169 步｜保留价格，先查历史关系能否更好用

[从零联合训练](../../experiments/20261228_joint_price_context_v1/reports/20261228_audit/review.md) · [真实训练行情](../../experiments/20261228_joint_price_context_v1/reports/20261228_audit/market.md) · [一次定位](../../experiments/20261228_relation_scope_v1/reports/20261228_audit/review.md) · [写入与解码的数学](../../experiments/20261228_coordinate_geometry_v1/reports/20261228_proof/math.md) · [4093 维数值核对](../../experiments/20261228_coordinate_geometry_v1/reports/20261228_proof/review.md) · [上机前提和取舍](../../experiments/20261228_coordinate_geometry_v1/reports/20261228_proof/decision.md)

**保留原有两份 A 与按位置展开的读法。** 每次收盘仍用当时已有的同周期历史，最多 512 根，保存长度、首开、尺度和 4093 个学习值。时价旋转、稳定路径、相邻信息、正交折叠和转置展开保留。作为整体已证明能读出大量逐价信息。允许后续从零训练，原权重只在需要相同价格内容作比较时取用。

**停止这份联合配方。** 两个种子的 32 根人工缩小模型同批学习逐价、距离和走势关系，所教关系都改善，但换题只增加 0.52 和 1.05 个百分点，且均有区段价格误差超过预定上限。39,681 个真实训练窗只做算术。固定时间格有覆盖缺口，单纯改成刚好对齐的范围也不足以解决问题。旧的冻结分区写入建议撤回，不追加固定跨度。

**值得验证的是另一件事。** 保存一份价格信息相同的记录，通过改变最后写入方向，能否在未教过的时间范围、背景和品种上更好地比较行情。4093 维合成代数检查发现，日常回读精度高，微小共同响应仍可能被数值误差淹没。随机变换本身也能产生交互。建议在 GPU 先核对旧价格与真实单档变化，再依据事前判据决定是否只学习写入。没有发布新 GPU 代码、启动训练或打开最终留出。只改善最后写法不能算前段注意力的进步。

<a name="path-context"></a>

## 第 165、166 步｜冻结写入原提案，已由第 167 至 169 步取代

[价区单用筛查](../../experiments/20261228_price_overlap_v1/reports/20261228_screen/review.md) · [数学与存储代价](../../experiments/20261228_price_overlap_v1/reports/20261228_screen/method.md) · [过程与背景复核](../../experiments/20261228_path_context_v1/reports/20261228_screen/review.md) · [沪镍实例](../../experiments/20261228_path_context_v1/reports/20261228_screen/example.png) · [下次 GPU 设计](../../experiments/20261228_path_context_v1/reports/20261228_screen/decision.md)

**冻结两份已训练 A，保留原价格能力。** 希望同一个向量既能还原历史，又能在换问题后更直接地表达早晚关系。只看价区会抹掉出现次序。在同一批 39,681 个真实训练满窗中，单独价区的复杂题量不足。加入格内时序后，末 64、128、512 根分别有 5,409、9,983、10,066 窗连最佳单项乘法也漏掉一成以上。数据筛查通过。

**人工写入验证有收益也有反例。** 两个种子换题各提高 3.63 和 5.08 个百分点，仍落后原价均值规则。原样价区误差比答零更高。保价要求完全相同的响应，多存 6.25%。尚未在真实权重上验证。

**当时的建议已撤回。** 在同一份向量保存前加入关系写入。保持价格逐位回放，比较同预算的仿射读取、相加写入和价区单项。新题用换跨度、换品种、换早段即翻转的自然行情。若只学会所教公式，保留原方案。暂未发布 GPU 版，未安排训练、晋升或独立留出。

<a name="prediction-fixed-budget"></a>

## 第 164 步已结案，能按位置找回历史，直接检索仍会混淆复杂走势

[七层复核报告](../../experiments/20261228_seven_layer_gpu_v3/reports/20261228_review_740faffc/review.md) · [四种行情对照图](../../experiments/20261228_seven_layer_gpu_v3/reports/20261228_review_740faffc/order.png) · [原结论](../../experiments/20261228_seven_layer_gpu_v3/reports/20261228_review_740faffc/summary.json) · [证据与缺口](../../experiments/20261228_seven_layer_gpu_v3/reports/20261228_review_740faffc/execution.json)

**保留已训练的价格模型和简化读取方式。** 三路父模型冻结。两份 A 在 14,110 个一分钟窗口上逐根四价合格率为 99.92% 和 99.89%。只用 4,093 个学习值，借原写入矩阵按位置展开和两个共享方向，6,005 组影线交换题八问全对 5,974 和 5,960 组。指定早晚区间的高低比较也通过。它能为新问题提供事实，尚未证明会自主选择参照和组织关系。

**复杂行情暴露出检索的局限。** 437 段收涨但先高后低的自然行情，两份 A 借位置读取全部答对。直接以向量余弦找相同先后的参考，全库排序概率仅 39.91% 和 39.63%。限制同向跨品种后为 54.21% 和 54.56%。独立读头限制拟合强度后整窗四格均权准确率约 81%，未训练同构初值也能达到。不能据此宣称价格训练让通用语义自然涌现。

**条件预测结案。** 固定步数后，增加预测时点缓解了小库长训时的过拟合。价格尺度对波动有用，仅 874-A 的带尺度线性波动读法单路通过。18 项主判无一在两个 A 上同时证明增量。结束本配方，保留预测作为条件用途。开发行情已复用，最终留出未开，完整资产离机核验仍开放。

下一步先检验一种关系能否从保存的内容直接迁移到未教过的跨度和品种。纳入局部与全窗结论相反、多次回撤与相近极值。把先读出局部价格再由程序求关系当成强对照，防止把后处理算成编码器的能力。未安排新训练。

<a name="matched-explanation"></a>

### 第 164 步原方案与同预算对照

[AutoDL 命令](../../experiments/20261228_seven_layer_gpu_v3/reports/20261228_delivery/autodl.md) · [审查](../../experiments/20261228_seven_layer_gpu_v3/reports/20261228_delivery/review.md) · [判据](../../experiments/20261228_seven_layer_gpu_v3/DECISION.md) · [核验记录](../../experiments/20261228_seven_layer_gpu_v3/reports/20261228_delivery/execution.json)

冻结 873-A、873-B、874-A，仍做四项历史验证。保留按三档各 16 遍训练、按校准前段选轮的结果。下一分钟原三档各更新 48、1,248、9,216 次。为了分清样本与训练预算，增加下面的对照。

| 问题 | 下一分钟举例 |
|---|---|
| 更多不同历史有用吗 | 固定步数，把 1,370 道不重叠题换成 39,442 道，历史和标签一起增加 |
| 同一段行情多问几次有用吗 | 历史覆盖都固定在 20,194,304 根，预测时点从 39,442 增到 278,002。到完整大档 294,505 题还会增加边缘行情，另报 |
| 同一批题多练有用吗 | 每个库分别看第 48、576、2,304、9,216 步。第 48 步仅看早期，从第 576 步起所有库的题都训练过 |

预测 1、5、15 分钟分别按大档实际批次对齐，包含尾批。固定步曲线只用于诊断，报告相同开发题上相对自身、原价和未训练初值的变化。原大档 18 个主判断仍按双 A 独立判定。只训练预测读头，合计 2,668,000 次优化器更新，原模型更新为零。[同预算结果与区间](../../experiments/20261228_seven_layer_gpu_v3/reports/20261228_review_740faffc/effects.csv)。

<a name="order-interaction"></a>

### 第 164 步并行推演｜怎样让历史关系有学习动力，同时保护已还原的四价

[数学推导与保价条件](../../experiments/20261228_order_interaction_v1/reports/20261228_audit/method.md) · [出题与捷径](../../experiments/20261228_order_interaction_v1/reports/20261228_audit/review.md) · [配对结论和进一步设想](../../experiments/20261228_order_dependence_v1/reports/20261228_control/review.md)

**结束用自然排列概率教远近关系的提案。** 同价回返的两趟可以调换先后，分别改较早和近期，可检验保存内容是否只把两处简单相加。在原训练期的 512 根配对子集中，按振幅猜两处顺序的得分是 68.95%，与同品种同一 28 日块的另一母窗搭配还有 67.59%。差值区间含零。64、128、512 根的逐价顺序关联均未达到预定的跨时期复现要求。

保留四格检查。若要教模型记住实际关系，可让所有排列合法，用同一问题直接从每份内容读出两处先后是否一致。加性记录的四格平均对数损失有下界，简单相乘仍可过关。未确认跨品种语义迁移。可撤销写入的合成位宽核验约需多一半存储，未改变父模型或现有记录。无新增训练或 GPU 计划。

<a name="structure-evidence"></a>

### 第 164 步并行检查｜价格能还原，能否推出向量懂得行情结构

[原架构内的数学反例](../../experiments/20261228_price_identity_v1/reports/20261228_proof/review.md) · [训练期题目检查与跨品种验证设计](../../experiments/20261228_structure_evidence_v1/reports/20261228_screen/review.md)

原模型的两项价格误差保护四价及每根高、低、收相对开盘的位置。构造两套合法参数，让注意力贡献为零，仍能读回逐价，同时对同一个查询选出不同的相似行情。这排除了必然性。三份真实权重的结果见[第 164 步开发复核](#prediction-fixed-budget)。

训练期 20,107 个合格窗口只看八段收盘均值，按净方向和高低先后四格均权能答对 82.23%。同一末尾的短长相对位置在 13,802 / 39,681 窗中相反，但这个位置题打乱旧历史也能答对。两项只检查题目，不是开发成绩。下一项值得验证的是跨品种比较近期走法在整段中的作用，局部和整窗判断一致、分歧的样本都要保留。尚未采集独立盲评，不增加 GPU 队列。

<a name="prediction-curves"></a>

## 已纳入第 164 步｜第 163 步，预测读头多看历史后，开发期误差还会下降吗

[操作命令](../../experiments/20261228_seven_layer_gpu_v2/reports/20261228_delivery/autodl.md) · [上机审查](../../experiments/20261228_seven_layer_gpu_v2/reports/20261228_delivery/review.md) · [事前判据](../../experiments/20261228_seven_layer_gpu_v2/DECISION.md) · [证据](../../experiments/20261228_seven_layer_gpu_v2/reports/20261228_delivery/execution.json)

**上卡前复审建议先补训练预算对照。** [逐项审计和人工反例](../../experiments/20261228_seven_layer_gpu_v2/reports/20261228_budget_audit/review.md) · [复算记录](../../experiments/20261228_seven_layer_gpu_v2/reports/20261228_budget_audit/execution.json)。第二版已封存，尚无真实运行结果。以下结论收窄此前对样本规模曲线的解释，不改变原判据。

- 三档下一分钟分别训练 1,370、39,442、294,505 个窗口。各跑 16 遍，对应 48、1,248、9,216 次更新。相同步数记录只看校准误差，不能从现有开发预测拆出多练的收益。中到大档去重输入增加 4.92%，主要增加预测时点。
- 三份权重、前四项历史判断、同档预测对照和大档 18 个主判断保留。未发现跨分区历史或标签重叠。所有品种按同一时间轴分段，两个 A 独立判断。开发期已复用，最终留出封存。
- 要问扩库有无帮助，应在相同更新数、相同批量序列、同一批开发题上比不同库，再固定库看训练进度。三档选轮曲线另报。此项在第二版未实施，第 164 步已独立补齐。

<a name="seven-layer-gpu"></a>

## 已纳入第 163 步｜第 162 步，能还原的价格向量，也能用来判断下一分钟吗

[离线核验与运行](../../experiments/20261228_seven_layer_gpu_v1/reports/20261228_delivery/autodl.md) · [审查与反例](../../experiments/20261228_seven_layer_gpu_v1/reports/20261228_delivery/review.md) · [七项判据](../../experiments/20261228_seven_layer_gpu_v1/DECISION.md) · [核验记录](../../experiments/20261228_seven_layer_gpu_v1/reports/20261228_delivery/execution.json)

**原七层版由第 163 步接替。** 冻结 873-A、873-B、874-A，保留原价解码、原写入矩阵读序、独立线性读取和全库检索的判据。单独问三个下游问题，下一分钟涨平跌的概率、下一分钟收盘价和未来十五分钟波动。额外报告五、十五分钟的方向和收盘。预测成绩不影响前四项。

1. 在 2022 年第四季度构建近邻库和受约束的线性读头，另用末段检查样本内拟合。开发期不更新。只用学习向量、额外提供尺度和只用尺度分别报告。
2. 先给 2023–2024 年全部 14,110 窗写预测，三份权重的结果全部核验后才评分。连续 1、5、15 分钟分别有 14,040、13,480、11,628 窗可核对。未来价格不跨休市、无效栏和换月。
3. 同窗比较原始相对四价、近期统计、初值、乱序和朴素对照。两个 A 均须胜过指定对照，B 只查敏感性。通过仅支持下游独立确认，最终留出继续封存。

本地人工测试和地址核对通过，真实预测能力待验证。本版未上机，原小库改为后续参照。

<a name="blind-audit"></a>

## 已纳入第 162 步｜第 161 步，独立读头有没有记题，原价筛选有没有替向量做选择

[预检与运行](../../experiments/20261227_address_transfer_gpu_v5/reports/20261227_pre_gpu/autodl.md) · [复查和证据](../../experiments/20261227_address_transfer_gpu_v5/reports/20261227_pre_gpu/review.md) · [判据](../../experiments/20261227_address_transfer_gpu_v5/DECISION.md) · [代码](../../experiments/20261227_address_transfer_gpu_v5/README.md)

**第五版已由七层验证接替。** 第三项增加按时间留出和更强收缩的独立读头，第四项先对全部 1,373 个向量打分。保留原判断。人工随机输入能被宽读头记住，旧筛选距离单独可得 52.19%。真实向量的增益待验证。 四类等权。两个 A 都必须在更严格的检查中胜过规定对照，才支持对应的额外价值。即便通过也只说明所测的历史关系。第四版在人工集成测试中缺少两种对照，已单独封存。

三份权重与开发样本不变，先做无卡核验。真实执行由用户在 AutoDL 启动，保留原 4,433 窗分数和不按价格预筛的 7,046 窗分数。最终留出仍封存。

**预测资格核对已纳入第 162 步。** [短期预测样本资格与对照建议](../../experiments/20261227_address_transfer_gpu_v5/reports/20261228_future_support/review.md)（N06、F11）。当前窗口有 14,040 个可核对下一分钟收盘。仅照抄当前收盘就有 51.45% 落在一档以内。第五版不含预测，四项历史验证的判据不变。

<a name="joint-transfer-gpu"></a>

## 已被第 161 步纳入｜第 160 步，一次核对能否还原、独立使用和直接比较

[代码](../../experiments/20261227_address_transfer_gpu_v3/README.md) · [判据](../../experiments/20261227_address_transfer_gpu_v3/DECISION.md) · [复查与题量](../../experiments/20261227_address_transfer_gpu_v3/reports/20261227_delivery/review.md) · [离线包操作](../../experiments/20261227_address_transfer_gpu_v3/reports/20261227_delivery/autodl.md)

**第三版未运行。** 两个 A 和一个 B 各自复用同一批向量。保留六层解码重放和按位置展开。独立读头从校准窗学一个线性函数，判断整窗最高点和最低点谁先出现。另一路只用原向量的余弦给跨品种候选排序。新增两路在取得向量后都不用原写入矩阵，分别与未训练初值和价格对照比较。

只按涨跌猜先后可猜中 7,046 窗里的 6,197 窗。四类等权后该策略为 50%。两个新增主分共用有正反候选的 4,433 个自然窗，准确率和排序概率要分别解释。原 6,005 组影线交换题照旧。尚未上卡，不能提前下模型结论。

<a name="address-transfer-gpu"></a>

## 未上机，已被第 160 步纳入｜第 159 步，冻结原模型，检查指定位置的高低顺序能否直接读出来

[正式代码](../../experiments/20261227_address_transfer_gpu_v2/README.md) · [事前判据](../../experiments/20261227_address_transfer_gpu_v2/DECISION.md) · [逐项审查](../../experiments/20261227_address_transfer_gpu_v2/reports/20261227_delivery/review.md) · [AutoDL 命令](../../experiments/20261227_address_transfer_gpu_v2/reports/20261227_delivery/autodl.md)

**价格还原已经很准。现在要查的是，能否跳过原来的六层解码器，直接用保存的向量比较两段行情。** 只读 873-A、874-A、873-B 的第 17,661 步，前两份各自需要通过。用原写入矩阵按位置展开向量里的 4,093 个学习值。只在历史中间段学习比较相邻最高价与最低价，随后把同一读法用到首尾，检查交换影线和更换早段行情能否分别改变答案。

校准区实际有 1,724 个满窗，保留 1,373 窗拟合预算。826 个校准自检窗有 669 个与拟合共窗，只验证原价链路。开发区 14,110 窗不拟合，6,005 个母窗每窗八项都对才记为成功。另看自然行情中早晚交叉比较。位置由题目给定，不能推出自主找到关键行情。

独立修正版已推送，前版模拟测试绑定错误已记录。离线包已在空目录复测，尚未执行真实模型。用户在原机依次核对三包、预检，核对估时后单独启动。原价对照失败就停，两个 A 各自判断，B 仅补充。无自动训练、晋升或开启最终留出。

<a name="address-transfer"></a>

## 已复核｜第 158 步，找出不同历史区间里哪根更高、哪根更低

[人工对照与推导](../../experiments/20261227_address_transfer_v1/reports/20261227_cpu/review.md) · [本地事前约定](../../experiments/20261227_address_transfer_v1/README.md) · [建议的一次冻结验证](../../experiments/20261227_address_transfer_v1/reports/20261227_cpu/gpu.md)

**按位置读取通过本地筛查。两份人工价格小模型跳过六层解码，在同一批 512 组两段顺序题分别全对 493、496 组。真实 512 根只查训练区价格算术，真实模型未换读法，尚无语义晋升。** 上轮整窗拼地址的读头连原价对照也失败。本次用原写入矩阵转置按位置取行，只在中间学习相邻两根价格谁更高。测试首尾两段，原样与三种影线交换共八项判断都对才给分。人工模型训练前全对 5、20 组，完整解码后计算全对 494、493 组。没有证明两种读法等价。

保留三份正式权重、4096 维记录和原价格解码器。建议一次冻结验证，主判只用写入矩阵和两个共用比较方向读取局部高低顺序，另测同一读法能否利用不同历史。未安排真实运行，不改主干或追加损失。 真实训练区的一分钟自然背景题只比较收盘极值也能答对约 86% 的整组题，因此保留开收不变的影线交换，另查改变历史与近期后答案是否跟着变。原异常位置和价格口径不动。没有新 GPU 入口，不开启最终留出。

<a name="frozen-price-diagnosis"></a>

## 已复核｜第 157 步，价格找得回，结构还难直接读出

[复核与图表](../../experiments/20261227_frozen_price_diagnosis_v1/reports/20261227_review_32be12cb/review.md) · [事前判读](../../experiments/20261227_frozen_price_diagnosis_v1/DECISION.md) · [工程交付](../../experiments/20261227_frozen_price_diagnosis_v1/reports/20261227_delivery/review.md)

**保留原模型，结束这轮冻结诊断。** 873-A、873-B、874-A 的训练和开发行情在三个周期分别都以第 464、76、512 根最易出错。同一根换位也能改变误差。配对比较没有检出两个 A 种子一致的价格泛化恶化，873-B 有小幅落差。按有效报价档取整能解释大部分转折误报，也会增加漏报，原始分数不改。

对一万多段一分钟开发行情，先解码再按价格求高低点先后，四格等权准确率约 99%。直接以两层网络读取同一向量的学习内容约 76%，低于未训练初值。更难的双位置问题连原始相对价格对照也没有通过。保留价格模型与原评分。先研究给定位置能否在原始价格上读出局部事实，再用同一道题判断向量是否提供额外帮助。没有新训练排队。 原始权重仍在服务器，完整包离机未核。874-B 仍中断，不选初值，不开启最终留出。

<a name="write-start-stability"></a>

## 已封存｜逐价记忆三路完成，874-B 中断

[修正原理](../../experiments/20261225_write_start_gpu_v2/DECISION.md) · [故障初查](../../experiments/20261225_write_start_gpu_v2/reports/20261225_delivery/review.md) · [CUDA 回放复核](../../experiments/20261225_write_start_gpu_v2/reports/20261225_preflight_74e0a312/review.md) · [AutoDL 操作](../../experiments/20261225_write_start_gpu_v2/reports/20261225_delivery/autodl.md)

**原版 873 A 第 727 步的非有限梯度已定位到解码器第一层路径注意力反向计算。修正版本同批通过，临时回放至第 768 步，四路预检通过。** 第 512 步断点只用于回放。同权重同批次下，含异常梯度的参数张量从 101 个降到 0 个。

[三路开发复核](../../experiments/20261225_write_start_gpu_v2/reports/20261226_partial_40903370/review.md) · [512 个位置的误差分布](../../experiments/20261225_write_start_gpu_v2/reports/20261226_partial_40903370/positions.svg) · [前次 873 初读](../../experiments/20261225_write_start_gpu_v2/reports/20261226_seed873_interim/review.md)

**保留单份记录高精度还原历史的成果，原验收未通过。** 873-A、873-B、874-A 都完成 17,661 步。两个 A 的一分钟逐根四价半基点通过率为 99.9194% 和 99.8895%。三路一档影线响应都过线。未取整转折误报集中在相邻收盘持平处，九种视角均未达线。先恢复价格能找回两段极值，直接读取两段先后是否一致仍接近随机。事后发现每路有跨周期重复的薄弱位置，暂不能归因于具体层。

**本轮已按用户决定封存，暂不下载原权重。** [归档与补训说明](../../experiments/20261225_write_start_gpu_v2/reports/20261226_retrain_archive/review.md) · [校验清单](../../experiments/20261225_write_start_gpu_v2/reports/20261226_retrain_archive/manifest.json)。保留正式源代码、配方、三路结果及 874-B 的中断记录。本机私有档案 `artifacts/babel-write-start-v2-20261226-archive.zip` 还保存原行情输入缓存和回传小包。解压复核通过。原服务器的权重与断点未离机核验，本档案不能直接恢复原模型。

874-B 因欠费中断，日志到第 4,320 步，断点清单指向第 4,096 步。873-B 整体误差较 A 高 7.96%，最早 64 根高 37.56%，已无法满足两种子各自通过的替换条件。保留现场，无自动续训、不选模型、不解封留出。原预检依赖前版故障断点，正式训练从零开始。若原机丢失，以独立新版本准备从零补训，重做新机预检。

<a name="scale-history-screen"></a>

### 结构与自监督｜保留现有架构，按问题使用价格尺度

[原理与结论](KLINE_SCALE_HISTORY.md) · [事前标准](../../experiments/20261226_scale_history_v2/README.md) · [两个人工种子和行情算术](../../experiments/20261226_scale_history_v2/reports/20261226_cpu/review.md)

**停止按累计波动回看的辅助回传方案。** 保留原 4096 维记录和原解码器。1、5、15 分钟训练区只做算术。两组 32 根人工模型里，冻结的价格内容配合真实尺度可直接估计部分新问题。新任务回传后两类换题误差均上升。未确认真实模型的语义能力。沿用上次的价格保护、换题与反例检查，搁置新增关系写入层。真实训练的三路结果见[当前进度](#write-start-stability)，不新增 GPU 任务。

<a name="price-context-screen"></a>

### 并行研究｜用当前价回看同一份历史

[架构与自监督推演](KLINE_PRICE_CONTEXT.md) · [同期成交与历史背景](../../experiments/20261226_context_activity_v1/reports/20261226_local/review.md) · [按价格找历史的出题检查](../../experiments/20261226_price_revisit_v1/reports/20261226_local/review.md)

**保留原价格主干、单个 4096 维状态与原解码器。** 新设想只动保存前的写入，让当前价能关联到过去相同价位的经历。训练区 39,681 个一分钟满窗中，成交对照只留下近处信号。远端能构造 1,376 组四格反例，但区间包含可直接用三价计算，不能作为语义验收。两项均为训练区算术和人工反例，未运行模型。四路的原判据保留，见[三路结果](#write-start-stability)。新的约束写入仍缺实际精度、有效移动和迁移证据，未安排训练。

<a name="write-start-gpu"></a>

## 原对照｜只改变写入矩阵的起点，核对长历史逐价还原

[模型与训练](../../experiments/20261224_write_start_gpu_v1/README.md) · [事前判据](../../experiments/20261224_write_start_gpu_v1/DECISION.md) · [交付复核](../../experiments/20261224_write_start_gpu_v1/reports/20261224_delivery/review.md) · [AutoDL 离线操作](../../experiments/20261224_write_start_gpu_v1/reports/20261224_delivery/autodl.md)

**原版已中断，仅保留为故障证据和研究协议。** 同种子共用编码器初值和训练样本。A 从随机正交投影开始，B 用同一批 96 个训练满窗选择六级写入方向。写入与展开共享这六张矩阵。所有参数从第一步起正常学习。

- 每次收盘读同周期最近 1 至 512 根。只保存一个 4096 维向量，含长度、首开、尺度和 4093 个学习数。两组都只学习逐价和根内高低收相对开盘的差值。八轮、每路 17,661 步。两种子共四路。预检实测成本，正式运行另行启动。
- 两个种子分别在 14,110 个一分钟满窗上判断。平均价格误差须至少下降 10%，配对重抽下界为正且远近端、单档响应和峰谷保护不失守。绝对能力仍沿用 648 窗的独立判据。
- 冻结后再读先后。给定地址的开发母窗有 6,005 个，固定地址仅 85 个，后者只描述。校准、开发和最终留出严格区分。已收到三路开发汇总，见[当前进度](#write-start-stability)。

<a name="write-start-training"></a>

## 前置证据｜长窗价格记忆值得上 GPU 验证

[完整结果](../../experiments/20261224_write_start_v1/reports/20261224_cpu/review.md) · [GPU 对照建议](../../experiments/20261224_write_start_v1/reports/20261224_cpu/gpu.md) · [事前判据](../../experiments/20261224_write_start_v1/README.md) · [固定架构](#memory-return-query)

**唯一选择是整窗写入的六级投影怎样起步。** 保留普通时价注意力、路径与邻近取值、整窗共同写入和独立解码。两组按相同规则观察训练母窗，随机组保持原投影，样本组先保留这批隐藏表能量最大的方向。所有矩阵随后正常训练，监督仍为逐根四价和相对开盘的高低收。合成筛选双种子通过。该合成研究已结案，后续正式实现见[写入初值正式对照](#write-start-gpu)。

- 完整 512 根、4096 维、4336 万参数，只用人工数据做初始计算。对一根上影加一档、另一根减一档，写入后保留的变化平方长度从 1.55% / 1.59% 到 96.91% / 97.04%。高保留下仍有初始损失更大的例子，梯度也更大。这个数字不能当成价格还原率。
- 实际训练的是 64 根人工行情，四路各 2048 步。样本组末步逐价平均误差下降 35.22% / 15.34%，近远端均改善。要求四价全部小于半模拟档，在 32768 根里分别只多通过 5 和 20 根。
- 固定全部开收和两段极值，分别翻转早晚两段的高低先后。问两段先后是否一致。解码后 384 组各自四种行情的位置都对。直接用线性读取时四路都只有 0 组全对。没有直接语义收益证据。
- tqdata_2015 训练区只做数组算术。39681 个不重叠一分钟长窗里 15586 个能在两端选到合法交换段，指定两个固定位置只有 210 个。选择地址、回答给定地址和自己发现关键位置须分开。未给真实行情运行模型。

**停止本地同配方变体。** 下一项只建议做两组等预算的 512 根价格学习验证。真实报价是否达标与初始化是否有效各自判定。顺序留作冻结后的独立诊断，不用它训练编码器，不恢复此前辅助配方。

<a name="price-interaction-training"></a>

## 之前的训练结论｜逐价还原能支持关系计算，直接读取还要另验

[首批三组对照](../../experiments/20261224_price_interaction_v1/reports/20261224_cpu/review.md) · [四组独立补验](../../experiments/20261224_auxiliary_ceiling_v1/reports/20261224_cpu/review.md) · [固定的架构](#memory-return-query)

**架构先固定，保留价格还原作为主任务。** 此次只在本机 CPU 用 16 根人工 K 线、128 维记录验证训练方式。固定普通查询、时间与价格二维旋转、路径注意力、全窗联合写入及独立解码。没有运行真实长窗模型。先后两批合计 14 路，每路 2048 步。同批同种子的初值、行情顺序、预热和评测相同。

给同一段行情中的两根分别改变影线，交叉组成四段。每段独立保存。若第二根抬高后能否刷新全段最高价取决于第一根，模型就需要处理两处共同影响。训练时除逐价误差外，比较仅增加区间价格题、再强调联合变化两种方式。测试时丢掉训练头，换跨度、换读取，再问高低点谁先到。

两种子的新样本上，只练逐价，把向量还原成价格再计算，联合变化相对平方误差小于 0.001。直接线性读取约为 1，与忽略共同影响接近。强化联合作用可降低直接读取误差，代价是逐根报价变差。预热后的固定系数没有稳住辅助梯度。为定位代价，只补验一次单向上限。

限幅后每根四价均在半模拟档内的比例回到 99.89% / 99.84%，直接读取误差为 0.527 / 0.486。首尾各四根连续价格误差仍越过原保护线，高低点先后增益没有达到 2 个百分点。**只保留限幅能缓解代价的机制证据。停止这组调权，不采用现有辅助配方，不启动 GPU。**

后续[写入初始化检查](#write-start-training)已核对试题在起点、终点、高低范围与趋势线索配平后还需要辨认先后。保留四种组合检查加性捷径。可由价格计算、向量直接可读、换用途仍有增益要分开判断。

<a name="memory-return-query"></a>

## 固定的架构与唯一的查询对照｜让模型在保存前读一次自己的记忆

[完整架构与可复算的数学推导](KLINE_RETURN_QUERY.md) · [原联合投影](#joint-window-write) · [真实长窗的影线响应](#price-geometry-review)

每次收盘仍只保存一个 4096 维向量。普通时价 Transformer 先看整窗再写入。保留一个等参数候选，先试写一次，再用展开的草稿生成最后一层的问题，原表仍提供键和值。解码器拿不到草稿、原始行情或编码器特征。六次线性降维只是同一个写入矩阵的参数分解，不能据此认定学出了从轮廓到细节的层级。

直接用宽注意力有可反解的参数，也有两根影线在 FP32 中合并的例子。在 511 组配平变化上，手工指定的两套读法都能从原表补回细节。让末根得到新关系，可能只把其他行已有的答案搬了过来。保持逐根价格读法不变，舍去一个不同方向就能翻转哪种查询的整份向量更容易线性读出该关系。**这里只证明表达边界，未训练。**

暂停单独新增 4096 宽记忆网络。后续若比较架构，只改变查询来源，同时核对局部和远端价格、转折与误报、全向量对未教关系的可读性。只有末行改善就不采纳。原分区训练继续暂停，不启动 GPU。

<a name="joint-window-write"></a>

## 写入机制参照｜让整张行情共同写入一个向量

[交互图，观察两根影线怎样被保留或抹掉](KLINE_JOINT_WRITE.html) · [架构、容量与可复算推导](KLINE_JOINT_WRITE.md) · [原逐位置证据](#price-scale-context) · [此前整窗结果](#price-geometry-review)

撤回每根七维与全窗 509 维作为默认分配的决定。只读 502 维的训练提案及相应梯度保护暂停。保留逐位置参照，整窗联合投影作为待比较候选。 原提案及其前提仍可追溯，未据此训练。

保留连续相对四价、时价旋转、路径与相邻取值、全窗重读和独立解码。新候选在压缩前学习全窗时间组合，六次降维，用同一批矩阵的转置展开。每次收盘保留长度、首开、单位和 4093 个学习数。最后八行是中间形状。若时间变换退化为排列，仍有固定分组风险。

整窗联合投影可表达逐根四价与顺序关系，也能发生影线碰撞。仅核对数学构造，尚无新模型结果。 同一主干、同样存储下，整窗联合投影能否同时保住逐根、远端与转折，并让简单读者更容易复用未教过的历史关系？ 依据同时覆盖多种行情的同条件比较决定去留，暂不更改训练协议或启动 GPU。

<a name="general-training"></a>

## 已暂停的训练提案｜逐根读价、画出缩略图、读出前后组合

[完整任务与数学推导](KLINE_GENERAL_TRAINING.md) · [当时依赖的架构](#general-architecture) · [真实价格复核](#price-geometry-review) · [此前的区间训练](#interval-gradient)

沿用同一份 4096 维记录。同一次更新里逐根还原、直接重画多尺度价格、直接读取前后两段组合。 价格解码器读完整记录，两个辅助问题只从整窗共有特征的后 502 个数做一次线性读取。辅助梯度能进入编码器，不能直接改价格解码器或七个逐位置投影列，共用主干仍可能影响价格。

同一组配平构造里，局部加性读法无法恢复两段乘积，现有结构有表达能力，固定位置的非线性计算也能解。没有实训增益结论。 在逐根四价、远端、单档与转折保护下，直接教前后组合能否比同预算分开教各段，更便于简单读者在未教过的历史关系上复用？ 只让价格回传作为自然学习参照。另两组用相同缩略图问题，最后 228 个输出分别读相邻两段自身或其组合。只有已教题改善不算跨用途进步。

保留价格参照、分开观察和联合观察的同预算训练提案。未锁正式协议，不上 GPU。 正式决策以前先在训练区核对目标覆盖、局部与固定位置捷径和对照余量，再锁定预算、价格保护与迁移要求。没有启动新实验或打开留出。

<a name="general-architecture"></a>

## 此前的分区架构提案｜先看完整段，再把每一根放回它的背景

[展开架构图，切换 1 至 512 根](KLINE_GENERAL_ARCHITECTURE.html) · [完整推导、证据与参数](KLINE_GENERAL_ARCHITECTURE.md) · [真实训练的长窗问题](#price-geometry-review) · [上一轮人工与算术依据](#reciprocal-attention)

每次收盘取最近至多 512 根同周期四价。每根都能看完整段，用时间和价格定位，把两处之间的经历纳入打分，再带着背景重读。把已经交互过的同一张特征表写成 4096 个数，包含 3 项元数据、509 个全窗共有特征和每位置 7 个差异。独立解码器只读这份记录。详读的机会保留给每个位置，不按注意力大小提前删除。

一份向量可以同时表达逐根四价和依赖次序的全局特征。只靠还原仍允许退化成逐根编码。任意指定的一对可辨，不等于一套参数已能理解各类盘面。 旧汇总反例只限制用平均值排除整段历史的做法。保留原来逐根读价、按背景查找和多跨度价格监督的证据范围。

保留共用时价与路径注意力、逐位置写入和独立解码作为一套设计。停止按个别盘面加专用模块，不发布训练。 与同容量、读价同样准的逐根参照相比，同一编码器能否让同样简单的读法在未教过的历史关系上更好地使用上下文？ 下一次决策看跨行情的整体证据，同时核对一档影线、远近位置以及转折漏报与误报。本次只完成数学推演和尺寸复核，未运行新模型，训练协议未锁，最终留出封存。

<a name="reciprocal-attention"></a>

## 此前架构判断｜整体印象可以指导回看，能否跳过还要核实

[拖动窗口看一档报价怎样被平均掉](../../experiments/20261224_reciprocal_attention_v1/reports/20261224_cpu/explore.html) · [推导与证据](../../experiments/20261224_reciprocal_attention_v1/reports/20261224_cpu/review.md) · [事前判据](../../experiments/20261224_reciprocal_attention_v1/README.md) · [复算](../../experiments/20261224_reciprocal_attention_v1/reports/20261224_cpu/crosscheck.json)

只用人工短段高低价更新汇总层。四份底座均通过 96 组一档交换和上下倒置，直接按段记高低也全对。按注意力总量选分支仅通过 38 至 39 组。 逐根价格由旧人工底座和仿射读取提供，新的八个参数只学习价格汇总。强干预下 J 两种子仍有 385 和 584 根至少一价超出半档容差，每份共 196,608 根。理想输入反例说明，哪怕价格都还原准确，用注意力均值提前结束查找也会遗漏罕见触价。

保留逐根证据、事后按区间读取与聚合价格监督的迁移证据。关闭为高低定位单独增加可学习汇总层的方案，不上 GPU。 保留时价旋转、路径注意力、末端回看和按位置写入作为参照。真实训练区另做同题算术，八组高低点能概括全窗，但指定跨界的 64 根后，超过三分之一的配对片段缺至少一侧候选。尚无自主语义结论，不开留出。若重开，优先查同高低、同先后下的不同过程能否通过同一份向量以更少读取准确区分。

<a name="shared-query"></a>

## 此前架构判断｜让印象指导回看，逐根证据要能保留

[同段行情切换读法](../../experiments/20261224_shared_query_v1/reports/20261224_cpu/explore.html) · [数学推导和同印象反例](../../experiments/20261224_shared_query_v1/reports/20261224_cpu/review.md) · [事前方案](../../experiments/20261224_shared_query_v1/README.md) · [同题复核](../../experiments/20261224_shared_query_v1/reports/20261224_cpu/crosscheck.json)

训练区 1 分钟 12,060 窗，第一眼只读 128 字节。相对固定方向，凭初步印象选细节使整窗四价均方误差下降 7.68%，但先后与位置联合命中在 64 根下降 3.09 个百分点，在 128 根下降 2.27 个百分点。 两种长度的净损失主要在先后正确但位置偏远。完整记录靠另存的价格余量和低位补偿，精读取整后零错误。这属于存储精度核对，没有执行神经模型。

保留印象可指导读取的证据，停止按价格能量筛掉其余逐根细节的方案。本轮不进入 GPU。 同一份印象可以对应两次先后相反的冲高。若重开，只追问完整向量能否靠逐根证据分开这两种情况，以及直接读取相对还原后计算多提供了什么。时价旋转、路径注意力和按位置写入保留为架构参照，未新增训练或开启留出。

<a name="first-read"></a>

## 此前架构判断｜先看完整张图，再追问某一段

[同一对行情切换三种读法](../../experiments/20261224_first_read_v1/reports/20261224_cpu/explore.html) · [对照与数学依据](../../experiments/20261224_first_read_v1/reports/20261224_cpu/review.md) · [事前协议](../../experiments/20261224_first_read_v1/README.md) · [分组复核](../../experiments/20261224_first_read_v1/reports/20261224_cpu/crosscheck.json)

1 分钟的 12,060 个整窗，每窗先读 128 字节。按内容选方向相对固定投影使四价均方误差降低 11.76%。相反顺序配对中，先后与位置联合命中在 64 根提高 2.87 个百分点，128 根下降 3.39 个百分点。 128 根的退步集中于高低点位置，单问先后仍有改善。精读依靠另外保存在同一记录中的价格余量。按内容选在 1 分钟的最大误差低于最小静态报价档的 0.05 倍，仍有约 1.12% 的价格字段未回到原文件末位。

保留提问前概括整窗和等字节核对。精读未达原报价存储单位零错误，本次按能量选方向的方案结案，不进入 GPU。 后续若继续，先核实仅靠已保存的初步印象，能否在无需额外地址的情况下决定剩余信息的读取方向。如果只知道波动大小，最优线性读取方向不随之改变。原时价旋转、路径注意力和位置写入保留为参照。本轮只做训练区算术。

<a name="protected-context"></a>

## 此前架构判断｜读得出背景，补价时用上了吗

[直接比较](../../experiments/20261224_protected_context_v1/reports/20261224_cpu/explore.html) · [完整报告与数学核对](../../experiments/20261224_protected_context_v1/reports/20261224_cpu/review.md) · [事前判断](../../experiments/20261224_protected_context_v1/README.md) · [复算](../../experiments/20261224_protected_context_v1/reports/20261224_cpu/crosscheck.json)

同一份记录用固定出口读价，两种子保留了人工反常位置的四价命中。切换题带背景训练命中 251 和 249 个，仅局部训练命中 252 和 250 个，简单算术全中 256 个。真实训练区 1 分钟控制幅度等因素后，相邻方向只让单根补价误差再降 0.061%。 变幅长窗把后段换成别窗，两个种子相对答零的误差降幅均只变动不到 0.003 个百分点。由额外标定能读出延续与反复，不代表原补价网络用上了关系。

保留单份记录和保护读价的条件，结束用后段背景补单根有向实体的方案。不上 GPU，不改旧模型。 冻结参照继续保留时价旋转、路径注意力、按位置写入和末端回看。保护固定价格出口要付出替换其他坐标的代价，未验证真实网络。若恢复研究，先查第一眼能否在问题出现前固定、在等读取成本下换题复用。对同一条粗收盘线均匀追问价差的平方损失等价于去均值价格误差，不能单列为语义任务。

<a name="context-update"></a>

## 此前架构判断｜用背景补缺失价格，怎样保留看到的例外

[交互核对](../../experiments/20261224_context_update_v1/reports/20261224_cpu/explore.html) · [对照与数学推导](../../experiments/20261224_context_update_v1/reports/20261224_cpu/review.md) · [事前判定](../../experiments/20261224_context_update_v1/README.md) · [复核](../../experiments/20261224_context_update_v1/reports/20261224_cpu/crosscheck.json)

在已给定对应位置的人工长窗中，普通更新让遮挡涨跌的均方误差相对猜零降低 27.50% 和 30.33%，但看全后反常位置的涨跌命中仅剩 36.07% 和 8.94%。额外交叉门控没有通过。 原状态的这批人工反例都能记住。中途改变对应关系时，原状态还原价格后按已知地址可算对 128 组，直接拿平均坐标问则无一组全部答对。只改变逐根涨跌幅度就能重现部分失效。重复同一片段拉长窗口，降幅很小。两项属于事后定位。

保留既有逐根价格参照和条件补价问题，停止让补价更新直接改写已知报价。本轮不加交叉门控，不上 GPU。 时价旋转、路径注意力、末根回看和按位置写入仍用作参照。事后推导说明固定价格投影时，可让受限问题提供结构学习信号。尚未验证学习和迁移，未执行真实网络，留出继续封存。

<a name="impression-revision"></a>

## 此前架构判断｜第一眼看整体，回看时怎样用细节修正

[交互图和架构](../../experiments/20261224_impression_revision_v1/reports/20261224_cpu/explore.html) · [推导与逐项取舍](../../experiments/20261224_impression_revision_v1/reports/20261224_cpu/review.md) · [事前判据](../../experiments/20261224_impression_revision_v1/README.md) · [配对区间](../../experiments/20261224_impression_revision_v1/reports/20261224_cpu/crosscheck.json)

每段已收盘历史先给四段简图。回看时从 12 个位置中只多读一个收盘，评分排除 12 个候选和 4 个已知收盘。用真实训练区的早期其他品种统计，核对其余 496 个位置。没有更新或运行神经网络。

一分钟 12,060 个窗口各多读一处收盘，按轮廓改变选址与修正的组合，相对最大振幅段中点配统一修正只多降 0.346% 的均方误差，未达到事前 1%。只换修正方式下降 0.650%，只换选址反增 0.224%。 只改变修正方式时，五分钟和十五分钟也有小幅改善。不能用分项线索替换主判。简图四段是本题的可见条件，正式架构仍保留逐根位置。

保留逐根证据、时价旋转、路径注意力和末根双向回看作为设计参照。关闭本次选点配方，不叠加独立选择器或多轮循环。背景调节修正留作未验问题，暂不上 GPU。 只保留一个研究问题。固定同样的观察和地址，背景能否帮助修正判断、适应换题，又不损伤远端细节、单根影线和转折？留出继续封存，无自动任务。

<a name="ordered-attention"></a>

## 此前架构判断｜先看到了哪几根，和怎样理解它们要分开检查

[交互核对图](../../experiments/20261224_ordered_attention_v1/reports/20261224_cpu/evidence.html) · [结果与推导](../../experiments/20261224_ordered_attention_v1/reports/20261224_cpu/review.md) · [事前判据](../../experiments/20261224_ordered_attention_v1/README.md) · [额外分解](../../experiments/20261224_ordered_attention_v1/reports/20261224_cpu/attribution.json)

同一份 4096 维向量的人工逐价读取受保护。普通、移到前半、改为三角形三个面板各有 128 组四问。按关注顺序读取，种子 873 全部为零组，874 分别为 128、127、86 组。 人工主干冻结，额外写入模块只从主干提供的收盘列读取。两段波动在什么位置，模型事先不知道。

873 在两段波动内只分了 4.13% 的注意力。874 如果训练配对还共享幅度和宽度，直接读关系也为零组，但分别读两次方向再比较有 94 组全对。单独的训练相关可能主要反映干扰。原扫描对照的同向模板能覆盖反向模板，撤回超越该对照的解释。事后知道生成宽度范围的算术从读回价格可全部答对。

保留按注意力先后汇总和分开读取方向、关系的候选。关闭本次人工波形和配对总相关目标。未通过双种子换形判据，不上 GPU。 下一项有价值的证据是仅凭训练区真实价格，控制波动、周期等因素后能否找到跨时段复用的顺序信息。无自动任务，留出封存。

<a name="expectation-observation"></a>

## 此前架构判断｜价格记住了，直接读取跨段关系仍不稳定

[交互图](../../experiments/20261224_expectation_observation_v1/reports/20261224_cpu/evidence.html) · [证据和推导](../../experiments/20261224_expectation_observation_v1/reports/20261224_cpu/review.md) · [原判据](../../experiments/20261224_expectation_observation_v1/README.md) · [复算](../../experiments/20261224_expectation_observation_v1/reports/20261224_cpu/reproduce.md)

人工 512 根收盘向量在校准读法下保住了价格。额外从共同变化学习，两种子在常规形状 128 组四问中全对 127、0 组，改变位置和波形后只剩 3、0 组。相同向量解码再计算时间矩可过 95 组。 第二个种子在两段都先低后高时全部答错。这个问题可以被单段方向偏好掩盖。改动波形和位置的结果不能单独定位哪个因素导致失败。

沿用两个冻结人工 J 模型。同一套小模块分别看两部分已收盘历史，两个学习数写入同一份向量，不改指定价格读法。两种子各 256 次平价后跳变均保住半档内响应，随机游走的严格转折误报仍接近 26%。原价格主干和时价路径注意力没有获得额外训练。

关闭这份绝对位置池化和二阶联合训练配方。保留分别读取第一次印象与实际证据的条件、指定价格读法保护、简单算术对照。没有达到稳定关系复用，不追加训练，不上 GPU。 人工包本地逐项核对，不涉及此前真实权重离机确认。

<a name="joint-price-information"></a>

## 此前架构判断｜逐根记住实际价格，同时学价格怎样组合

[具体例子与数学推导](../../experiments/20261224_joint_price_information_v1/reports/20261224_cpu/review.md) · [事前判断](../../experiments/20261224_joint_price_information_v1/README.md) · [数值与区间](../../experiments/20261224_joint_price_information_v1/reports/20261224_cpu/result.json) · [独立复算](../../experiments/20261224_joint_price_information_v1/reports/20261224_cpu/crosscheck.md)

单独还原每根价格无法保证学到行情关系。一分钟旧训练区 12060 个核对窗，保持每根影线的概率相同，保留两根价格组合后，组合误差相对降低 1.03%，受限读者判断三根影线连续换边的均方误差相对降低 1.55%。 该题看每根较长的影线在哪一边。组合的统计表没接触三根题，三根题的读者见过中期答案。两项按窗加权，按同期所有品种一起重抽。它们只说明局部反复有少量可复用信息。

去掉直连，甚至让每个输出都混进全部价格，也能用固定变换完成还原。要分清按背景通常发生什么和这一次实际发生什么。考虑同一份向量先保留可独立读出的一部分关系，再补入真实细节。保留逐价、同窗同价、时价二维旋转、路径注意力与末根回看候选，未实测其新增收益。算术对照有独立价格记录，不能计入模型成绩。

保留逐根实际价格与局部联合信息候选。5、15 分钟未通过，关闭这次经验表与前半窗反复标志。尚无全局语义证据，不启动 GPU。 本轮无神经训练，无自动队列，留出仍封存。

<a name="context-read-value"></a>

## 此前架构判断｜用整体印象组织细节，取消专门挑一边的限制

[推导与架构图](../../experiments/20261224_context_read_value_v1/reports/20261224_cpu/review.md) · [事前判据](../../experiments/20261224_context_read_value_v1/README.md) · [训练区算术](../../experiments/20261224_context_read_value_v1/reports/20261224_cpu/market.json) · [独立复算](../../experiments/20261224_context_read_value_v1/reports/20261224_cpu/crosscheck.md)

人工构造能让一份 4096 维向量保留逐价与背景交互。真实训练区 1 分钟 5491 个合格窗口中，按远处先后挑一个邻居，影线分配均方误差从波动对照的 0.581879 变为 0.582698，未获稳定增益。 换边比例 10.91%，误差降幅的分块区间为 [−0.00536, 0.00406]。左右各读一次再平均能到 0.541319，多一次读取，只用作结构提示。5 分钟也没有稳定证据，15 分钟覆盖不足。

在保存之前让末根回看的印象调节已有注意力。一次加权既能利用多个位置的共同信息，也能让远处经历改变局部差异的作用。保留时价二维旋转、路径注意力和末端回看供组合检验。完整报价直接可用时，模型可以绕过关系计算。人工构造仅证明容纳得下，未证明价格还原会自主产生行情语义。

保留逐根价格保护与印象参与的共享注意力候选。结束专用选边和统一力度调整。只在相同读取条件下追问背景能否帮助整份向量复用未教过的关系。暂不启动 GPU。 未运行真实权重，未开启最终留出。

<a name="impression-access"></a>

## 此前架构判断｜每根都记住，让印象决定哪些历史值得再看

[完整推导和容量构造](../../experiments/20261224_impression_access_v1/reports/20261224_cpu/review.md) · [事前范围](../../experiments/20261224_impression_access_v1/README.md) · [逐项计数](../../experiments/20261224_impression_access_v1/reports/20261224_cpu/evidence.json) · [独立复算](../../experiments/20261224_impression_access_v1/reports/20261224_cpu/crosscheck.md)

先用开收和总振幅形成不依赖问题的印象。只能在选完位置后看到这一根的上下影分配。被选中位置不计入回看的额外收益。完整逐价仍覆盖全部高低价。主动回看只有在值得查的位置随背景变化且印象能识别这种差别时，才比最优固定位置多提供信息。有限人工总体里，按背景切换把另外三处价格的最小总平方误差从 0.625 降至 0.500，独立和固定关联两种情况下均无额外收益。 选址时提前看影线会伪造同量的收益。该输入限制用于区分信息来源，未将它锁定为正式网络。

真实训练区仅做算术。1 分钟 39681 个满窗里，37552 个能找出至少两对互不重叠的同开、同收、同振幅而影线分配不同的位置。各对独立交换高低价后，第一眼的每个数都不变，单次回看无法区分所有合法历史。计数不代表自然市场中交换版本的发生概率。

保留每根价格与单独的同价保护，印象只指导有限的关系写入。关闭单次观察必要条件题，不据此指定真实选址、调整主干或发布 GPU 入口。 时价二维旋转、路径注意力、末端回看仍为候选。未运行权重，没有新增模型成绩，未触及最终留出。

<a name="landmark-price"></a>

## 此前架构判断｜价格误差可以推动历史选择，轮廓和逐价需要分开读取

[推导和完整结果](../../experiments/20261224_landmark_price_v2/reports/20261224_cpu/review.md) · [事前条件](../../experiments/20261224_landmark_price_v2/README.md) · [判定](../../experiments/20261224_landmark_price_v2/reports/20261224_cpu/decision.json) · [同价定位](../../experiments/20261224_landmark_price_v2/reports/20261224_cpu/recheck.json) · [首版构造检查中止](../../experiments/20261224_landmark_price_v1/reports/20261224_cpu/interruption.json)

只连首尾时，损失无法判断要保留哪根。完整读价又对受保护方向内的选择没有梯度。在同一份 4096 维向量中保存位置后，用首尾和这一根估计全程，分别核对轮廓与完整逐价。冻结人工底座，限制轮廓只能读取首尾和一个内部点，仅按价格误差校准的选择器在四份状态都完成了 96/96 组背景交换。直接算折线最优位置也全部通过，普通游走误差比约 0.4385 对 0.4375，算术略优。 已明确给候选两侧三角加权的历史，单独逐行编码也能完成这个题。该结果只能归给受限读取和选点机制。

孤立一档影线若被选为折线顶点，会把单处价格抬高扩散到整段。完整读取仍保留该细节。人工离散价格四价同时落在半档内达到 100%，严格转折仍有 25.76% 至 26.30% 的非转折误报，逐项复算均发生在原相邻同价处。真实训练区只做价格算术，1、5、15 分钟相邻收盘同价比例为 21.55%、11.67%、7.29%。不能据此归因上一轮实训。

保留单向量的逐价与受限读取、时价二维旋转、路径注意力和历史回看。固定三点题结案，禁止把它当语义增益。后续重点是同价跨位置一致与未按折线定义的关系复用。不开 GPU。 首版在人工数据构造检查遇到舍入差而停止。修订版核对整批输入摘要，保留原判据、数据、预算，未运行真实权重或启封最终留出。

<a name="path-write-transfer"></a>

## 此前架构判断｜把两端之间的行情写进向量，能简化读取，同时要保护指定的读价方式

[原理与结果](../../experiments/20261224_path_write_transfer_v1/reports/20261224_cpu/review.md) · [事前条件](../../experiments/20261224_path_write_transfer_v1/README.md) · [判定](../../experiments/20261224_path_write_transfer_v1/reports/20261224_cpu/decision.json) · [真实训练区并列情况](../../experiments/20261224_path_write_transfer_v1/reports/20261224_cpu/support.json)

每段人工行情保持相同的一批 512 根 K 线，独立交换极值先后和内外实体。先写入再冻结，用同等大小的仿射读头回答内部实体沿高点指向低点的合计。冻结人工底座上，把两端之间的局部形状分方向写入后，联合底座四题幅度同时过关 91/96、94/96 组，只写两端均为 0 组。先估价按定义计算两次都为 96/96。 两端分别选再写内部达到 90/96 和 94/96，新增配对层没有稳定优势。既有时间价格旋转、路径注意力和回看继续保留。

一份向量仍为 4096 维。每根改写指定仿射价格读法不使用的四个方向，首根不改。四份人工底座最大漂移不到 0.000033 个模拟档。旧解码器在联合底座写入后四价半档内同时命中降至 46.29% 和 40.25%。新读法也仍有约四分之一的非转折位置被误报。严格保护使该读法的逐价误差无法直接训练专用写入参数。

真实训练区一分钟 39,681 个满窗中，第 2 至 512 根有 18,319 窗的内部实体和依赖同价位置的选择。这里只做算术。位置选择器在人工校准中看过最高、最低两个价格答案，写法规定区间和方向。保留架构候选，结束本题，不将它解释为自主语义，不发布训练命令。

<a name="conditional-path"></a>

## 此前判断｜起点能指导关键历史的选择，新增读层的收益要与编码器分开

[人工对照与数学推导](../../experiments/20261224_conditional_path_v1/reports/20261224_cpu/review.md) · [事前判据](../../experiments/20261224_conditional_path_v1/README.md) · [判定与配对区间](../../experiments/20261224_conditional_path_v1/reports/20261224_cpu/decision.json)

在冻结的上轮人工状态上，新读层先找历史高低点，再找收盘最接近两端收盘中点的一根。只在 16、32、64 根题上学习。512 根两处同时找对的比例从只用终点内容的 6.51% / 6.51% 提至 84.64% / 89.84%。同结构只给后继价格答案也达到 80.47% / 82.81%。只在新读层关闭旋转的对照为 91.41% / 94.27%。旧编码器没有改动。不能据此取消原主干的时价旋转。

原解码后计算仍占优。逐行编码配合同样的读层表现相近。这里有已知公式和专门设计的几何先验，不能宣称语义自发形成。保留条件路径操作与独立读回，结束本次中点题。没有新的真实网络运行，不开 GPU 或独立留出。

<a name="mirror-roll"></a>

## 此前判断｜新首根的价格仍然可读，镜像训练未解决高低点差距

[人工对照与数学解释](../../experiments/20261224_mirror_roll_v1/reports/20261224_cpu/review.md) · [事前实验卡](../../experiments/20261224_mirror_roll_v1/README.md) · [逐项判定](../../experiments/20261224_mirror_roll_v1/reports/20261224_cpu/decision.json)

同一段人工行情前移一根或 64 根，按真实发生位置重读。两个种子在窗口内部四价都通过半个模拟档容差。新首根有明显差距。移动一根后原方向各 87/96、35/96，固定状态，用独立人工行情拟合的 18 个系数读取首行剩下的五个学习数，均为 96/96。此诊断不替换原成绩，未验证真实权重。

同背景镜像高低点题，原联合模型的高点四题符号全对分别为 5、1 组，低点为 96、89 组。成对增强未稳定解决，保留镜像检验，停止这份配方。关系训练里所有开盘均为零，镜像不能补足价格背景。明确事实仍保留先解码后计算。未教用途上的净增益仍待证明。真实开发结论和离机资产要求不变，不启动 GPU。

<a name="price-scale-context"></a>

## 此前判断｜逐价可以很准，按历史关系直接找价格仍不稳定

[双种子五组复核](../../experiments/20261224_price_scale_context_v1/reports/20261224_cpu/review.md) · [模型和数学推导](../../experiments/20261224_price_scale_context_v1/reports/20261224_cpu/math.md) · [事前判据](../../experiments/20261224_price_scale_context_v1/README.md) · [误报下界](../../experiments/20261224_price_scale_context_v1/reports/20261224_cpu/derived.json)

在 96 段人工随机游走中，联合模型从一份 4096 维状态还原 512 根，四价同时在半个模拟档内的比例为 99.99% 和 99.91%。失分全部位于首根。前 3 个坐标明确保存长度、首开和价格单位。整段变换尺度后学习部分一致，固定单位对照也已接近满分。未验证真实跨周期精度。连续转折仍按原判据，误报绝大多数发生在相邻真实收盘相同的组合。不会依据取整后的假想成绩改判。

在 512 根人工历史里交换极值和后继收盘的位置，联合模型能在部分低点问题上随背景换答案，高点和换题未复现。先解码计算可取得比直接线性回答更好的价格结果。保留逐价和相邻取值证据，关闭本轮短窗关系配方。没有实际行情新权重，不启动 GPU，上一轮真实开发结果及离机资产要求不变。

[窗口与上涨下跌补充核对](../../experiments/20261224_price_scale_context_v1/reports/20261224_direction_windows/review.md)。上轮真实训练每轮按 512 根分块并保留首尾，跨轮错开 64 根。逐根使用时才每次移动一根。本轮人工训练场景独立生成，未受真实年份行情影响。价格上下镜像能对调方向，不能改变单边行情比例。仅复算数据，未运行模型。

<a name="candle-resolution"></a>

## 此前人工结果｜长窗能跟上一档变化，原价和关系还没有一起学好

[六组对照与数学推导](../../experiments/20261224_candle_resolution_v1/reports/20261224_cpu/review.md) · [冻结协议](../../experiments/20261224_candle_resolution_v1/README.md) · [判定明细](../../experiments/20261224_candle_resolution_v1/reports/20261224_cpu/decision.json)

**保留每根在状态中的独立位置，暂不启动 GPU。** 既有真实输出的 12 段一分钟样例里，保留原开收，哪怕高低价取理论最优，两个种子的四价同时命中也最多 15.12% 和 11.90%。这是样例上限，与原全开发区结果分开。

一次人工验证完成 6 组 × 2 个种子。单一 4096 维状态中，分位置写入并允许零影线后，最新两根的正确变化响应从 1.30% / 0.26% 提至 94.01% / 90.36%，四价命中仅 25.21% / 19.60%。单改输出未解决长窗响应。允许零影线相对同写法原输出损失了真一档影线命中。放下本次边界惩罚和额外局部角度，保留时价、路径和回看用于后续独立验证。

完全不看其他位置的逐根对照能更好还原，所有组从正常向量线性判断背景变化后的极值先后，96 组均无四题全对。停止以逐价成功推断语义。保留一个问题，能否让另一段已发生行情决定读取哪一根价格，同时保护逐价。只有数学反例，没有新增正式训练任务。独立留出封存，原服务器完整包离机回执待核对。

<a name="price-geometry-review"></a>

## 真实开发结果｜能读出大走势，长窗口仍保不住一根影线

[双种子开发复核](../../experiments/20261224_price_geometry_gpu_v1/reports/20261224_development_b7f7fcaf/review.md) · [复算与学习曲线](../../experiments/20261224_price_geometry_gpu_v1/reports/20261224_development_b7f7fcaf/details.json) · [事前判据](../../experiments/20261224_price_geometry_gpu_v1/DECISION.md)

价格主干保留了大致路径。满窗逐根四价只有 1.26% 和 0.86% 同时达标。关系训练改善原题，未改善新题读取，最大解码漂移也超出事前上限。 两个种子各 8 轮、17,661 步。1 分钟开发区共 14,110 窗。先解码再算高低先后，四格等权约 94.7%。只用真实收盘计算也有 93.79%。准确找齐两个位置仅 23.92% 和 19.31%。

同一批 648 窗固定最后两根，把影线改动一档。只给最近 16 根，正确响应 86.96% 和 81.79%。接入完整 512 根后分别为 0.27% 和 0.46%。这项事后定位说明长窗问题也影响最新价格。尚未分开写入与解码的贡献。

收束现有配方，保留解码走势和同位置长度对照。优先核对两份完整包。待另行决定是否冻结末步模型定位局部变化在写入和读取中的衰减，不自动启动。 保留原始行情、服务器断点和导出包，最终留出封存。

[周期和变长补充核对](../../experiments/20261224_price_geometry_gpu_v1/reports/20261224_length_and_period/review.md)。同收盘时刻 1 分钟影线更短。16 至 512 根对照都没有填充。第 95 根的一档改动从 128 延长至 512 根后，汇总前保留约 93% 的响应幅度，最终向量约一半。尚无单周期或固定长度的训练对照，不改原判。

[图形中的周期线索](../../experiments/20261224_price_geometry_gpu_v1/reports/20261224_chart_period/review.md)。同高缩放后，三周期平均影线接近。仅按每图看不见影线的比例猜周期，开发区单图答对 1278 / 1623。重建样例把大量零影线画成正影线。仅作事后定位，不新增周期监督或训练。

<a name="price-geometry-gpu"></a>

## 此前发布｜逐价记忆与三种关系读法

**先确认价格记得准，再验证同一个向量能否回答新问题。** 每次收盘只看最近 1 至 512 根同周期 K 线，保存长度、首开与 4094 个学习值。价格主干和解码器只学逐根还原。三种读法同时读取相同内容，比较原样读取、经过冻结的初始变换、经过学习的可逆变换。只有最后一种能调整变换，关系梯度均不能回到价格网络。

| 问题 | 事前约定 |
|---|---|
| 历史是否留住 | 全窗、最早 64 根、原 648 窗的多视角、单根影线、真转折与误报分别核对。仅用保存后的向量独立还原。 |
| 关系学习能否迁移 | 六种跨度的区间关系在训练区学习。再用固定读法回答前半窗最高价与最低价哪一个先出现，涨跌与顺序交叉四格等权，另看配对反例。 |
| 结果能说明什么 | 同一主干上比较可读性。价格保护、数值精度和先后迁移分别验收，任何一个种子都不能由另一个抵消。 |

种子 873、874 各跑 8 轮、17,661 步。1 分钟主判，5 和 15 分钟只看迁移。没有硬时限。两种子分别共用一套价格网络，同时比较直接内容、初始冻结变换和学习变换。人工输入的纯价格对照与同一步关系训练有相同的价格参数和 AdamW 状态。离线包复验通过。实际结果见上方开发复核。

[AutoDL 命令](PRICE_GEOMETRY_AUTODL.md) · [独立实现](../../experiments/20261224_price_geometry_gpu_v1/README.md) · [事前判据](../../experiments/20261224_price_geometry_gpu_v1/DECISION.md) · [审计记录](../../experiments/20261224_price_geometry_gpu_v1/AUDIT.md) · [发布复核](../../experiments/20261224_price_geometry_gpu_v1/reports/20261224_release/review.md)

<a name="long-window-readiness"></a>

## 此前复核｜真实长窗记忆与关系复用的验证资格

[资格复核](../../experiments/20261223_long_window_readiness_v2/reports/20261223_cpu/review.md) · [编码、写入与价格保护](../../experiments/20261223_long_window_readiness_v2/reports/20261223_cpu/math.md) · [拟定训练对照及停止规则](../../experiments/20261223_long_window_readiness_v2/reports/20261223_cpu/protocol.md) · [事前资格判据](../../experiments/20261223_long_window_readiness_v2/README.md)

每根收盘重取历史最多 512 根，保存长度、首开和 4094 个学习数。每次只交付一个向量。保留时间价格旋转、路径注意力、末根回看和全窗位置写入。解码仅凭保存结果。拟同时训练逐价还原与跨段价格关系，后者只更新可撤销的表示末层和临时回答头，不能改变价格主干梯度。额外能力归因到实际改变的层。

**1 分钟主问题通过事前数据和人工通路资格。开发区只看前半段净涨跌就能猜对 89.04% 的极值顺序，四格等权后仅 50%。5 和 15 分钟校准不够，不能合并认定。** 用 1 分钟 14,110 个完整开发窗核对，3 个同根高低不可判。最少一格有 713 个可判问题。当前只是 CPU 资格结论，尚无真实模型能力结论。

结束人工短窗推演，建议一次真实长窗双种子验证。逐价学习和末层关系训练隔离，比较同一主干的直接内容、初始变换、学习变换。当时还未发布正式入口。此项已由上方独立代码交付，旧配方保持暂停。最终留出封存。

<a name="order-resolution"></a>

## 此前复核｜同一向量可以还原价格，直接读取先后仍有困难

[定位结论](../../experiments/20261223_order_resolution_v1/reports/20261223_cpu/review.md) · [384 组交互例子](../../experiments/20261223_order_resolution_v1/reports/20261223_cpu/explore.html) · [为什么要四题一起看](../../experiments/20261223_order_resolution_v1/reports/20261223_cpu/math.md) · [事前规则](../../experiments/20261223_order_resolution_v1/README.md)

这次只重放上轮两组人工模型各两个初始化，核对每路最终参数与样本序列摘要。窗口均为 32 根。交换两根影线，改变中间第三根，让前后关系反转。用同一份 4096 维输入分别做直接读取和独立解码。

**两个逐价模型都能从同一向量解码找对 384 组人工行情的两处极值位置。要求随背景反转先后时，线性读取四题全对均为 0 组。末根回看前已经很弱，不能将差距只归因于最后写入。** 先后普通交换题原始相对四价线性读取就可通过 357 组。上轮联合训练有部分联合反应，但不能据此推翻已观察到的单根影线损失。

结束本次人工分支，保留逐价主任务与独立解码。停止把直接可读语义视作逐价学习的必然结果。下一项决策回到最长 512 根真实历史的价格记忆与独立复用边界，未启动 GPU。 人工短窗与真实长窗证据分开。旧 GPU 入口继续暂停，最终留出封存。

<a name="interval-gradient"></a>

## 此前复核｜区间题让新跨度更容易读，影线和先后没有一起改善

[人工学习对照](../../experiments/20261223_interval_gradient_v1/reports/20261223_cpu/review.md) · [学习过程与逐项证据](../../experiments/20261223_interval_gradient_v1/reports/20261223_cpu/evidence.md) · [数学解释](../../experiments/20261223_interval_gradient_v1/reports/20261223_cpu/math.md) · [事前判据](../../experiments/20261223_interval_gradient_v1/README.md)

每次收盘仍只保存一个 4096 维向量。相同初始化和训练数据，逐根还原为主，唯一变量是区间题是否将梯度传回编码器。两个种子各两组，各完成 2048 步 CPU 人工训练。

**32 根人工对照中，联合训练让未教过的 12、24 根区间归一化均方误差降低 34% 至 41%。直接读两根影线的联合影响接近零，先后未改善，单根响应误差四项均增加。** 在相同竞争影线组合上，直接读法的平均混合响应绝对值低于 0.006，同一份向量先解码再求高低则有 0.843 至 0.952，正确响应为 1。此处后处理执行了比较。不能把这项表现记为向量直接理解行情。

保留跨跨度迁移和同一向量两种读取的证据，关闭本次辅助梯度配方。优先核验只学逐价后，固定开头与尾部、只换中间事件先后是否仍可区分。未启动真实训练。 短窗不代表 512 根真实行情，原 GPU 入口继续暂停，独立留出封存。

<a name="multiscale-price-questions"></a>

## 此前复核｜正常收盘向量能否直接比较两段历史

[复核与反例](../../experiments/20261223_multiscale_price_questions_v1/reports/20261223_cpu/review.md) · [数学推导与同一步训练建议](../../experiments/20261223_multiscale_price_questions_v1/reports/20261223_cpu/math.md) · [事前范围](../../experiments/20261223_multiscale_price_questions_v1/README.md) · [真实样本量](../../experiments/20261223_multiscale_price_questions_v1/reports/20261223_cpu/market.json)

在同一份 4096 维向量上，保留逐根开高低收，再问把早段纳入晚段后，真实最高价和最低价向外多出多少。用一次线性加权与偏置直接读内容，不给它原行情或解码结果。区间只决定问题，不改变编码器。当前仅做数学和训练区样本量核对。

**逐根四价与选定区间的高低价增量在抽象维度上可以并存。人工读法能精确回答原题，晚段内部出现更高上影后六组检查全部失败。真实训练区只有 1 分钟远距离双影线题通过本次样本量筛查。** 两根影线相隔至少 256 根且对答案有联合影响，1 分钟上、下沿为 307、345 窗，5 分钟为 80、75 窗，15 分钟为 17、16 窗。单根影响、双根联合变化和远距离分别判定。数量通过不代表模型已学会。

保留收盘架构与逐价主任务，停止使用本次人工读法判断语义。下一步只检验辅助价格问题的梯度能否帮助未教过的跨度和先后关系，保护远近价格、影线、平价及转折。没有启动 GPU。 旧 GPU 入口继续暂停，最终留出封存。

<a name="attention-write"></a>

## 此前复核｜末根回看历史，同一次匹配更新两端

[结构与复核](../../experiments/20261223_attention_write_v3/reports/20261223_cpu/review.md) · [交互图与长窗对比](../../experiments/20261223_attention_write_v3/reports/20261223_cpu/explore.html) · [数学推导](../../experiments/20261223_attention_write_v3/reports/20261223_cpu/math.md) · [事前条件](../../experiments/20261223_attention_write_v3/README.md)

沿用每次收盘独立生成 4096 个数的约定。保留时间价格旋转及路径主干。末根向全部旧位置提问，只缩放回看计算的输入。历史位置分别写入响应，当前行接收反馈。所有更新后的行按距今位置共同写入，解码器只获得保存向量。没有额外的调制网络或旧价格记录。

**一次查询同时更新当前与过去的写法有稳定界。人工有序例加入中性位置后仍能读出顺序，交互输入限幅修正极端幅度响应消失。可行性不代表模型学会选择历史。** FP32 存档后，一条指定线性读法仍能区分人工的事件先后与当前背景组合。构造使用专门的正交坐标，激活不保证学得的投影一定保留信息。关闭交互仍可记价，正交输入可以完全无响应。单层稳定界不覆盖整网。原先的平价误报问题尚在。

保留末根回看与逐位置写入，停止架构分支。只有正常向量中远端关系的增益和逐根价格保护能支持后续取舍。未开训。 零真实数据、零更新，旧 GPU 方案继续暂停。

<a name="window-contract"></a>

## 此前复核｜每次收盘交付一个向量，逐根还原和看懂背景分别核验

[复审报告](../../experiments/20261223_window_contract_v1/reports/20261223_cpu/review.md) · [交互图与反例](../../experiments/20261223_window_contract_v1/reports/20261223_cpu/explore.html) · [架构、数学和训练建议](../../experiments/20261223_window_contract_v1/reports/20261223_cpu/math.md) · [事前条件](../../experiments/20261223_window_contract_v1/README.md)

建议在每个时点独立编码最近 1 到 512 根同周期有效历史。窗口内允许双向交互，只交付末时点的向量，历史时点取当时的存档或重算。4096 个数内明存长度、首开，其余 4094 个由所有位置共同写入。末根参与解释，解码器只能看到本次向量。接口和学习方法仍待实证。

**连续价格的精确恢复受最窄环节限制。按位置写入的单向量有同时保价和表达关系的数学解，但两套完整读价和遮挡都成功的构造，对正常输入的同一背景读法仍能给出不同答案。** 两个解析构造均经过 513 次收盘的独立复算。只转存 FP32，人工满窗全部 96 对平价被拆开，340 个非峰谷位置中分别误报 81 和 95 个。训练区 1、5、15 分钟有满窗的端点分别占 78.8%、57.6%、35.8%。旧缓存缺少整段不足 512 根的行情。

建议采用变长收盘窗口，保留逐根四价和独立读回。停止以扩维或还原成绩推断语义。下次只核验正常向量能否利用远处背景且不损失同价、影线与峰谷。未开训。 零训练更新，仅有数学和训练区计数证据。真实数据语义未判，旧 GPU 入口暂停，独立留出继续封存。

<a name="ordered-price"></a>

## 此前复核｜只给价格也能学到人工先后，尚不能稳定排除干扰

[十二路结论](../../experiments/20261223_ordered_price_v2/reports/20261223_cpu/review.md) · [梯度、顺序与宽度](../../experiments/20261223_ordered_price_v2/reports/20261223_cpu/math.md) · [交互对照](../../experiments/20261223_ordered_price_v2/reports/20261223_cpu/explore.html) · [事前条件](../../experiments/20261223_ordered_price_v2/README.md)

保留重叠局部时间价格旋转和路径门。用同一历史打分对照无序汇总和按序更新，宽度 24、96、256，每种两个随机种子。完整存档把背景价和差额相加，参数梯度抵消。只加回部分差额的平方损失积分等价于内部盲读四价。首尾各四根没有学得的估价。

**有序读取在24维两种子无干扰长窗各32/32组全对，加孤立大波动后各0/128组全对，逐条仍有75%。主比较96维两种子长窗32/32和14/32。完整价由显式差额保住，不能算作学得的语义。** 同一份人工状态的双问高低比较也随种子而变。真实月份合约训练区 89,739 段仅做算术。在本批数据和本次局部均值定义下，固定分配外围远近权重对振幅误差相对等权的改善上限约 0.251%。不约束内容依赖的读取。真实市场语义未知。

保留有序与无序的碰撞对照、价格保护及独立读回要求。停止本题扩宽和固定远近权重优化，不启动 GPU。 原任务不恢复，不使用独立留出。

<a name="order-transfer"></a>

## 此前复核｜共同标尺守住了同价，跨距离识别仍不稳定

[人工对照与真实计数](../../experiments/20261223_order_transfer_v1/reports/20261223_cpu/review.md) · [结构和数学边界](../../experiments/20261223_order_transfer_v1/reports/20261223_cpu/math.md) · [交互查看位置、顺序及样本流失](../../experiments/20261223_order_transfer_v1/reports/20261223_cpu/explore.html) · [事前条件](../../experiments/20261223_order_transfer_v1/README.md)

一个 4096 维向量内，每价的完整读法和受限读法共用同一单调标尺。局部用三根重叠视野保留相对时间价格旋转与路径选择。跨历史按内容汇总与增加长程相位做对照，另设只训练完整读价的参照。

**六路人工价格与严格转折均过。按内容汇总在一个种子上移至 144–192 根外仍 32 组全对，加干扰只有 66/128 组，另一个种子未复现。真实训练区严格非重叠匹配只剩 6 和 2 段，不能确立远端价值。** 只有按内容汇总的一次查询会忽略同一侧局部片段的排列。已给出相同局部材料、不同先后及二阶统计仍相同的反例。不能把一种子在单一条件上的优势与另一组的抗干扰优势合并报给同一模型。

保留同价、位置移位与干扰检查，关闭本配方。价格有简单的记录路径，不能据此宣称学会语义。不启动 GPU。 真实部分仅为训练区算术，没有访问真实开发或最终留出给模型打分，也不恢复旧队列。

<a name="context-detail"></a>

## 此前复核｜跨两段历史的关系能学到一次，尚不能复用

[人工对照与结论](../../experiments/20261223_context_detail_v1/reports/20261223_cpu/review.md) · [数学限制和读写结构](../../experiments/20261223_context_detail_v1/reports/20261223_cpu/math.md) · [切换同一组线索的距离](../../experiments/20261223_context_detail_v1/reports/20261223_cpu/explore.html) · [事前规则](../../experiments/20261223_context_detail_v1/README.md)

每个收盘仍交付一行 4096 维，最早栏的首开直接保存。每价写入只看左右历史的估计和结合本根的修正。两侧读写沿用时间价格旋转与路径注意力，把正在问的 K 线连同前后各一根排除在估计之外。读头只做加法。六路人工对照已按末步结案，主比较只改变内部盲读的梯度回传。

**人工内点盲读在一个种子近处 128 组全对，移远仅 1 组，另一种子未复现。40 根短窗四价可全达标，但仍出现 976 个假峰谷，至少 846 个发生在含相邻平价处。** 原价读取、学会一项非线性关系和跨位置复用是三份证据。即使内部盲读与完整价格同时达标，背景仍可能在完整读价时被抵消。可逆是精确还原必然具有的性质，完整还原目标单独不能决定表示几何。先前所说的解码器剩余维数不保证编码器能独立使用。

保留单行及历史必要性检查，恢复同价共同映射要求，关闭本次相加和盲读配方。不启动原 96G 训练。 若重新立项，先看局部与波动匹配时，远端顺序能否降低已发生内部报价的不确定性。未启动真实预检、训练、晋升或留出检验。

<a name="intrinsic-length"></a>

## 此前复核｜每个收盘独立保存 4096 维，覆盖范围由向量格式确定

[架构与数学限制](../../experiments/20261223_intrinsic_length_v1/reports/20261223_cpu/math.md) · [人工对照与失败位置](../../experiments/20261223_intrinsic_length_v1/reports/20261223_cpu/review.md) · [逐个截止时点交互图](../../experiments/20261223_intrinsic_length_v1/reports/20261223_cpu/explore.html) · [事前规则](../../experiments/20261223_intrinsic_length_v1/README.md)

用户倾向 B，即只交付一行固定长度向量，由其中的有效位置直接得到历史长度。第 200 根的状态内，800 对坐标代表已见四价，其余 1248 对为空。第一候选把每个学习数写成单位方向，读取时先相除。第二候选保留两个学习输出。两者都不向解码器另交长度、原始报价、其他状态或掩码。首开由模长保留。取消报长损失，逐根价格、形状、相邻收盘变化与历史位置分配保持不变。

**本次只用人工行情。** 12 路共 61,440 次人工更新。四段新路径及其细档版本，逐个截止位置读回 49,152 次，报长全部正确。两种候选均满足价格、影线与转折的绝对标准，但最近 64 根四价联合达标率比旧配方最多分别下降 5.37、8.79 个百分点，超过事前 2 个百分点保护。两种配方结束，原 96G 长训继续暂停。

**保留与边界。** 格式负责长度，网络负责相对价。单位方向每个报价只剩一个连续自由度。若逐价独立精确解码，在价格和历史能独立连续变化的区域，报价标量对背景的局部变化只能为零。实际报价离散且允许误差，定理不能直接判定语义。无历史参照也能取得高分，价格精度不能替代对行情结构的独立验证。没有安排真实训练、晋升或访问留出。

<a name="price-state-evidence"></a>

## 此前复核｜用一个向量恢复已发生的价格，分开验收读价和报长

2026-12-23　F01 同步训练、F02 价格记忆、F05 独立读回、F11 结构保护。[完整结论](../../experiments/20261223_frozen_length_v1/reports/20261223_cpu/review.md) · [同价保护学习曲线](../../experiments/20261223_shared_quote_v1/reports/20261223_cpu/curves.html) · [定位协议](../../experiments/20261223_frozen_length_v1/README.md)

**冻结报价后的定位证实，部分细报价行情已能读回，报长仍截断历史。原压力面板一组平价缺失 18.41%，超过 15%，当前配方结案。** 不启动原 96G 方案。保留同价共享和独立读回证据。若重新立项，先区分长度应由网络学习还是可由存储结构确定。未改变现行标准。

1. [位置对准与损失](../../experiments/20261223_address_shape_v1/reports/20261223_cpu/review.md)。只调四价损失未能解决问题。短窗写读位置对准后，两种子四价均超过 99%。长窗自由矩阵失败，短窗成绩不外推。
2. [一次交叉定位](../../experiments/20261223_stable_history_v1/reports/20261223_cpu/review.md)。保留稳定的时间位置作为对照。主组结果不稳定，事后合并接近的收盘会误伤一档转折。两份地址配方结束。
3. [同价共享函数](../../experiments/20261223_shared_quote_v1/reports/20261223_cpu/review.md)。将前缀内相同报价交给同一个函数，不用档位或合并阈值。价格分支按每根四个价格各两个学习坐标存放，4096 维 FP32，范数保留首开。每个状态独立读取。普通面板上同价不再分叉。细档下出现报长失败，原判锁定。
4. [冻结定位](../../experiments/20261223_frozen_length_v1/reports/20261223_cpu/review.md)。仅重新学习原来的报长头，核对全部候选报价逐字节一致。全部网络使用人工输入，真实月份训练区仅算价差分布。证据不涵盖真实效果、行情语义、存储效率或对注意力的必要性。

原四轮远端 GPU 试验未开训，继续暂停。没有自动预检、真实训练、晋升或留出访问。

<a name="prefix-loss-audit"></a>

## 此前损失复核｜把远端监督摊开、让大误差保留梯度，还不足以把四价读准

2026-12-23　单行价格 F01、历史 F02、独立读回 F05、结构保护 F11。[数学推导与结案](../../experiments/20261223_prefix_loss_audit_v2/reports/20261223_cpu/review.md) · [双种子曲线](../../experiments/20261223_prefix_loss_audit_v2/reports/20261223_cpu/curves.html) · [事前判据](../../experiments/20261223_prefix_loss_audit_v2/README.md)

**暂缓使用原 96G 离线包。当前候选也不进入 GPU。** 本地只对真实训练区做价格算术。正式尺寸人工输入下，末行最早 64 根的输出梯度集中在前 8 根的比例从约 80% 降至 14%。在 32 根人工行情上，两种子四组各训练 4,096 步。合改组的峰谷召回分别提高 22.30、26.24 个百分点，最早 4 根的四价命中却从 3、10 根掉到 1、3 根，各 1,024 题。单根改影均无通过。保留原判，不事后换选单改组。

将同一根的四价残差分解为共同偏移与内部形状，可以让单根影线变化在整体偏价时仍有独立的纠错信号。只完成了数学反例检查，不能据此宣称训练会成功。后续必须同时证明绝对价和细节，暂无正式训练入口。

<a name="prefix-price-gpu"></a>

## 已暂停，未开训｜四轮训练能否让单个收盘向量既记住远端，又保留近期和转折

2026-12-23　训练 F01、逐根价格 F02、独立读取 F05、复用边界 F11。[AutoDL 操作单](PREFIX_PRICE_AUTODL.md) · [当前实验](../../experiments/20261223_prefix_distance_gpu_v1/README.md) · [数学与判据](../../experiments/20261223_prefix_distance_gpu_v1/DECISION.md) · [逐项审查](../../experiments/20261223_prefix_distance_gpu_v1/AUDIT.md)

**开训前调整。原版最多只见训练池的 82.6%，距今 448 至 511 根仅分得 0.828% 价格权重。独立发布四轮对照，保留原权重，新增对称的距离平均。无硬性时限。尚无 CUDA 预检或真实训练结果。** 原 [单行普查版本](../../experiments/20261223_prefix_price_gpu_v2/README.md) 封存。当前代码提交 fd0a9ccd96cb，离线包 babel-prefix-distance-v1.tar.gz，SHA256 为 c2ee7f7c039366e92b72a2c3312c636c4343278db0309a4139d68befb533e14f。

- 同一 4096 维收盘向量只用自己的历史，首开保存在模长。原权重 A 分别按收盘时点、被问的 K 线位置平均。距离组 B 另对每个距离平均，三者各占三分之一。最远 64 个距离共占 4.719%。两组不改模型或读取权限。每个母窗 131,328 个位置对都训练。
- 两种子各配对两组，每路 39,681 步、每步 4 个窗口。全训练池无遗漏地过四轮。预检测并行规模、显存、时间和干净恢复。初值、8192 步及各半轮看已见与校准行情，保存固定样例和快照。训练和预检均无时间强停，固定步数结案。
- 固定 648 个开发母窗，对 512 个收盘逐一截断。主比较为最后一个向量读回最早 64 根的四价联合正确率。要求两种子按四周分块的改善下界都高于 2 个百分点，全前缀远端同向，且近期、整体、长度、峰谷、误报和影线满足保护条件。另报原九视角底线、完整前缀与整窗全对。实际输出梯度与价格权重分列。
- 原计划在 96G 单卡预检后由用户单独启动。现因上方损失复核暂停，以下留作历史依据。

**第二次开训复审。** [架构、训练、评测与三个反例](../../experiments/20261223_prefix_distance_gpu_v1/reports/20261223_prelaunch_review/review.md) · [收包归因算术](../../experiments/20261223_prefix_distance_gpu_v1/reports/20261223_prelaunch_review/attribution.md)。核对入选 21,531,136 根分钟行情。原包与判据不变。仅修好报长，或仅修好头两根，都可能达到相对受益条件。收包时逐种子列出共同报对长度、仅一方报对的贡献，再按第 1、2–8、9–32、33–64 根拆开看。保留半档与小转折，禁止由平均得分推断已记住整段。

<a name="price-gradient-review"></a>

## 上轮依据｜分开验证读得远、读得细和读得准转折

2026-12-23　同一步监督 F01、逐根价格 F02、独立读取 F05、结构保护 F11。[技术判断与下一步](KLINE_PRICE_GRADIENT_REVIEW.md) · [可切换种子的曲线](../../experiments/20261223_turn_margin_v1/reports/20261223_cpu/learning.html)

**仅价格主任务值得在真实行情上做一次有限扩长诊断。梯度投影、直接影长监督及两种收盘变化联合配方均未通过双种子保护线。** 架构、逐前缀单行读回和真实留出状态不变。该次复核时尚未发布 GPU 代码，现行入口见上。

1. [更新保护](../../experiments/20261223_price_balance_v1/reports/20261223_cpu/review.md)。把联合更新多走的一步投影到与主项、远端及涨跌梯度正交的方向，当前批一阶约束满足，末步转折反而可能更差。保留同点重放，关闭投影。
2. [方向余量](../../experiments/20261223_turn_margin_v1/reports/20261223_cpu/review.md)。16 根人工行情，微小涨跌解释了多数漏转折。额外收盘变化监督大幅减少漏报，但一个种子的小幅优先组第一根下影只有 10/96，低于 48/96。不得只报总体成绩。
3. [真实报价统计](../../experiments/20261223_wick_scale_v2/reports/20261223_cpu/review.md)。训练区只做算术。39 品种 5,726 段中，2,987 段通过完整交割字段和静态档位核对，其余不补值。人工分布的尺度不移植到市场。

下一步只验证可独立交付的原价格目标。在不同前缀、历史距离和报价档位下查读回，输出最弱位置和有限变化，不按总体拟合决定晋升。未通过的联合组与语义任务不自动恢复。

<a name="price-training-checks"></a>

## 前次决定｜先验证一份价格记忆能读多远，暂不开大规模联合训练

2026-12-23　同一步训练 F01、历史内容 F02、容量与读取 F05、复用 F11。[完整研究判断和 GPU 边界](KLINE_PRICE_TRAINING_REVIEW.md) · [架构原文](KLINE_INDEPENDENT_PRICE_GEOMETRY.md) · [上次训练设想](KLINE_PRICE_FIRST_TRAINING.md)

**架构未变。只有价格主任务达到准备有限扩长诊断的条件。** 本轮在真实行情上只做训练区算术。所有神经结果来自 16 根人工样本。没有实际 GPU 训练或开训队列。

1. [真实训练区信号](../../experiments/20261223_history_signal_v1/reports/20261223_cpu/review.md)。4,118 题。给满 512 根后，凭走势找邻居推断更早历史仍比均匀候选差。关闭藏段方案和未达线的压缩代理。
2. [价格与区间监督](../../experiments/20261223_interval_memory_v1/reports/20261223_cpu/review.md)。独立读回所有前缀已在小型人工对照中实现。额外区间任务没能兼顾转折、远端与未教用途。
3. [同一向量的两种读法](../../experiments/20261223_price_semantics_replay_v1/reports/20261223_cpu/review.md)。相反走势同对全答对，原读端两种子均 512/512，简单线性读取均 263/512。影线检查暴露总体命中率的盲区。
4. [改变一根影线](../../experiments/20261223_local_response_v1/reports/20261223_cpu/review.md)。加入敏感度约束，新样本同位置响应从零升到 88.09%～99.80%，但远端及转折越过退化线。保留检查方法，淘汰固定权重配方。

建议只准备逐前缀四价、相邻变化和长度共同训练的诊断。关闭解码器查未教用途，单列有解码器的价格事实，绝不把后者当直接语义。真实 512 根精度、预算、单根响应及迁移仍待验证。

<a name="price-first-design"></a>

## 前稿｜架构归档，先让每次收盘的向量独立读回价格

2026-12-23　每步混训 F01、历史价格 F02、共同历史 F03、单行读取 F05、换用途 F11。[架构存档与数据流](archives/20261223_kline_architecture.md) · [定稿原文](KLINE_INDEPENDENT_PRICE_GEOMETRY.md) · [十一份原稿包](archives/20261223_kline_architecture.zip) · [清单](archives/20261223_kline_architecture.json) · [训练推导和反例](KLINE_PRICE_FIRST_TRAINING.md)

- **定下架构。** 同周期完整四价进入高维因果 Transformer。时间与价格旋转、路径注意力和按距今位置写入共同形成一份固定维度向量。模长保留首开。独立解码器仅凭这一行推断长度、展开位置、读回全部已见行情。原稿中的维数是构造示例。十份前稿和旧矩阵图只保留设计经过。
- **保留只训价格的基准。** 每个前缀独立交卷，逐价误差和相邻收盘变化来自同一份解码结果。长度由模型自己判断。额外全展开只在训练时为漏掉的历史提供梯度，验收仍以实际导出读法为准。相邻状态的共同历史按原时刻检查，不重复监督新增根。
- **辅助任务是待验证的提案。** 从真实切点重新编码可见后段，只凭整行余弦找其他不重叠的历史。用各自未提供给网络的早段顺序检验这些邻居。拟比较价格单训、同一步联合、隐藏答案在历史候选间置换。人工算例中只认波动也能胜过均匀分布。若无法排除这一解释，不能声称学会整体结构。
- **边界。** 这次核对了归档、计分权重和数学反例。没有实现网络或训练，未启动任何实验。短段的邻居任务不会直接监督满窗距离。要先在训练区确认可用样本、顺序信号与简单基线余量，独立保护逐根细节、转折、误报和满窗复用。没有自动 GPU 队列。

下方保留前一阶段的价格主张和架构推演。价格单训继续作为对照，新增辅助候选只在本节及训练稿中定义。

<a name="prefix-price-update"></a>

## 前期决定｜每次收盘，一份向量独立还原当时全部历史

2026-12-22 · 逐根价格 F02、容量和读取 F05、监督权重 F01。**当时只保留这一项训练。** 第 100 根的向量要独立还原第 1 至 100 根，已包含当根。取消单独恢复新增根的训练项。信息差 F03 保留为解释走势变化的研究问题。下文取代同日的双项设想。旧实验的成绩、事前判定和权重身份保留。

**最值得继承的是按时间找到细节，同时允许整段价位纠偏。** 旧方案里的段内收缩有助于减少误报，也会压掉真峰谷。两者应当分开核验。已完成一次独立的人工训练筛查和一次限定定位。尚无真实行情训练成绩，暂不租卡。

[四批旧结果的同窗核对与分段拆解](../../experiments/20261215_price_consensus_v1/reports/20261222_decomposition_648999be/review.md) · [设计来源与适用范围](#prefix-evidence) · [直接输出与读价](#direct-decoder-budget) · [分组对照](#prefix-reader) · [训练和验证](#prefix-checks)

<a name="independent-price-geometry"></a>

### 已归档的架构定稿｜同一向量独立读价，直接比较受背景影响的先后关系

2026-12-22。历史内容 F02、先后关系 F03、单行读回 F05。[两端架构、独立读价构造与整份向量的余弦界](KLINE_INDEPENDENT_PRICE_GEOMETRY.md)。按本次要求取消强制可逆。前稿保留为数学参照，不开启新的执行队列。

- **结构。** 连续相对价格进入高维因果 Transformer，保留时间价格旋转、路径注意力和按距今位置投影。在交付处汇总一次。独立解码器从同一向量产生逐位置查询，推断长度和尺度，再联合读取四价。无原价副本、无共享逆，不再逐层回到四个坐标。
- **推导。** 在有界的正价格范围给出一对可表达的参数，对所有前缀都可读回。用同一对参数构造 512 根的背景与先后交互。两段各自任取内部两处放长短影，直接比较整份向量也能区分合成关系。该结果来自推导，未证明市场语义。
- **决定。** 保留有能力读价而不自动获得正确答案的架构。停止增加可逆性、时间寻址和额外语义分支。完整还原本身不能唯一决定相似关系。没有模型实现或权重执行。

<a name="finite-attention"></a>

### 前稿｜有限层可逆注意力，保留整体关系和逐根内容

2026-12-22。历史细节 F02、先后关系 F03、单行读回 F05。[完整结构、反解及背景交互的构造](KLINE_FINITE_ATTENTION.md)。只推演架构。到此收束，不再扩充可逆结构分支。

- **选择。** 保留统一的时间与价格旋转、路径关系、同周期逐前缀独立导出。以有限层的条件正交更新替换连续求解。每层从每根暂时保留三个条件方向，用注意力决定怎样在各位置之间旋转第四个方向。下一层可以换方向。首开对应的冗余位置固定。
- **可证明的部分。** 满秩时间地址、共享确定性参数和精确实数下，逆序重算各层关系即可从一行找回长度和价格。四根构造中，同一投影可以直接表示“同一先后随背景改变含义”。等权退化仍能完整存价，故不能从可逆性推出语义。
- **付出的代价。** 单层少看一个方向，整段工作坐标的平方和保持不变。上一稿保留为可改变模长的参照。仅当出现具体表达反例或读取要求改变时重开架构问题。未实现模型、未启动执行。

<a name="unified-geometry"></a>

### 前稿｜同一套旋转定位，路径改变表达，整段可逆更新

2026-12-22。历史内容 F02、先后关系 F03、单行读回 F05。[结构与数学证明](KLINE_UNIFIED_GEOMETRY.md)。本次仅讨论架构，不考虑计算量、训练或评测。

- **统一范围。** 时间写入取二维旋转的零价差特例，匹配时共用相同时间频率并加入价差。连续旋转会消掉中间位置，故保留起点、当前和中间根的四格关系与真实内容。读端无须预知待还原价格。
- **可恢复条件。** 128 维示例网络驱动整段状态沿深度连续更新。时间写入基满秩、流动正反解唯一且使用同一组参数时，可在精确实数下从每份 2048 维向量独立找回有效长度和所有四价。独立解码器不再承担这项保证。保留前稿自由写入作参照。
- **关系与限制。** 同一个固定投影能让两根影线顺序的作用随更早行情翻转。关闭关系仍可存价。数学构造只证明能表达，不证明语义自发形成。没有新模型或权重执行。

<a name="tied-time-readout"></a>

### 前稿｜末层直接写入一个向量，按相同时间关系反向查询

2026-12-22。历史内容 F02、先后关系 F03、单行读回 F05。[结构、时间推导与容量反例](KLINE_TIED_TIME_READOUT.md)。本次不按计算开销筛选架构，原实验不改判。

- **保留。** 逐根连续四价、因果 Transformer、栏序与可学习价格旋转、结合中间经历的路径注意力。候选仍为每个收盘一个 2048 维向量，首开随模长保存。
- **替换。** 取消分解成 32×64 的独立写入网络。使用同一可学习的正交变换表示相隔一根，按实际栏距对末层值做相应次变换后相加。读端只从当次向量反向查询，不用编码端工作特征。
- **边界。** 精确实数下，全部匹配查询可保留已存方向。不同历史在写入时仍可能碰撞。所有距离用同一投影且时间变换恒等时，示例的 128 维工作宽度限制了有效容量。可读回的参数特例也允许纯存价。没有模型执行或语义进步结论。

<a name="path-conditioned-write"></a>

### 前稿｜让中间行情参与解释，逐根细节各自写入

2026-12-22。历史细节 F02、先后关系 F03、单行读回 F05。[完整推导、张量和单行读回](KLINE_PATH_WRITE.md) · [上一张图对应前稿](figures/kline_embedding_200.png)。只推演架构，未实现新模型。

- **修正。** 前稿把单个权重解释为重要性。若写入值幅度可变，把分数增加 $\log 10$ 并把值缩为十分之一，最终方向和模长不变。本稿取消整根写入前的全窗权重，让当前、起点和区间共同决定写入内容和方向。
- **选择。** 只在末层复用因果注意力的四格分数，比较当前与中间时点如何看同一对位置。保留栏序旋转，允许价格频率为零。能在中间行情不动时随起点改变偏好，单靠位置也能区分某些先后。额外代价为所有前缀同时写入时的立方项。
- **边界。** 每次收盘独立导出一份 2048 维候选，读端从这一份推断长度与逐根价格。仅有特定参数的左逆和公式复算。关闭路径也能存价，未证明自主语义或一般参数的逐根精度。不排队，不开训。

<a name="distributed-state"></a>

### 前稿｜整段行情共同写入一个固定维度向量

2026-12-22。历史内容 F02、先后关系 F03、单行容量 F05。**[写入结构、容量证明和捷径反例](KLINE_DISTRIBUTED_STATE.md)**。本稿停止修补奇偶分组，前稿保留为严格可逆参照。只有架构推演。

- **结构。** 相对价格经因果 Transformer 编码。当前和历史共同决定每根写入的方向、内容及权重。整段共用一张 32×64 矩阵，展平为当次唯一的 2048 维向量，模长带回首开。无奇偶相位，也没有每行负责固定时间段的规定。
- **能证明的部分。** 给出一类参数，能够只凭一行恢复有效长度和全部价格，又能因中间顺序改变而翻转两处更早历史的相对权重。给出小扰动保留单射的条件。在短窗中，全部坐标参与表达仍不增加输入自由度。
- **取舍。** 不再要求任意参数都由同一公式精确读回。写入碰撞、权重过小和只按位置搬运的捷径仍然存在。单根也能在许多样本上张成整个线性空间，不能把它当成语义证据。没有模型执行或能力进展结论。

<a name="minimal-reversibility"></a>

### 前稿｜保证单行保真，放开内部关系网络

2026-12-22。逐根价格 F02、历史关系 F03、单行容量和读价 F05。**[三次交叉写入、直接逆式、滑窗与语义反例](KLINE_MINIMAL_REVERSIBILITY.md)**。只推演架构。本稿给出简化候选及其代价，前稿保留为可行性构造。

- **保真边界。** 历史到单行的映射需要在合法输入上可区分。注意力、前馈与内部选择允许多对一。交错位置各保留完整 K 线，三次由另一侧选参照并改写。配套逆只按反序调用三个关系函数。撤下强凸求解、稠密正交地址和单独的正齐次可逆层。
- **接口。** 最多 512 根、每次收盘固定 2048 维。首开与带符号的起点标记随向量保存。滑窗保持重叠位置所属侧，需在流中携带一位分组信息。同一孤立片段与流式片段可能有不同编码。短窗口仍有空位。标记会干扰直接余弦。
- **结论边界。** 禁止选择器直接取得待更新侧当前工作内容，限制投影归零。统一取均值依旧可逆，数学读回不保证自主语义、独立读端精度或原生检索能力。没有新模型执行。

<a name="fixed-state"></a>

### 前稿｜每次收盘固定维度，单独一行恢复历史

2026-12-22。逐根价格 F02、历史关系 F03、单行容量和读价 F05。**[结构图、单行可逆证明与语义反例](KLINE_FIXED_STATE.md)**。本稿用固定维度替换前稿的变长输出，只涉及架构。历史结论与执行边界不变。

- **接口。** 最多 512 根同周期有效行情，每次收盘各交付一个 2048 维向量。第 200 行独立表达第 1 至 200 根，第 513 行按新起点表达第 2 至 513 根。模长保留首开，方向编码相对历史，利用首根冗余坐标识别长度。
- **写入。** 数值先升至 128 维。每次历史比较同时更新两端在当前前缀中的关系，严格截止在当前根。用强凸函数的梯度证明不同相对历史可区分。只在每个时点自己的一行中做高维可逆 Transformer 交互，允许改变整体距离和方向。内部排布不切分时间。
- **边界。** 在实数下，同一套参数的数学逆可以从单行恢复全部历史。求解有成本，有限精度和独立读端没有保证。仅关注自己也能保留价格，因此保真不能证明自主形成了行情语义。未实现或运行新模型。

<a name="parallel-memory"></a>

### 前稿｜并行读回、参照分配与真实的历史贡献

2026-12-22。历史内容 F02、先后关系 F03、容量与读价 F05。**[全图、读回推导和 512 根构造](KLINE_PARALLEL_MEMORY.md)**。仅更新架构候选，前序实验与结论保持原状。

- **读回。** 保留逐根不折叠的价格坐标和两次交叉写入。每一遍只用已知的两列算注意力系数。先读完整段的一半，再读另一半。每遍可以用前缀和并行读，不必等上一根报价。第 t 次收盘保留整份 4t 维状态。新增的四个数不能独立代替它。
- **参照。** 全段均值加上由条件与历史内容共同变化决定的修正，撤销固定五五配比。代价是每遍只看到一半寻址信息，系数可能为负。前稿的逐点正权重保证不再适用。新的误差界只适用于条件固定的单遍。
- **先后与语义。** 相同的最近 127 根可以因更早的先后不同而写出不同的差异。固定距离的注意力也能做到，甚至关闭学习背景时交叉写入本身就能区分部分顺序。给出历史网络实际改变参照的条件。可表达长程关系，不能保证自主发现有用的行情结构。没有新增模型执行。

<a name="context-memory"></a>

### 前稿｜让每次写入依赖历史参照

2026-12-22。历史内容 F02、先后关系 F03、容量与读价 F05。**[主案、完整张量与推导](KLINE_CONTEXT_MEMORY.md)**。本稿取代前稿中自由的最后一层投影、区间均值、旋转作为唯一位置地址的设计。只涉及架构，前序记录与结论不变。

- **写入。** 每根的四个学习坐标分成两对。当前第一对与过去的两对决定如何解释第二对，再用第二对的差异反过来解释第一对。只存相对历史的差异。两次顺序不同的写入共同形成一份 4t 维有序状态，第一根给出初始内容。解码器按相反顺序逐时点恢复。
- **时间和内容。** 时间间隔按有效栏距，历史位置用非周期的相对坐标。路径由隐藏响应的区间最大值和有序上下文共同影响偏好。另用约束的当前匹配项，避免过去的偏好完全抵消当前条件。全段背景占一半属设计选择，能限制固定参照权重下的误差传播，同时也会引入过期背景。
- **可证与不可证。** 在实数下有逐根恢复的构造。恒定序列的例子排除了每行独立存四价。在当前条件可自由变化、不同键组带回不同参考值时，参照不可能在整个开放区域内恒定。仍可依赖简单的内容统计，不能保证理解历史先后、形成语义或有限精度下无损。没有新模型实现或运行。

<a name="prefix-architecture"></a>

### 前稿｜每次收盘的一份历史，如何同时记住一根 K 线和从那里开始的路径

2026-12-22。历史记忆 F02、时序关系 F03、容量与独立读取 F05。**只讨论模型结构。** [完整架构图、逐层张量和数学推导](KLINE_PREFIX_ARCHITECTURE.md)。本稿不修改已封存的实验，没有运行新模型。上一轮分级读价维持原判。

- **输入。** 同周期、同一有效价格段。分列收盘变化、开盘跳动、上影和下影，逐根升维、残差融合，累计扣掉零输入响应的学习特征。保留幅度，时间维不切块。
- **注意力。** 用栏序与相对收盘的二维旋转表达位置。选择一个历史起点时，同时比较该根的内容和它与当前之间的有序区间。两部分共用起点分布，分别取回单根与区间信息。长区间会稀释孤立事件，保留逐根地址。
- **状态与解码。** 第 t 次收盘时能单独保存 4t 个学习坐标。解码器只用该份状态与行序，内部推断自己的纵坐标。首开仅作外部报价换算。维度例为 128 宽、4 头、两端各 4 层，非固定规格。切换起点后要重算。
- **数学边界。** 固定首开，连续无损恢复的可微局部维数下界为 4t−1。可构造非零的历史交互而仍能读回价格，也可构造不需要历史注意力的解。由此不能推出实际精度、语义、压缩优势或最后一行独立记忆。没有引入新的训练、评测或执行方案。

<a name="nested-price"></a>

### 上一轮决定｜保留完整历史读价，结束分级读价和局部调尺度这条配方

2026-12-22。历史记忆 F02、读取容量 F05、先后与转折 F03、训练 F01、迁移 F11。**同一份状态可以按时间恢复每根价格。人工题上，额外调整过去 16 根的尺度没有稳定胜过更简洁的训练字典。不上 GPU，不扩层。** 只读八分之一是额外压力测试，不是用户的目标或以后必须保留的结构。它的失败不否定完整读价。下文保留原始对照。

[主试验与图](../../experiments/20261222_nested_price_v1/reports/20261222_cpu/review.md) · [固定权重后只换价格选择](../../experiments/20261222_price_assignment_v1/reports/20261222_cpu/review.md) · [月份行情算术](../../experiments/20261222_preview_support_v1/reports/20261222_cpu/review.md) · [主判据](../../experiments/20261222_nested_price_v1/README.md) · [定位判据](../../experiments/20261222_price_assignment_v1/README.md)

- **输入和完整状态。** 延续收盘变化、开盘跳动、上下影四列局部相对价格，经带偏置投影进入局部网络，保留幅度的值按时间累计。每个时点只交付一份 8t 字节的状态，按原顺序放置 t 根内容。四路人工题七类检查同根四价全在 5 对数基点内，最低转折召回 99.52%。首开另计。精度依赖完整修正项，未证明最后一行能独立记住过去。第 513 根滑窗仍需重算。
- **本次研究的代价。** 首段 1 字节选 256 项中的一个，另 7 字节修正原神经状态。只用前段浏览可减少读取量，整体占用没有下降。注意力只调尺度。普通人工题保留大开盘跳动比固定表强，训练字典已经获得大部分改善。真实月份 39 品种、5,726 窗仅做算术，未给任何市场样本运行神经网络。
- **一次定位改变了判断。** 固定网络与字典，按最终四价和收盘变化选编号，注意力组比自己原来粗读的四价平均绝对误差低 22.6% 至 24.5%。不加注意力也改善。公平地给简单算法相同选择办法后，普通题真转折召回仍少 3.85 和 2.76 个百分点，超过允许的 1 点。停止改字典、比例和尺度。与上轮相比，原编码器权重没有进步。
- **回到原问题。** 保留价格主任务和转折误报检查。验收应看完整的当时状态在独立读回时对每根开高低收及收盘差的误差。对相同背景仅改一根影线、保持末价而交换两段行情，检查变化是否留在正确位置。若研究注意力的贡献，必须同时给出相同容量的逐行读法、局部量直接计算、冻结后未教过的历史比较，分开报告向量直接比较与还原后计算。没有新的正式训练任务。

<a name="joint-price"></a>

### 上一轮决定｜保留写入时累计，价格联合读写配方结案

2026-12-22。历史价格 F02、读取 F05、先后 F03、训练 F01、迁移 F11。**价格可以读回，方向信息部分可直接比较。没有证据说明这层注意力比同字节的价格算法更有用。不租卡，不加层，不自动训练。** 当时的无地址先后试验维持原判。

[五组主试验和数学解释](../../experiments/20261222_joint_price_v1/reports/20261222_cpu/review.md) · [直接内积](../../experiments/20261222_price_geometry_v1/reports/20261222_cpu/review.md) · [结果图](../../experiments/20261222_joint_price_v1/reports/20261222_cpu/evidence.png) · [真实窗口线索核对](../../experiments/20261222_price_query_support_v1/reports/20261222_cpu/review.md) · [先定协议](../../experiments/20261222_joint_price_v1/README.md)

- **每份状态。** 收盘变化、开盘跳动和上下影分列，保留幅度。到第 t 根只保存 4t 个半精度数，整份向量回答 1 至 t，首开报价另计。允许在同一份状态内联合读。主测用反馈式存储，十路人工训练都过价格保护。直接半精度部分未过。没有固定长度单行独立储存全窗的结论。
- **能读价不保证直接可比较。** 普通人工题给两段各 24 根的位置，问相对各自入口的平均偏移是否同向。直接用向量内积，写入时累计 76.90% / 76.71%，把累计放到读端 50.54% / 50.44%，两端联合注意力 76.51% / 77.29%。同字节局部量还原四列再取内积达 97.61%。不能要求在饱和题上额外提升 5 点，保留原未过判定，不换题重判。
- **真实行情只做算术。** 月份合约一分钟训练区 39 品种，11,452 窗。半精度相对首开收盘与局部变化都守住四价线，转折漏报分别 5,403 与 82。给一段 24 根完整相对收盘轮廓，直接搜索原址并答上影已达 99.93%。只给三个点时定位上限为 90.70%，直接搜索双对率为 90.62%。
- **后续限制。** 每个新用途先核对所给信息的可辨识上限、简单算法和实际读取成本。保留按价还原和转折底线。停止用纯重建分数替代独立的行情比较。没有新增训练任务、正式预算、权重或留出结果。

<a name="affine-path"></a>

### 上一轮决定｜保留局部影线和价格幅度，无地址先后未过线

2026-12-22。历史价格 F02、读取 F05、顺序 F03、价格目标 F01、位置迁移 F11。**优先保留分列局部价格和简单累加。关闭这次路径注意力配方，不扩大，不自动启动。** 24 路为本机人工训练，真实市场没有新结果。

[技术推导和例子](../../experiments/20261222_affine_path_v1/reports/20261222_cpu/review.md) · [24 路实测](../../experiments/20261222_affine_path_v1/reports/20261222_cpu/runs.md) · [对照图](../../experiments/20261222_affine_path_v1/reports/20261222_cpu/comparison.png) · [先定协议](../../experiments/20261222_affine_path_v1/README.md)

- **输入。** 收盘变化、开盘跳动、上影和下影四个局部量与相对前收的四价可互转。对分列坐标计算同一价格目标，分列的上影干预较稳。保持同一投影与 Q、K 归一化，路径组将 V 改为从未归一化特征取值，四路压力收盘误差从 25.04–31.06 降至 0.071–0.129 对数基点。只支持本架构中的选择。
- **路径。** 带偏置投影，按内容位移和学习旋转共同改变打分。直接乘根数的路线对中间顺序的敏感性在训练后大幅变弱。改为累计后修正一份均值，分列组两种子保住价格，但逐行平均后识别 384 对早段先后只有 50.26% / 53.39%，未胜同条件两端模型。按正确地址读 48 行则全部答对，固定价格也能做到。平均丢失顺序并不等价于整份记录丢失顺序。
- **研究条件。** 保留当根时点唯一状态、相同字节的直接算法、初值、错位和单影响应。不让单行解码的限制预先决定整份有序状态的上限。若继续，优先区分逐行读取与同一保存向量内的联合读取，不加手工形态标签或额外训练队列。

<a name="history-address"></a>

### 上一轮决定｜保留小转折的存储办法，分开精确回忆与寻找同类走势

2026-12-22。历史价格 F02、读取 F05、顺序变化 F03、监督 F01、换位 F11。**保留逐行写入、完整前缀独立读取和同字节价格控制。没有足够证据因语义能力租卡。** 四路人工末步精确重放，仅改保存和问法，原实验不改判。

[人工对照和数学边界](../../experiments/20261222_history_address_v1/reports/20261222_cpu/review.md) · [第一例的两次读回](../../experiments/20261222_history_address_v1/reports/20261222_cpu/example.png) · [事前判据](../../experiments/20261222_history_address_v1/README.md) · [结果](../../experiments/20261222_history_address_v1/reports/20261222_cpu/decision.json)

- **保住小变化。** 512 根仍存 4 KiB，先对上一行已恢复的状态求差再存半精度。压力面板 7,840 个真转折中，四路漏报从 72–90 个降到 17–27 个。五张人工面板通过价格与转折保护。代价是读指定行要累计前面的变化。普通相邻行差效果接近，直接保留局部输入再算价格仅漏 3 个。
- **问到哪段。** 给出原片段，扫描 448 个地址可在 256 个母窗全部精确找回并读对相应影线。另画同样先后的例子，给定两个候选仍全对，要求在整窗找到精确起点并答对影线只有 8–10 / 256，累计价位算术为 15 / 256。换位和换影线的四份都对才计一次。给定末行或最后 16 行，累加组换位前后候选存码逐位相同。需使用整份有序状态。
- **结论边界。** 重画只共享类型，不保证逐根对齐。保留原严格判定，不把起点答错直接解释为不理解行情。继续只训已见价格。把部分线索找回确切历史和跨行情找同类分开取证，后者须排除价格算术、时间位置和构造痕迹。目前不追加训练。

<a name="observed-recall"></a>

### 上一轮决定｜逐根累加可传递真实的价格改动，复杂关联的额外价值未证实

2026-12-22。历史还原 F02、读写 F05、监督 F01，改动 F03、移窗 F11。**保留简单累加作价格基准。双种子联合条件未过。不为累加题直接租卡。** 本轮人工价格训练，无真实行情模型、晋升或留出。

[技术报告与同位转折](../../experiments/20261222_observed_recall_v1/reports/20261222_cpu/review.md) · [六组方案](../../experiments/20261222_observed_recall_v1/README.md) · [判定](../../experiments/20261222_observed_recall_v1/reports/20261222_cpu/decision.json) · [舍入检查](../../experiments/20261222_turn_rounding_v1/README.md) · [第 506 根价格图](../../experiments/20261222_turn_rounding_v1/reports/20261222_cpu/turn.png)

- **问法。** 只给相对前收的局部变化和影线。状态共 4t 个半精度数，已按时间编址。独立读价器每次只看被问行的四个数，直接输出相对首开的价位与形状，不能在读出后代算累计。一个前缀一个状态，未证明末行四个数独立存下全部历史。六组两种子各 1,536 步，全长 512。
- **保留。** 简单累加学习值、按根数修正的注意力，两种子普通、压力、移窗、重复和全部前缀四价均在 5 对数基点内。改动第 95 根上影、平移后段、第 335 根撤销及正负交换各 64/64 条正确响应。只看当根也能答单影线，不能答整段抬高。直接存局部量再算术还原的同字节基准，压力收盘误差仍最低。
- **停止。** 两种机制都没有通过双种子转折保护，复杂关联未胜简单累加。精确重放定位到四路压力漏报的 68% 至 82% 在转为 FP16 时新增。原模型直接读取单精度有助于诊断，不能当作等字节通过。真实市场结果和语义均未知。
- **后续条件。** 大幅累计与逐根变化要核对保存精度预算。价格还原可由均匀权重解决，不能单凭通过价格验收宣称注意力学会挑选历史。要证明关联贡献，需在同一保存状态与相同读取预算上，排除直接地址、简单累加和固定算术的解释。

<a name="length-readback"></a>

### 上一轮决定｜先让一份向量能独立读出见过的价格

2026-12-22。历史价格 F02、背景 F03、独立解码 F05、监督 F01、长度推广 F11。**保留注意力研究，停止用猜末根下影判断能否记住历史。当前不放大这套训练。** 不能依靠小模型否定更大架构。没有启动真实行情网络。

[完整复核与注意力候选](../../experiments/20261222_length_and_readback_v1/reports/20261222_cpu/review.md) · [先定的比较和判据](../../experiments/20261222_length_and_readback_v1/README.md) · [两组人工行情判定](../../experiments/20261222_length_and_readback_v1/reports/20261222_cpu/join.json) · [真实训练区算术](../../experiments/20261222_length_and_readback_v1/reports/20261222_cpu/market.json)

- **读价。** 精确复现前轮两个种子。对同一份保存向量，只把解码器分离四个字段的矩阵换成写入矩阵的转置，人工压力收盘误差从 8.281 / 2.775 降到 0.017 / 0.014 对数基点，下影误差仍大。只换注意力不可能改变本架构收盘。复用换基只给机制证据。
- **长度。** 32 根题前面增加 480 个全零输入，关键位置合计权重从 47.96% / 51.19% 降到 8.56% / 13.79%。让遮挡训练从一开始看到 512 根后，远端题误差降了 21.98% / 35.35%，两次仍为 0/128 个母组满足全部情境切换，关键旧价变化时平均响应接近零。完整读价训练仍是短序列。没有给更大模型作否决。
- **题目。** 真实训练区 39 个品种，只计算 45,808 个下影问题。用远端和近端各半相对只用近端的下影均方误差下降 2.699%。19,959 个价格和波动相近样本中，换成同一合约另一周远端没有可靠差异。简单统计法的改善不能证明记住了这段历史。
- **后续取舍。** 回到每次收盘的同一份向量逐位置还原全部已见价格。把已知填充、真正平价和有内容干扰分开。共用必要的坐标约定，独立历史读取和全逆分列。最小二乘关联层只完成数学推导，键相撞会混价。先比较普通注意力在有效行情、重复与顺序互换时的结果，不开启新 GPU 任务。

<a name="path-memory"></a>

### 上一轮决定｜经过哪些 K 线能改变注意力，但这一版没有学会可靠地换读历史

2026-12-22。历史价格 F02、背景 F03、读写 F05、训练 F01、复用 F11。**停止本配方，保留验证方法。暂不租卡。** 所有结果均来自人工价格，无市场模型、留出或自动开训。

[技术报告与公式推导](../../experiments/20261222_path_memory_v1/reports/20261222_cpu/review.md) · [事前约定](../../experiments/20261222_path_memory_v1/README.md) · [六组双种子判定](../../experiments/20261222_path_memory_v1/reports/20261222_cpu/decide.json) · [事后手工构造](../../experiments/20261222_path_witness_v1/README.md)

- **从注意力入手。** 取消固定余弦变换。每根价格经神经网络产生一个旋转，查询一处历史时，经过的旋转按顺序相乘。另保留普通栏序 RoPE。状态长为已见根数乘四，最长 2,048 个半精度数。仅下影接受历史更新，前三项有直接保存通路。本次隔离注意力，不证明紧凑压缩或四价语义。
- **表达和学习分开。** 同一步读回完整价格和补一处被遮住的价格。六组各两种子、每路 1,024 步，训练只见 32、64 根。改换中间先后及末根后要从两处旧影线中选对来源。32 和 512 根单次题，所有组均为 0/128 个母组满足四种情境的响应要求。手工按题设填入同结构权重后，干净题每类 128/128，事件各重复四次降至 0/128。仅证明网络能表达指定解及该解的局限。
- **为何不扩大。** 压力行情中，四价同时在 5 对数基点内的比例，遮挡回传写入端时独立解码为 32.66% / 62.41%，停止这条回传后为 100% / 100%。用写入公式反算前一组保存的状态也为 100% / 100%。独立读价受损，未证明信息完全丢失或单一的梯度冲突。
- **继续的条件。** 先核对在局部行情已知时，更早真实历史能否帮助恢复缺失价格，排除波动规模、时间地址和错配历史等解释。同时保留每个收盘前缀的独立读价、解析逆、顺序切换和无关历史扰动检验。未把人工题的映射引入市场任务。

<a name="progressive-recall"></a>

### 上一轮决定｜加宽能帮助完整读价，先后和历史选择仍未过线

2026-12-22。历史价格 F02、读取 F05、背景 F03、监督 F01、复用 F11。**关闭固定频率分配的这份配方。** 不建议租卡，不自动扩参。下述结果仅来自人工行情，当前没有真实训练或留出任务。

[完整复核和新结构的数学推导](../../experiments/20261222_progressive_recall_v1/reports/20261222_cpu/review.md) · [事前承诺](../../experiments/20261222_progressive_recall_v1/README.md) · [按种子判定](../../experiments/20261222_progressive_recall_v1/reports/20261222_cpu/decide.json)

- **写入和训练。** 每个收盘时点只存一份 2,048 维半精度向量。末端与每个历史位置直接交流，两个通道组交替更新，再按固定时间频率排放。用独立参数读回完整前缀。限制读取时只给前 32、128 或 512 个数，仍问相同满窗四价。每个种子比较只训全读、固定写入、小模型同时训两种读取、加宽同时训两种读取。每路 768 步，两种子。相同训练输入和步数，宽组计算量更大。未教授顺序、敏感度或图形标签。
- **加宽的作用。** 编解两端合计 2,592 增至 31,104 参数。8 条人工压力路径上，每个模型完整读回所有前缀，共 1,050,624 个重复出现位置。收盘平均误差从 0.179 / 0.208 降到 0.025 / 0.047 对数基点，影线平均误差反而上升。用编码器本身作解析逆，两个规模的收盘误差均约 0.023 基点，未证明向量本身多记住历史。
- **为何停止。** 128 个数时，常规满窗的收盘均方根误差均值都约 4.94 基点，固定余弦变换约 4.93，优先收盘的数学方法约 2.34，最后一种牺牲影线。新根变化后应当敏感的位置需双向切换且幅度过线，两种规模两种子均为 0/256。人工训练过程没有要求末根必须依赖遥远的指定旧片段，不能据此断定网络学不会或真实行情不存在关联。
- **继续研究的条件。** 只考虑同一个向量。允许已写下的部分决定剩余历史先存哪个方向，反向从已保存信息重建，禁止另传选择结果。实数条件下多读一段的收益等于那段坐标的能量，成立范围和无收益反例见复核。尚未实现该结构。应先确认题目确实含有必须借助背景才能减少的价格误差，并与最强固定线性方法、相同容量的无条件写入和固定读法核对。重建本身不能唯一决定语义距离。

<a name="order-geometry"></a>

### 上一轮决定｜撤回上机建议，先解决顺序和历史背景的利用

2026-12-22。历史记忆 F02、信息变化 F03、容量与读取 F05、监督 F01、复用 F11。**保留逐根价格能力，取消每八根硬切为默认要求。当前配方结束。** 用户要求先解决简单变换保价却没有学到顺序、仅靠高低点也能完成新增任务的问题。此前原拟的小规模价格 GPU 方案暂停。没有开启真实训练或最终留出。

[同题对照、反例及下一步应满足的条件](../../experiments/20261222_order_geometry_v1/reports/20261222_cpu/review.md) · [事前判据](../../experiments/20261222_order_geometry_v1/README.md) · [六组结果](../../experiments/20261222_order_geometry_v1/reports/20261222_cpu/decide.json)

- **范围和步长分开选。** 1–8、9–16 是步长八。1–8、2–9 是步长一。前版在同一个收盘时点使用互不重叠的小组，换收盘时点会重分组。第 16 根的第一层不同时使用 1–8 和 2–9。512 根里硬切会让 63 对相邻位置、126 个连续三根组合跨界。上层仍可交流。重叠只用于计算，每个位置仍可输出一次，不必重复保存。
- **新证据的范围。** 这次用简化可逆层隔离交互范围，未重新训练上一批 Transformer。硬切、最近八根逐根滑动、无硬切三种范围，各自只学价格或再加关系，两个种子共 9,216 次人工更新。六组都过价格保护。加关系后，整窗原生余弦的顺序题从硬切 70.7% / 69.6% 提高到逐根滑动的 93.1% / 93.1%。仅学价格时相对名次反转，不能宣称滑动在所有任务上占优。固定平滑在该题达到 100%。
- **当前阻断项。** 无硬切的新增响应在 512 道顺序题中分别有 512 / 453 题打平。合成高低点变化只要求知道旧极值。即便加入本次 24 个历史均值，把第 394、404 根的正负偏离对调也能构成精确碰撞，任何读头都无法从相同的差值中区分。这个结论限定本次结构。不能用整窗辨序代替背景检验。
- **重新考虑上机的前提。** 时序运算允许局部跨界，检验更远的具体历史能否影响同一新根。需要同时抵挡固定极值、简单平滑、整段等比例缩放等捷径，验证未教过的顺序和持续、相关位置随情境互换及原价格保护。现阶段仅有反例与候选检查，不宣称已解决，不自动排队。

<a name="prefix-transformer-screen"></a>

### 前次筛查｜逐级展开能读出价格，未通过扩参条件

2026-12-22 · 已完成四组合成筛查、真实训练区算术及一次限定定位。**当时建议的小规模验证已由[后续顺序筛查](#order-geometry)暂停。** 尚未写正式入口，预检与开训均未授权。旧六亿方案为估算，新方案改变了写入、读取与训练，不把差异归给单个部件。

[四组、数学证明与预算](../../experiments/20261222_prefix_transformer_v1/reports/20261222_cpu/review.md) · [同一份向量的误差定位](../../experiments/20261222_prefix_precision_v1/reports/20261222_cpu/review.md) · [原定比较规则](../../experiments/20261222_prefix_transformer_v1/README.md)

1. **怎样写。** 输入截至当时的至多 512 根。同一周期、同真实合约，换月、无效和补齐栏切断，正常休盘保留开盘跳动。首根取首开作为前收。四维分别为对前收的收盘变化和开盘跳动、上影、下影。每八个位置学习一次时间混合，按 512×4 → 64×32 → 8×256 → 1×2048 收拢。非线性组在各层加入因果注意力和可逆的通道更新。公开长度用来定位左侧填空，有效时间段内部无需给坐标命名。
2. **怎样读。** 每个 t 只保存自己的 2,048 维 FP16 向量，4,096 字节，另计长度 2 字节。独立解码器从一行展开到 8、64、512 个位置，禁止跨端跳接。只读有效 t 行。累计变化得到相对收盘，开盘和高低价由对应局部量复原。展示时另付首开 8 字节。第 513 根从 2 至 513 重建，过期内容不能传入。
3. **怎样学。** 每步按已知概率抽收盘时点，读完选中时点的所有历史位置，再除以抽样概率。下文前缀损失的期望权重不变。局部四价坐标的均方误差加累计收盘平方偏差除以 512，合成一个价格度量。不额外教授形态、差值或相似度。信息差只核对新增、移出和旧历史改写。每个种子在测试时完整回读 8 条人工压力行情的 4,096 份向量。
4. **为何能表达。** 固定首开后有 4t−1 个连续自由度。每级保留 2,048 个数，时间混合是正交变换，交替加法可按相反顺序逐次减回。可以在舍入前为每个 t 构造精确恢复。这个结论来自结构。独立解码器能学到多少、存半精度后还剩多少则需单独测。不可把逆运算直接绑入训练来证明学到了行情。
5. **证据改变了什么。** 416 个原始学习参数的正交变换在两个种子各自的 1,050,624 个有效出现位置上均通过 5 基点四价要求。103,748 个参数的逐级 Transformer 也能读价，但未胜同参数逐位置控制和简单变换。扩大到 266,308 个参数未过增益门槛。同一份 Transformer 状态改用解析逆，收盘误差分别下降 98.73% 和 99.09%。可避免的读价误差已定位。解析逆使用编码器参数，不能算作独立学习成绩。这些都是人工行情结果。
6. **能力边界。** 正交组存盘前保留原输入的内积和余弦，单靠这次读价成功无法产生新的余弦语义。非线性组可以改变距离，本轮没有验证其语义。真实训练区 32,771 窗只做等字节固定算术，三种办法均过 5 基点，转折和尾部差别明显。

### 先前真实验证建议（暂停）｜在每个收盘时点验收可读价格

这是研究建议，尚未封存成正式实验。场地只需支持固定精度和验证预算。仅凭本地算术不能估算 CUDA 速度。若只想验证相对四价在 5 基点内，固定存法已经能回答训练区问题，不值得为这一项租卡。

- **主问题与预算。** 先用同周期 1 分钟真实月份行情。主候选为 L，两端分别从独立参数开始学习。S 仅保留原宽度作非线性状态的机制参照，核对同一状态的两个读法。保留它的原因是正交组无法改变原有余弦距离，必须知道能改变距离的状态在真实跳空与影线下还保有多少价格信息。不恢复加宽组、旧六亿设想或多任务队列。建议种子 173、174，每组 1,024 次更新、每步 32 个前缀，四路合计 4,096 次更新。真实与人工的曝光不同，不作训练效果横比。无自动延长。
- **参照与读价。** 等存储预算比直接相对四价、局部四量、固定正交混合、同网零步、同长度错配。主成绩一律独立读价。解析逆只回答误差归因。相同种子的训练窗口、长度、旋转初值、价格度量、曝光和判分固定。开发末步作判断，七个时点只看训练侧走向，保留实际时间和资源。模型训练和读取真实权重只在用户启动的 AutoDL CUDA 上执行。
- **验收范围。** 每个开发母窗完整验前缀 1 至 512、第一次移窗。另备独立的 1,023 根连续行情核对全部 512 个滑动满窗。固定首开锚的展示权限，先验对数基点，后验有可靠历史最小价位的报价格点。按历史距离、前缀长度、整八边界、同位峰谷、非转折、开盘跳动和影线分别保护。保留 5 基点并增加 0.5 基点、99 分位、最差窗口及共同根改写。报价格点无可靠依据时不宣称报价精确恢复。
- **建议决策线。** 两种子分别在前缀与滑窗达到 5 基点四价 ≥99.9%、0.5 基点四价 ≥99%、同位转折召回 ≥99%、非转折误报 ≤0.5%。各距离与跳动分层 5 基点至少 99%。按同一市场时间块配对计算同时区间，和等字节局部量算术比较，0.5 基点与召回退幅各不超过 0.5 个百分点、误报增量不超过 0.2 个百分点。还要胜同网零步与错配。区间跨过保护线判未决。上述数字是新提议，源于明显的 5 基点饱和，不能回填本轮或往期成绩。必须先核对覆盖、有效块、精度、配对与统计功效，再发布固定判据。
- **到此止步的条件。** 达线只交付价格记忆，另验语义。若独立读价失败但解析逆过线，只说明有可读信息，停止当前独立读法。若连逆读也退化，先定位数值误差和条件数。固定算术相同或更准要明报，不能称神经方法有价格优势。覆盖或恢复验证失败则不作能力判断。CUDA 时间、空间上限、数据清单和离机恢复仍待正式预检前锁定。

<a name="direct-decoder-budget"></a>

### 前次预算估算（已暂缓）｜Transformer 逐根输出，解码器独立展开每份历史

**先给编码和解码相近的参数与计算预算。** 以前用 4,064 个参数逐组读价，依靠组号定位历史。现在让 Transformer 直接产出每根的向量，读价器需要从同一向量里找到所有位置。原分组方案保留作对照。以下是设计和算术，尚未验证可学习性。

同品种、同真实月份合约、同周期。先核 1 分钟，5、15 分钟各自成窗。换月、无效和补齐栏切断，正常休盘保留跳动。第 1 根的开盘相对前收记零。每次只用当时可见的行情，禁止用完整窗口统计量改写早期输入。

~~~text
512 根 × 5 个对数基点特征（开盘相对前收、实体、上影、下影、收盘相对首开）
    ↓  逐根线性映射到 2,048 维
6 层因果 RoPE Transformer，32 头 × 64，前馈宽 8,192
    ↓  [512, 2048]，第 t 行就是 zₜ，只能看到第 1 至 t 根
单独取出一行，按 FP16 保存精度回读，切断对其他状态的访问
    ↓  [2048]，9 个共享于各时点的残差前馈块，块间参数独立
每块 v ← v + W₂ GELU(W₁ LN(v))，宽度 2048 → 8192 → 2048
    ↓  一次学习投影 2048 → 2048，按输出顺序展开
[512, 4] → 只交付前 t 行 → 还原当时的 [t, 4] 开高低收
~~~

**以第 100 根为例。** 只交给解码器 z₁₀₀，第 95 根的四个读数都可以使用整个向量。输出行号规定答题顺序，向量内部的坐标由网络学习。第 101 至 512 行无效，不交付、不计损失。解码器看不到真价、前一次还原、其他向量或编码器注意力缓存。每份向量 4,096 字节，长度另记 2 字节。首开报价另记 8 字节，只在解码后把相对值换回原价。第 513 根改用 2 至 513 重新编码并重设首开。

每行读出相对首开的收盘 c、有符号实体 b 和两条非负影线 u、l。在对数基点中，o = c − b，h = max(o,c) + u，低价 = min(o,c) − l。首根直接用已知参照 o = 0，不给已知开盘计分。按首开乘 exp(相对值 / 10000) 返回报价。影线的非负映射需能表达零并核对零附近梯度。训练要保留穿过保存精度转换的反向传播，独立回放再实际落盘重载。

| 模块 | 参数（含偏置和归一化） | 一窗 512 份状态的主要线性层乘加 |
|---|---:|---:|
| 编码器，输入映射加 6 层注意力与前馈 | 302,161,920 | 154.62 十亿次 |
| 解码器，9 个残差前馈块加读价投影 | 306,315,264 | 156.77 十亿次 |
| 总计 | 608,477,184 | 311.39 十亿次 |

取 d = 2048。每层编码器的注意力和前馈分别约 4d²、8d²，每个解码块约 8d²，故 6×12 和 9×8 对齐。精确参数量为 6d + 6(12d² + 13d) 与 9(8d² + 7d) + d² + d。均用前置归一化，末端不另归一化。表中乘加只计主干与读价矩阵，未计输入映射、注意力分数与加权求和、激活、归一化及反向传播。没有实测显存和速度。

**每份状态只做一次深层解码。** 可把 512 行放在批次维一起算，各行不交互。整窗最终有 512×512×4 个输出标量，其中 131,328 个位置有效。无需给每个位置都复制一个 2,048 维深层网络输入。各时点对同一根的答案可能改变，必须分别评分，不能沿用分组方案的合并计数。

**如何判读。** 满窗相对四价在合法价格内部有 2,047 个连续自由度，2,048 维避开了更窄连续瓶颈的维数限制。有限精度、历史写入和位置读取仍可能失败。全连接解码对时间相邻没有显式偏好，需分开核对单根影线、峰谷、误报和远端漂移。只用下文同一项历史四价损失。正式解码检验整套系统。再冻结同一批向量，用训练区另拟合线性读头，并在开发区以同长度错配向量作对照。前者检验线性可读性，后者检查是否依赖这段行情。两种读头都失败仍需区分编码、读取和训练不足。暂不把检索或语义纳入成功结论。

<a name="prefix-evidence"></a>

### 过去的优势还能带来什么，失败究竟排除了什么

四批已保存的一分钟开发输出在 238 个整窗上逐一核对了合约、时间、地址、真实四价。对其中同一份 32 行记忆，把已训练读法的价位校正与段内收缩按原公式拆开。下表按种子 42 / 43 列示，使用全部 43,916 处真实峰谷。误报分母为所有非峰谷内部位置。联合命中要求找准峰谷且该根四价各自相对误差都在 5 基点内。

| 事后复核 | 四价平均绝对相对误差，基点 | 峰谷召回 | 非峰谷误报 | 联合命中 |
|---|---:|---:|---:|---:|
| 原读法 | 14.42 / 13.86 | 96.42% / 96.06% | 12.09% / 12.83% | 15.22% / 15.13% |
| 从原有输出只取价位校正 | 5.47 / 5.54 | 96.32% / 95.97% | 11.71% / 12.81% | 43.41% / 42.52% |
| 再加回段内收缩 | 5.49 / 5.55 | 86.12% / 84.03% | 2.91% / 2.78% | 38.46% / 36.55% |

这一拆分利用了原算法在每段末端将收缩修正归零的性质。两个种子各自的 27 块都出现同方向的取舍。它只解释现有输出，未证明删掉一项再训练会得到相同结果。原完整状态为 16 KiB，换成更小的单向量必须重验。

| 经验来源 | 当时有证据的部分 | 本轮如何处理 |
|---|---|---|
| [P2 与 P3](../../experiments/20261202_reconstruction_fidelity_v1/reports/20261203_shape_error_8a8bb933/review.md)及[块内专家](../../experiments/20261203_block_detail_experts_v1/reports/20261205_decision_1770d9ef/review.md) | 同批 64 根历史，P2 段均值较准，P3 两项粗走势较准。固定混合改善价位，动态路由没有稳定额外收益 | 分开量段均价与段内误差。缩短到 64 根、固定摘要和旧损失均可能影响结果，不拼接旧模型 |
| [局部差值](../../experiments/20261203_adjacent_state_supervision_v1/reports/20261203_decision_fe91b012/review.md)、[整段与逐根读取](../../experiments/20261203_frozen_readout_v1/reports/20261203_decision_ce7888b7/review.md)、[冻结定位](../../experiments/20261206_minute_turn_localization_v1/reports/20261206_development_30ba455e/review.md) | 新根价格受益，曾用真前收。远端峰谷未稳定受益。给对分钟位置后更容易找峰谷，也会多报 | 用相邻状态查同一旧根的改判，保留错位对照。差值不回传，未来可在同等读取权限下复查 |
| [普通网络与 MoE](../../experiments/20261205_kline_embedding_v2/reports/20261206_development_4c2781a3/review.md)、[续训](../../experiments/20261206_moe_continuation_v1/reports/20261206_development_146b96d1/review.md) | 两个 MoE 各自延长训练后价位改善，转折总数未同步改善。与 P3 的比较还改变了训练配方 | 不把延长训练的收益归给路由。保留固定多时点评估。只有不同情形误差稳定互补，才值得同数据同算力重验分工 |
| [BERT 式遮挡、对比与四任务](../../experiments/20261212_four_task_embedding_v2/reports/20261212_development_08a0d9c5/review.md)、[字段识别](../../experiments/20261207_field_readback_alignment_v3/reports/20261208_classification_localization/review.md)、[等深自编码](../../experiments/20261208_price_autoencoder_96g_v1/reports/20261210_development_8232febd/review.md) | 768 维的两套训练在同窗价位相差很大，相邻变化误差都约 4.8 对数基点。另训读头之前，部分字段检索已失效 | 逐位置共享学习、连续四价监督和错配检查保留。无法分辨容量、训练时长、其他损失和优化各自责任。分类、遮挡、相似度暂停 |
| [视觉分块和查询式记忆](../../experiments/20261214_queryable_memory_v1/reports/20261214_geometry_and_order/review.md)、[过程与排序](../../experiments/20261215_event_memory_v3/reports/20261215_development_0fe1ea31/review.md)、[固定地址](../../experiments/20261214_anchored_memory_v2/reports/primary_d6827b77/review.md)、[变长复查](../../experiments/20261217_growing_history_v2/reports/20261217_cpu/review.md) | 读全 32 行后两种子各 238 窗相邻变化误差均下降，但代价是单行的 32 倍字节。固定地址在合成题减少改口，同时保留了旧错误 | 沿用有序局部写入、共享映射、按位置读回。查询网络、固定边界、容量、可见上下文的贡献分开验。前缀长度是使用要求 |
| [逐根与多尺度](../../experiments/20261217_temporal_attention_v1/reports/20261217_cpu/review.md)、[跨起点合成核对](../../experiments/20261218_scale_and_shift_v1/reports/20261218_cpu/review.md)、[二维注意力](../../experiments/20261218_time_price_geometry_v1/reports/20261218_screen/review.md)、[价差进入注意力](../../experiments/20261221_relational_attention_v1/reports/20261221_screen/review.md) | 部分局部顺序和边界题改善，也改变了感受野。按时间和价格加权尚无稳定独立贡献 | 候选保留因果序列、栏序 RoPE、逐根和跨段交互。只用同周期栏。几何偏置独立开关，避免把相似价位直接当作相似事件 |
| [价格参照](../../experiments/20261216_reference_gpu_v2/reports/20261216_development_139952ad/review.md)、[同高低交换](../../experiments/20261216_frozen_order_gpu_v2/reports/20261216_development_51238ce5/review.md)、[开盘盲区](../../experiments/20261221_price_relation_gpu_v1/reports/20261221_preflight_audit/review.md)、[容量读取](../../experiments/20261217_memory_mechanisms_gpu_v1/reports/20261218_development_fa15a98f/review.md) | 当前收盘参照的部分优势在零步就存在。整窗平均容易混淆顺序。短折返在某些训练后反而更难读 | 四价信息完整进入，保留零步、单根开盘变化、影线交换、冻结后同预算读取。只排除已证明发生碰撞的具体输入或读法 |
| [可逆编码](../../experiments/20261217_reversible_sequence_v2/reports/20261217_cpu/review.md)、[单向量容量](../../experiments/20261218_single_vector_metric_v1/reports/20261218_screen/review.md)、[价格精度](../../experiments/20261218_conditional_frame_audit_v1/reports/20261218_screen/review.md) | 可逆路径能回放报价，局部字段度量和价位度量给出不同容量结论 | 可逆、低频变换和同字节存价只作外部参照。禁止将手工价格记录、隐藏行或真前收交给读价器 |
| [关系与配对](../../experiments/20261221_price_relation_gpu_v4/reports/20261221_development_e7bfb8a8/review.md)、[价格学习的人工试验](../../experiments/20261221_price_emergence_v1/reports/20261221_screen/review.md)、[动态调权](../../experiments/20261221_dynamic_balance_v1/reports/20261221_screen/review.md)、[主动回看](../../experiments/20261221_active_history_gpu_v1/reports/20261221_development_78034fbc/review.md) | 真实开发题上，加关系监督在有配对时提高 1.84 / 2.32 个百分点，无配对时降低 1.93 / 0.86 点。原主判未过。选对前高低有用，自选没通过 | 保留交叉对照、训练区尺度校准、分项学习曲线、错误地址和单影线干预。旧组未验证统一语义，冻结选择器的失败也没否定端到端回看 |

<a name="prefix-reader"></a>

### 保留对照｜原分组写入与小读价器

以下结构和读价数学推导仅适用于分组对照。近期证据见[注意力与读回](#path-memory)、[有限读取和背景检查](#progressive-recall)、[逐级展开与误差定位](#prefix-transformer-screen)和[新增响应检查](#order-geometry)。

同一品种、同一真实月份合约、同一周期，取截至 t 最近至多 512 根。先核 1 分钟，5、15 分钟各自成窗。无效栏、补齐栏与换月切断，正常休盘保留价格跳动。每次收盘只发布一份当时的状态。先按下图估算，不锁参数。

~~~text
当时已收盘的 n 根 OHLC，1 ≤ n ≤ 512
    ↓  开盘相对前收、实体、上下影、收盘相对首开，均用对数基点
[n,5] → [n,192] → 六层因果注意力，六头，头宽 32，前馈 768
    ↓  按连续栏序固定八根位置，先逐根交互，再按原顺序写入
每组 [8,192] → 展平 → 同一个学习映射 [1536 → 30]
    ↓  最多 65 组，首尾不足处屏蔽，保存时统一填足
唯一学习向量 zₜ[1950]，FP16，另记长度、起点相位和展示锚
    ↓  断开输入与全部中间状态，重载 zₜ
每组共享 30 → 64 → 32 小读价器，连续接回各段
    ↓
[n,4]，按原时点还原每一根开、高、低、收
~~~

**第 100 根如何使用。** 从组首开始时，12 组已经写完，第 13 组只有 4 根可见。读第 95 根，取它所在的第 12 组和前一组读出的端点，不能调回第 95 根原始特征。未出现的位置不参与注意力、解码和损失。第 513 根的资料范围为 2 至 513，不能复用看过已移出第 1 根的隐藏态，先按新窗完整重算。固定分组的相位是有效序列中的栏号模 8，只用于寻址，单独计费。滑动时可能是 7 根、63 个完整组、1 根，因此 64 组可能装不下。

**容量成本。** 65×30 个半精度数占 3,900 字节，长度和相位可合用 2 字节，首开锚另计 8 字节，仅用于还原报价。相对价向量单独无法判定实际报价单位。输入首根跳动置零，第一根开盘是已知参照，单列不计作学习命中。候选含偏置、每层两次前置归一化，无额外可学习位置表、无末端归一化。输入及主干 2,670,336 参数，写入 46,110，读取 4,064，合计 2,720,510。首尾缺位编码后置零，空组不可读取。组内 30 个坐标含义由学习决定，分组与可访问范围由设计规定。

30 维的依据仅限[先前训练区的线性容量盘点](#price-first-512)。连续的 32 个局部量经 30 个数读取，单组微分秩至多 30。整份连续相对四价有至多 2,047 个自由度，合法价格内部可达到这一维数。本方案不能保证任意行情无损。要把容量不足与优化失败分开，需保留同布局每组 32 个学习坐标作容量参照，公开额外字节与参数。不得拿宽组收益直接证明新结构更好。

### 读价的数学约束

从旧的校正与收缩中，先借用**跨段连续的价位参照**。设当前组有 m 根，上一组末收估计为 a，本组末收估计为 b，均由本次 zₜ 读出。首组 a 为零，即相对首开。对第 k 根，候选收盘为

    Ĉₖ = (1−k/m) a + (k/m) b + rₖ，rₘ = 0

r 是组内偏离连线的部分，允许正负。每组读出 1 个末收、至多 7 个内部偏离和 8 套实体与双影，正好 32 个输出。有效位置按时间紧凑取前 m 套。开盘等于收盘减实体，高低从实体两端加减非负影线。端点也要靠模型估计，没有真价纠偏，也不把旧模型估计锁死。所有量组成同一张 K 线图。没有分支单独读取另一份记忆。

任何一组真实收盘都能以真实末收和距连线的残差表示。此结论只针对输出参数化。若两个端点误差至多 ε，内部残差误差至多 η，组内收盘误差至多 ε+η，端点误差对单步涨跌的影响至多 2ε/m。即使第 95 根发生尖峰，连线也允许 r₉₅ 完整保留它。实际网络可能压小残差，必须检验。普通顺次累加的第 t 根误差是前 t 次误差之和，出现同向偏差时更容易漂移。新读法也有代价，短组基准频繁更新，错误可能从一处扩散到相邻位置。

**单看公式能改善什么。** 另取[旧盘点地址](../../experiments/20261218_single_vector_metric_v1/reports/20261218_screen/review.md)的 32,771 个训练窗，不跑网络。对每 8 根的段末交替施加 1、0 基点偏差，再用 −1、0 重复。两种读法在所有段末的偏差相同。整组平移时两次合计新增误报 631,828 处，按端点连线分摊时为 11,658 处。原本真转折受到破坏的次数反从 60,892 增至 62,897。分母分别为 21,298,512 个非峰谷、12,127,908 个峰谷，两种符号不作独立样本。这个故意制造的边界压力测试说明错误的传播方式不同，不估计真实模型成绩。另核过带衰减的累计读法，压低舍入价位误差的同时不及纯累计保留相邻变化。保留为数学参照，不把系数当成已找到的最优值。

<a name="prefix-checks"></a>

### 共同前缀权重与信息差检查（本次逐级方案的价格度量见上方报告）

用第 t 次真实收盘保存的向量独立还原全部有效四价。ℓ(t,i) 是该状态回读第 i 根的四价误差，先按四字段平均，首根已知开盘除外。前 512 根从空历史开始，候选损失为

    L = (1/512) Σᵢ₌₁…₅₁₂ [ (1/(513−i)) Σₜ₌ᵢ…₅₁₂ ℓ(t,i) ]

第 1 根出现 512 次，第 512 根出现 1 次，累计权重相同。第 100 根在首次出现时只付一次读价损失。只给 z₅₁₂ 和逐时点读 512 份状态的能力分开报告。首批验收要逐一核对 131,328 个时点与位置组合。若还要核对连续 512 个滑动满窗，取 1,023 根。未来和已移出部分分别做替换检验。

**只有分组对照可以尝试合并重复计算。** 当左界和首开固定、主干严格因果、没有随机重采样、无跨前缀归一化，且已经封闭的组只依赖自身及前一组时，同一根 i 从所在组封闭时刻 eᵢ 起输出不变。把这一次乘以 513−eᵢ，前面的每次保留。枚举 8 个初始相位逐项核对，131,328 次问价可合并成 2,288 至 2,304 个位置读数，总权重为 1。这个等式不含第 513 根以后的移窗，不能声称训练提速相同倍数。仍需用实际实现核对展开和合并时的输出、损失、梯度及一步更新。

**信息差先作诊断。** 两段行情都从 100 涨到 101。前段最高收盘原为 100，这次创新高。后段最高收盘原为 110，这次只把回撤从 10 缩到 9。对任何可以从价格定义的走势量 S，令 A 为 z₉₉ 还原的前 99 根，B 为 z₁₀₀ 还原的前 99 根，C 为 z₁₀₀ 还原的全部 100 根。同一价格参照下

    S(C) − S(A) = [S(C) − S(B)] + [S(B) − S(A)]

第一项问新增这一根造成的变化，第二项问同一段过去是否被改写。逐项对真值，避免一直答错却很稳定。滑窗后另列移出最早一根的作用，再比较共同 511 根。能算出方向、波动或回撤，只说明还原价格支持该计算，不等于向量距离已经表达这些语义。保留[直接相减的反例](../../experiments/20261221_sliding_innovation_v1/reports/20261221_screen/review.md)，不规定向量减法，不另训差值、分类、遮挡、主动选点或相似度。

### 分组对照里的读价和损失交叉比较（暂缓）

若进入机制验证，优先区分**如何读价**和**用什么误差训练读价**。同一写入方式下，比较直接逐根读收盘与端点加段内偏离。另一个开关只改变同一份四价误差的度量，比较原始对数基点误差和对共同价位漂移较不敏感的度量。两种度量都只监督一次四价。后者可用当前四价误差减去固定系数乘前一根收盘误差，首根不减。系数为零即原口径，非零候选须事先锁定。两种读法均保留相同的段末、相同的可见地址、相同有效输出数和容量。插值是唯一拟改的读价运算。四种组合属于待论证的比较，尚未排入训练。

比较结构时固定误差度量，比较训练时固定结构。若方向随另一开关反转，报告交互并保留条件，不给方法排永久名次。若两种读法同样失败，再区分压缩前、已保存向量、原读头和等预算独立读头。检查 0 步、固定进度、末步以及同字节纯算术，不能用最优中途权重改判。单列大开盘跳动、影线、真峰谷与非峰谷、不同距离、分组边界、首尾不足和历史改写。价位改善不能抵消细节退步，反之亦然。

此前直接输出方案上机前尚缺可学习性、逐行独立回读、真实预算、同等读出权限、双种子配对、价格容许误差、统计覆盖及停止线。分组对照另需验证展开与合并等价。尚未批准任何训练。旧权重、原失败记录、离机回执待办及独立留出均保留。

<a name="price-first-512"></a>

## 前次推演｜保留容量与价格对照，满窗和语义联合方案暂缓

2026-12-22 · F02 逐根价格、F05 容量与结构、F01 同步训练、F03 差值、F11 复用。**主任务定为逐根价格还原。核心问题是跨段交互能否在保持价格精度的同时，让一份保存后的向量更容易回答训练没教过的行情问题。** 本次只有训练区算术和方案，尚无新模型，暂不租卡。

### 哪些经验值得继承

- [价格学习的人工行情对照](../../experiments/20261221_price_emergence_v1/reports/20261221_screen/review.md)中，只给价格监督，冻结后读波动的正确率从 48.93% 升到 73.37% / 72.69%，方向从 65.98% 到 66.08% / 66.08%。专用算术读波动达到 76.11%。这支持检验**哪一种能力会出现**。显式相似度改善了互补观察题，同时损害部分完整窗方向比较，保留有无辅助梯度的对照。
- **真实行情已有进度**。在原 39 品种开发题上，相对前高低的三类判断用同规格冻结后线性读取，两个种子未训练为 59.67% / 58.88%，A 组基础训练后为 77.76% / 76.11%。仅保留 30 个学习坐标仍为 77.78% / 76.10%。这项改善保留。A 组同训分段价格、差值和遮挡，已教过背景交互。不能把全部增益归给价格学习，也不能把它换算成逐根还原率。
- [旧价格记录](../../experiments/20261221_price_relation_gpu_v4/reports/20261221_development_e7bfb8a8/review.md)的精度、[固定定位](../../experiments/20261221_active_history_gpu_v1/reports/20261221_development_78034fbc/review.md)的前高前低查询都保留作外部参照。新模型不接入可逆整数记录、32 维旁路、原价检索和冻结选择器。取消 16 段均价作为重建目标。保留同一根影线改前改后、相同高度有无第二处支撑的检验。

### 先让不会学习的办法参加考试

沿用[容量盘点的地址](../../experiments/20261218_single_vector_metric_v1/reports/20261218_screen/panel.json)。只用 tqdata_2015 训练区真实月份合约，39 个品种、89 个 28 日块，同品种时段不重叠。每个 513 根样本只取后 512 根完整的 1 分钟线，共 32,771 窗、16,778,752 根。以窗首开盘为零，以下误差均用对数基点。表中命中要求一根的开高低收误差同时不超过 5。大开盘跳动指第 2 根起开盘与前收相差严格超过 5，共 83,969 根，与是否休盘分开。转折为相邻收盘变化反号且两边绝对值都严格超过 0.5，误报分母为全部非转折内部点。**这些是探索性诊断，未用来改旧门槛。**

| 同一批训练行情的纯算术 | FP16 数量 | 四价命中 | 大开盘跳动上的四价命中 | 窗末收盘平均绝对误差 | 转折误报率 |
|---|---:|---:|---:|---:|---:|
| 只存高低收，开盘用已读前收限制在本根高低内 | 1536 | 99.65% | 30.17% | 未列 | 0.00026% |
| 每 8 根保留 24 个主成分 | 1536 | 28.61% | 16.36% | 17.703 | 19.95% |
| 每 8 根保留 30 个主成分 | 1920 | 91.53% | 83.15% | 2.442 | 8.69% |
| 同为 30 个方向，先保留 8 根净变动 | 1920 | 99.19% | 92.92% | 0.036 | 8.73% |
| 同为 30 个方向，先保留逐根收盘变化 | 1920 | 99.55% | 92.52% | 0.032 | 0.00023% |

第一行漏掉的 58,672 根中，58,636 根来自大开盘跳动。最后两行说明窗末准确和拐点准确可以分离。**任何新模型都应和同字节的强算术比较**，并报开盘跳动、实体、影线及转折各自的代价。旧格式曾用约 2,578 字节保存一窗，新候选用 3,840 字节，两者另计价格锚，没有压缩率优势。

令 O、H、L、C 为对数基点。四个局部量为开盘跳动 g = O − 前收、实体 b = C − O、上影 u = H − max(O,C)、下影 l = min(O,C) − L，首根 g 固定为零。每字段除以训练区总体标准差，每 8 根展成 32 维，减去各列均值。表中后四行使用共用正交投影，保护净变动时先取对应于 Σ(g+b) 的单位方向，保护逐根变化时先取 8 个 g+b 方向，在正交补上按方差补足其余方向，投影系数经 FP16 保存后逆投影并累计。**受保护的方向只给算术对照**。同一训练样本计算协方差和误差，不含验证结论。

旧表使用收盘变化、开减收、两条影线。这次显式衡量开盘跳动，标准化后的距离变了。新口径下，最优共用仿射读法能解释的中心化平方变化为前 k 个特征值之和除以总和。24、30、32 维分别为 82.49%、95.80%、100%，30 是这里达到 95% 的最小整数。这个数只约束指定的线性读法。它给出候选容量，不能当作神经网络的命中率或非线性下界。

### 一条读价路径

候选按单一周期、单一真实合约组织，先核对上述 1 分钟样本。5、15 分钟各自成窗，不能拿 1 分钟结果代替。输入不含品种、日期、量仓、周期、窗口标准差或未来信息。无效栏、补齐栏和换月切断，正常休盘保留相邻有效报价的变化。每个收盘时点重算最近完整的 512 根，窗口内双向交互，仅以末时点名义保存。

| 环节 | 单窗张量 | 可学习参数 | 允许看到的信息 |
|---|---|---:|---|
| 逐根映射与六层注意力 | 512×5 → 512×192 → 512×192 | 2,670,408 | 四个局部量加可见标记。每层六头，头宽 32，栏序 RoPE，收盘价差偏置，前馈 192→768→192 |
| 写入 | 64×(8×192) → 64×30 → z[1920] | 46,110 | 按时间每 8 行共同乘同一学习矩阵，不做均值。保存顺序由设计规定，30 个坐标的含义由学习决定 |
| 价格读取 | z → 64×30 → 64×64 → 64×32 → 512×4 | 4,064 | 每组用同一 30→64→32 的 ReLU 网络。每 8 根给出 8 套四字段，一次解出全窗 |
| 差值读取 | Δz[1920] → 4 | 7,680 | 无偏置线性层，仅用于差值任务 |

候选共 2,728,262 参数。按含偏置的线性层、每层两次带仿射的前置归一化、GELU 前馈、无额外末端层计。每头偏置为 a·asinh(d)+b·log(1+|d|)，d 为两个可见收盘的有符号差除以固定训练尺度。遮挡跨段禁用价差。先用全窗逐根注意力再分组写入，8 根限制的是价格读取范围。8 是需要检验边界效应的工程选择。64 个 ReLU 单元可用 60 个正负分支实现任意 30→32 仿射读取，但每组局部雅可比秩至多 30。不能承诺任意 32 个连续量无损。

主任务只允许重读保存精度下的 z。读出的 g、b、u、l 生成同一套四价。首开取零，首根 g 置零，此后开盘等于**模型上一根收盘**加 g，收盘等于开盘加 b，高低从实体两端加减非负影线。负影线的原始误差和非法率照计。只在展示真实报价时外加首开锚，计 8 字节。不得输入真实前收、原始行、注意力缓存、样本索引或逐窗尺度。另起进程断开行情后必须能读出同一份相对价格。

设 eᵢ 为收盘变化 gᵢ+bᵢ 的估计误差。第 t 根收盘误差恰为从 e₁ 到 eₜ 之和。误差可以相互抵消，也可积累。主损失拟等权平均三个按有效元素取均值的 Smooth L1，分别约束四个局部量、逐根收盘变化、累计后的四价。前两项除以各自训练标准差，第三项按收盘变化标准差乘 √t 缩放，另报未缩放误差。这三项共同规定同一个价格误差的代价，不能计作三份独立证据。记录实际梯度及冲突。

### 怎么分清价格学习、辅助训练与读头的功劳

用两个开关交叉。注意力允许全窗或限制在各自 8 根内。训练只让价格更新主链或让四任务同一步共同更新。四组同种子初值、行情地址、遮挡、步数、优化器和评测相同。隔离组也计算辅助题，但辅助梯度不能通过读价网络、裁剪或优化器状态改变主链。只学价格时先比较全窗与局部，再比较同架构加辅助的增益。联合有效也只归因于整体配方。

- **差值**。同一历史、同一位置，用真实末根对比末根为前收平栏，完整 Δz 读四个局部量。另测同根换背景。直接滑动 1–512 到 2–513 还会移出旧根和改变组内位置，单测稳定性。
- **遮挡**。先遮原始整根或连续段，再计算所有输入。遮后首根屏蔽依赖隐去前收的跳动，保留自身可见字段。共用读价网络只在遮住的位置计局部误差。置换隐藏真值后，可见输入须逐位相同。
- **相似度**。同窗互补且无共享报价的两份观察直接比较 z 余弦，不接可学习投影。用同合约、同时段、相近波动的独立窗口作难对照，检验遮挡图案、波动及邻近时间能否单独答题。配对任务的得分只说明此题的能力。
- 联合组拟用训练区预检校准后固定的共同权重，以价格占主导，报告全过程各任务的梯度、实际更新与价格和复用曲线。比例、步数、选择和门槛须在正式训练前锁定，不能看开发结果调参。

### 一道能够排除局部拼接的题

价格相同不保证相似度相同。忽略舍入时，每组学习坐标同乘可逆矩阵 T，把解码首层换成原权重乘 T 的逆，价格完全相同，非等距变换可改变余弦。分别检查直接余弦、冻结后的单个仿射读头、还原价格后再计算。只有第一项支持直接检索的说法。

在同一背景选两个相隔很远、边界对齐的 8 根片段，各自保持起终价格不动，中间先涨或先跌，形成四个版本。问两段初始运动是否同向。冻结重载 z，只给一个 1,921 参数的仿射分数，不做逐样本归一化。若仅独立编码局部，分数可写成 c+f(x)+g(y)，所以 **s(++)+s(−−)=s(+−)+s(−+)**。同向两题都严格为正、反向两题都严格为负不可能成立。分数为零不算对。用双精度及正余量检查，若局部对照四题全对，先排查泄漏。跨段混合后已有表达这种交互的可能，例如 x、y 取 ±1，令 h(t)=GELU(t)+GELU(−t)，则 h(x+y)−h(x−y) 四个值约为 ±1.909。这是构造例，不意味着训练能学到。四题标签不回传，校准与评测背景互斥。

**判读边界**。人工四题全对只能排除纯局部可加解释。还要在未改动、未重叠的真实行情上复核远段关系、先后与前高低，用相同简单读取预算对照未训练表征、同字节价格投影、完整价格与固定统计。保留上一轮 A 组的真实开发成绩作参照，只有同题同口径才能比较。四价、大开盘跳动、单独改开盘或影线、峰谷召回与误报、八次移窗同位稳定性分别验。若只在还原后计算有效，只承认价格记忆。若联合组无稳定增益或损伤价格，结束该辅助组合。若跨段优势未出现，不据此否定全部表征学习。

**上机前仍缺**独立样本覆盖与读头预算核对、遮挡和位置负对照、人工可学习性、双种子共同预算及实际效果下限和价格保护线。按同一批市场时间块成对估计区间，区分开发和独立留出。没有授权任何训练或启封。旧实验、权重与待核对离机回执原样保留。

<a name="active-history-result"></a>

## 当前结果｜直接找到前高、前低有用，模型还不会自己找

**两种子各 4,096 步完成，主动回看未通过。题目明确要求前高或前低时，保留固定定位搭配冻结背景的读法作参照。结束当前遮挡收益选址配方。** 编码器全程冻结。此次获得了区分背景价值和选址能力的证据，没有训练出新的 Kline Embedding。

- **同一份历史，换一种读法。** 判断前高或前低后四根的局部方向是否与整窗同向。按局部涨跌和整窗涨跌四种组合等权，主动回看为 49.85%–50.89%，固定分段统计指导选址为 50.12%–51.00%，直接定位极值为 63.36%–64.31%。两个种子都没有通过原卡。
- **为什么保留原背景。** 固定在同一极值位置读取时，原 32 维背景比固定分段统计高 2.79–3.92 个百分点。这个补充对比只说明旧背景在指定问题上有用。极值位置由规则给出。
- **为什么停止当前配方。** 在 5,199 道近上影题上，只改变决定结论的一根影线，主动回看两次均对为 4.15% 和 0.46%，直接定位为 99.13% 和 99.33%。训练奖励的是能减少随机遮挡误差的片段，没有直接要求选择能改变判断的位置。放弃回看和选错位置都存在。
- **下一步边界。** 不加步，不取消放弃选项后重判，不对本损失直接解冻整网，不晋升，不启用最终留出。联合训练仍为待论证的设想，无自动实验。 完整包离机回执待补。若重议联合训练，须单独证明去掉选择器和原回答网络后，G 的复用能力有提升。

[开发复核与同一道苹果期货题](../../experiments/20261221_active_history_gpu_v1/reports/20261221_development_78034fbc/review.md) · [曲线与四组对比](../../experiments/20261221_active_history_gpu_v1/reports/20261221_development_78034fbc/comparison.svg) · [复算与区间](../../experiments/20261221_active_history_gpu_v1/reports/20261221_development_78034fbc/verification.json) · [资产回执](../../experiments/20261221_active_history_gpu_v1/reports/20261221_development_78034fbc/receipt.json)

<a name="active-history-gpu"></a>

## 已执行的协议｜冻结两个种子的 A 组，四种方式读取同一份历史

103、104 两个种子各 4,096 步。价格记录、全局背景与对齐差值保持不变。共用回答网络，同一步遮挡学习走势与形态。遮挡完成后重新编码，屏蔽跨界差值与相邻候选。原卡以末步考察两类遮挡、冻结后换题、内容与背景依赖、近端影线。远端只作诊断。

[开训讨论记录](../../experiments/20261221_active_history_gpu_v1/reports/20261221_user_start/review.md) · [模型与训练](../../experiments/20261221_active_history_gpu_v1/README.md) · [原判据](../../experiments/20261221_active_history_gpu_v1/DECISION.md) · [原审查](../../experiments/20261221_active_history_gpu_v1/AUDIT.md) · [封版核验](../../experiments/20261221_active_history_gpu_v1/reports/20261221_release/review.md)

<a name="selective-history"></a>

## 上机前推演｜保留整段背景，按问题回看少数关键 K 线

**值得进行一次有限的 GPU 验证。** 冻结上次两个种子的 A 组，检验模型能否根据整体背景选出真正帮助回答问题的一段历史。只训练新的选择和读取部分。当时尚未发布正式训练入口，最终留出封存。

1. **保留已经有证据的能力。** 512 根同周期价格用一份可逆记录保存。旧 32 维背景、分段走势、遮挡、对齐新增与换背景分评都保留。上轮四组不重跑。完整价格和 32 维独立能力继续分开报告。
2. **关闭再次压缩邻域的办法。** 人工行情上，两种子能定位极值，但把附近 16 个价格差压成 4 个数后，改变先后顺序的两段都答对只有 34%–41%。告诉它正确位置也没解决。一次冻结补验中，按记录内地址取回邻域后，简单的人工顺序题全部答对。代价是要解开记录并读取更多价格。
3. **用强参照决定学习有没有必要。** 学习背景与局部相乘能在人工组合题上达到 88%–89% 成对全对，同样读取条件下固定分段价达到 93%–94%。学习的定位器几乎等同于直接取高低点。自主发现关键位置和更通用的语义都尚未得到证明。
4. **下一次只问训练是否带来额外价值。** 同一窗口同时遮挡并学习路径和局部形态，用候选历史能降低多少误差监督选址。冻结后换问题，用相同的读取预算对照固定选点、固定统计、未训练表示和不回看。前高后回落约占训练区相关窗口的八成，局部与全局涨跌四种组合等权。若固定方法仍胜，保留回看能力，停止扩张该学习模块。

[完整技术报告](../../experiments/20261221_address_replay_v1/reports/20261221_probe/review.md) · [首版对照与失败](../../experiments/20261221_selective_history_v1/reports/20261221_screen/review.md) · [真实训练区样本与容量](../../experiments/20261221_selective_history_v2/reports/20261221_support/review.md)

<a name="price-relation-result"></a>

## 上次真实训练｜能读出整段背景，仍常忽略决定结论的一根影线

**两种子四组训练、开发评分与本地复算已完成。** 基础三项已能使冻结状态更易回答前高低问题。有配对时再加关系，主分增加 1.84 / 2.32 个百分点，两个 99% 区间均低于原定 3 点。两种子近端上影都仅 16/5199 对同时答对。 结束本轮配方，保留完整价格、差值分评与基础对照。若重开，先分开检查寻找关键位置和从汇总中读出该位置的能力。不晋升、不开留出、不追加训练。

[复核报告](../../experiments/20261221_price_relation_gpu_v4/reports/20261221_development_e7bfb8a8/review.md) · [监测与梯度曲线](../../experiments/20261221_price_relation_gpu_v4/reports/20261221_development_e7bfb8a8/curves.svg) · [原判据](../../experiments/20261221_price_relation_gpu_v4/DECISION.md) · [复算表](../../experiments/20261221_price_relation_gpu_v4/reports/20261221_development_e7bfb8a8/verification.json) · [完整包回执](../../experiments/20261221_price_relation_gpu_v4/reports/20261221_development_e7bfb8a8/receipt.json)

- **历史与变化（F02、F03、F05）**　完整记录按规则保留格价，不能用它代替 32 维读取成绩。D 组新增末根和同根换背景的变换目标相对全零输出，均方误差分别下降约 98% 和 58%。背景交互属已教任务。
- **同一步训练与再用（F01、F11）**　冻结后只用基础组就能答出新问题，主分 77.76% / 76.11%，未训练时 59.67% / 58.88%。D 对 C 增益方向一致但未达线，B 对 A 主分下降。能读出位置关系，未证明通用语义或附加任务的必要性。
- **定位与资产**　仅去掉一根前高上影，5,199 道题中最终读数相同 91 / 314 对。更多读数发生变化而判断未变。局部诊断给出了被改地址，整窗没有，须分清寻址与读取。服务器有两份恢复回执，完整包的离机校验及服务器完成文件仍待核对。

<a name="budget-150"></a>

## 当时的准入条件｜同一套算法，预检估算上限 150 分钟

**本版已完成。用户批准的 150 分钟上限只改变预检费用保护。** 前版预计 127.6 分钟，超过原上限 7.6 分钟，未发计划、正式更新零次。新版预检估算为 126.63 分钟，已由用户完成训练。

[正式代码与启动](../../experiments/20261221_price_relation_gpu_v4/README.md) · [判据](../../experiments/20261221_price_relation_gpu_v4/DECISION.md) · [复核与前版记录](../../experiments/20261221_price_relation_gpu_v4/reports/20261221_release/review.md)

保留 F01 五项混训、F02 价格保护、F03 新增与背景分评、F05 容量和 F11 描述。只改费用保护上限，原估算公式、预检校准、四组两种子各 4096 步、梯度和曲线、科学准入判据不变。前版候选不直接写入新计划。

<a name="fixed-preflight-review"></a>

## 前版复核｜预检校准后固定系数，分开看两类差值能力

**该版已在预检时按原上限停止，保留分项核对记录。** 人工行情 16 次读头干预与逆序复算通过，真实地址和换背景分母复核通过。该版未进入正式训练。

[最后复查与分项读数](../../experiments/20261221_price_relation_gpu_v3/reports/20261221_final_check/review.md) · [正式代码](../../experiments/20261221_price_relation_gpu_v3/README.md) · [开训前判据](../../experiments/20261221_price_relation_gpu_v3/DECISION.md) · [正式方案](#price-relation-calibrated)

- 多任务 F01 与差值 F03。训练时新增一根、同根换背景各占差值的一半。测试新根四字段与背景交互的读头、误差、曲线和门槛各自保留。两种子各四组，4,096 步从零。四组唯一差异是连续关系和自然配对损失是否向编码器回传。
- 历史 F02、容量 F05 与描述 F11。存储逆算、线性读出和单影线碰撞分别验证。每 256 步监测，开发只看末步。仍按 D 对 C 及初值评判，不用合成样本决定真实系数。

<a name="dynamic-balance"></a>

## 人工验证结论｜训练途中要不要改权重

**动态调权未通过双种子判据。保留预检后固定系数的方案。** 追慢任务恢复 13.0% 和 29.0%，却给随机遮挡过度加权。先验证学习信号再调权恢复 13.6% 和 23.0%，未过 25% 线，且第二个种子没有胜过自身平均配比。

[实验报告](../../experiments/20261221_dynamic_balance_v1/reports/20261221_screen/review.md) · [离线曲线](../../experiments/20261221_dynamic_balance_v1/reports/20261221_screen/curves.html) · [运行复核](../../experiments/20261221_dynamic_balance_v1/reports/20261221_screen/reproduce.md) · [全部判据和结果](../../experiments/20261221_dynamic_balance_v1/reports/20261221_screen/verdict.json)

- 多任务训练 F01。每个种子四组从相同参数出发，关系、自然配对分别允许或阻止梯度进入编码器。每种方案四组和两种子共用同一条系数表，额外参考网只看已经走过的训练步骤。两条事后固定均值表只用于分析时机。
- 价格和背景 F02、F03、F05。走势学好后的保护两法均过。差值受压制时，先看信号的方案对新增一根救回约四成，对换背景只救回 7% 和 16%。单个总损失会掩盖这个差别。
- 描述与复用 F11。前高前低、方向、先后只做下降保护。可逆存价和人工行情读头都不能确认市场语义。若后续在真实行情上检验，仍按下方固定方案分看差值两项、主干梯度和描述曲线。不会把人工行情的权重直接套到真实训练。

<a name="price-relation-calibrated"></a>

## 校准原理｜开训前用训练行情校准五项任务

**用户已选定预检校准后固定系数。** 研究问题仍是同一根 K 线放进不同历史后，编码器能否理解它的位置和作用。差值和遮挡的合成梯度差异促成这次修改。当前尚未进行真实行情的神经训练。

[模型与启动](../../experiments/20261221_price_relation_gpu_v3/README.md) · [计算与复核](../../experiments/20261221_price_relation_gpu_v3/AUDIT.md) · [预先判据](../../experiments/20261221_price_relation_gpu_v3/DECISION.md) · [地址和合成证据](../../experiments/20261221_price_relation_gpu_v3/reports/20261221_release/review.md)

- 多任务训练 F01。只用训练行情，先在五项均回传的 D 组估计，再换母对重跑原配方和唯一候选。五项参考比例仍为 25%、20%、10%、40%、5%，每项调整上限为原系数两倍，下限一半。两个种子的五项总偏离均减小才采用候选，否则保留原系数。正式训练中不再调权。
- 历史记忆 F02、相邻更新 F03、容量分配 F05。仍用 512 根一分钟线，30 个学习坐标与两个固定开盘位置统计。新增一根与更换背景的差值监督各占差值项的一半。逐格还原、孤立影线和背景交互分别验。
- 描述与复用 F11。两种子各四组从零跑 4096 步，只切换关系与自然配对回传。17 个时点只监测，开发只看末步。旧判据和样本限制全部保留，交叉题仅作诊断。梯度接近参考份额不能代替语义进步的证据。

<a name="price-relation-curves"></a>

## 上一版｜同一根 K 线进入不同历史，模型记住了什么

**2026 年 12 月 21 日。未校准版本保留作审计记录，当前入口见上方训练区校准方案。** 研究问题不变。同样一根阳线，前高不同，收于前高之上、盘中越过又收回、从未触及是三种含义。训练以价格和搭配关系提供信号，冻结后考单条行情的描述。

[架构与五项损失](../../experiments/20261221_price_relation_gpu_v2/README.md) · [预先判据](../../experiments/20261221_price_relation_gpu_v2/DECISION.md) · [数学与实现](../../experiments/20261221_price_relation_gpu_v2/AUDIT.md) · [上机前复核](../../experiments/20261221_price_relation_gpu_v2/reports/20261221_release/review.md)

|研究问题|训练与核验|解释边界|
|---|---|---|
|历史精度 F02、容量分配 F05|开盘差进入注意力。每个 512 根窗口存一份可逆记录，快速读取 30 个学习坐标和两个开盘位置统计。单独测两部分。|固定统计解除首版隔 64 根的位置重复。保价靠记录，语义能力看冻结后答新题。|
|滑动更新 F03|撤掉滑出的一根，与共同历史对齐。差值总权重 20%，新增四字段和同根换背景各 10%。|只记末根或单纯相加会在跨历史的差值中抵消。两种子 D 组另须在完整开发集超过零输出，按时间块重采样的 99% 下界须为正。|
|同步混训 F01|两种子内分别复制初值，四组只切换连续关系和自然配对向主干回传。各 4096 步，五项每步同训。每步测梯度大小、冲突与实际更新方向。|每 64 步作图。系数、实际主干梯度、优化器参数位移三者分开。|
|描述与复用 F11|步零起每 256 步冻结测前高前低、整窗方向、极值顺序、低波动后越界。训练和监测分列。每种子输出离线图和逐步原数。|只按末步全开发集判。D 对 C 及初值的增益至少 3 点、区间下界为正，方向、先后、低波动和价格保护不放宽。交叉题只诊断。|

主问题覆盖 2641 个母对。交叉题 1098 对只作诊断。12,075 个上影和下影案例分近远逐层核对。只完成真实数据算术与人工行情测试。 没有 CUDA 训练成绩。未解决合约反向样本覆盖，最终留出继续封存。

<a name="price-relation-gpu"></a>

## 已暂停的首版｜开盘位置与差值反例

**2026 年 12 月 21 日。未开训，已由上方新版取代。此处保留首版判据和反例。** 假设当根最高 102、收盘 101。前高为 100、101.5、103 时，这根线分别收在前高之上、越过又收回、没有越过。训练只提供连续价格与组合的来源。冻结后单独考这三个含义，并镜像考前低。

[架构与混训](../../experiments/20261221_price_relation_gpu_v1/README.md) · [事前判据](../../experiments/20261221_price_relation_gpu_v1/DECISION.md) · [代码审计](../../experiments/20261221_price_relation_gpu_v1/AUDIT.md) · [资格与证据边界](../../experiments/20261221_price_relation_gpu_v1/reports/20261221_release/review.md) · [开训前复核与两个反例](../../experiments/20261221_price_relation_gpu_v1/reports/20261221_preflight_audit/review.md)

**开训前复核。** 每路 131,072 个自然窗口，四组同种子共用地址。保留原训练与判定条件。完整记录可以找回历史开盘差，32 维投影无法区分某些相隔 64 根的开盘差移动。即使不读历史，差值任务也能超过零参照。判断背景作用需要结合主比较、末根参照和交叉题。

|问题|本轮做法|决定|
|---|---|---|
|记住了什么　F02 历史精度、F03 滑动变化、F05 记忆分配|每个时点只取此前含当前 512 根同合约一分钟线。八头时价注意力汇总历史，写入开盘差。完整记录可逆，固定投影不读末根。|分开核对价格格与快读。仅改一根上影或下影，在近端和远端分开记录每一步是否仍有区别。|
|哪些训练帮助表征　F01 同一步混训|价格、差值、遮挡、连续关系、自然配对全算。A 两项辅助都不回传，B 只回传关系，C 只回传配对，D 均回传。每个种子四组共用初值与批次，各 4096 步。|先验 D 相对 C 及初值，B 对 A 看复现，D 对 B 查是否伤害低波动后突破。|
|能否独立复用　F11 冻结考新题|开发 2641 个母对，主判用单条自然行情。两个种子均需增益至少 3 点、配对时间块 99% 区间下界为正，并保护方向、顺序、低波动越界和价格。|交叉 1098 对低于 2000 对，按原案只作诊断。不得用排序替代单条结果。未解决合约反向保护，不开放最终验收。|

<a name="price-relation"></a>

## 上机前的合成研究｜同一根阳线放在不同的历史里，模型能读懂什么

**2026 年 12 月 21 日。本阶段的建议已落实到上方独立 GPU 实验。** 同一份可逆记录既要保价格，也要让简单读法认出历史与当根的关系。分开检验顺序、常见搭配、单条描述和孤立证据。 本次只在人工行情上运行模型，真实行情仅限训练区固定算术。无晋升，不打开最终留出。

[切换历史和当根看答案](../../experiments/20261221_crossed_identity_v1/reports/20261221_screen/compare.html) · [结构、张量与数学](../../experiments/20261221_relational_attention_v1/reports/20261221_screen/math.md) · [四组同题成绩](../../experiments/20261221_relational_attention_v1/reports/20261221_screen/review.md) · [冻结后再查交互](../../experiments/20261221_crossed_identity_v1/reports/20261221_screen/review.md) · [下一次 GPU 该解决什么](../../experiments/20261221_crossed_identity_v1/reports/20261221_screen/gpu.md)

|研究问题|这次学到了什么|下一决定|
|---|---|---|
|一份记录如何保留逐根价格与先后　F02、F03|512 根同周期行情。历史的高低收相对末收有多远、相隔几根，一起交给八头注意力。学习结果可逆地加进过去开盘差。首开锚另存。差值以同背景平收为参照，遮住能抄价的末行。|价格格误差上界 0.005 对数基点。逆算和固定投影的弱读取分别验证。孤立影线能保存，学习读取仍弱。|
|如何让训练摆脱波动强弱配对的捷径　F01、F05|同一步价格快读、写入差值、遮挡、连续价格关系和自然配对。交换组合也各有正确价格关系。人工同高低顺序题从约 50% 升至 72%，固定分段价格约 80%。|关系梯度在二维架构内有收益。二维加权没有通过独立优势条件。下一次固定架构，检验关系和自然配对各自的梯度。|
|训练后学会了多少语义　F11|冻结后，两段历史和两根新线构成四条记录。波段题的组合总分胜出 91% 至 94%，四条都答对只有 23% 至 30%。单改远端影线接近猜测。|主考单条自然行情、顺序和罕见变化，不能按组合胜率交付。真实训练区有 4478 对可出交叉题，完整历史与开发覆盖必须另查。|

<a name="sliding-innovation"></a>

## 前次研究｜新价格进入旧历史，什么必须一致，什么应当改变

**2026 年 12 月 21 日。当时的自然配对提案已由上面的价格关系问题取代。** 保持每次收盘一份 512 根同周期向量。将移出和新写入分开，检验同一价格变化在不同背景中能否留下可迁移的含义。 本批没有真实神经训练，不晋升，不开最终留出。相邻两窗的原始差保留为诊断，训练使用同一背景下的差值。

[先动手交换两根 K 线](../../experiments/20261221_sliding_innovation_v1/reports/20261221_screen/compare.html) · [结论与代价](../../experiments/20261221_sliding_innovation_v1/reports/20261221_screen/review.md) · [张量和推导](../../experiments/20261221_sliding_innovation_v1/reports/20261221_screen/math.md) · [唯一一次定位](../../experiments/20261221_window_resolution_v1/reports/20261221_screen/review.md) · [上机研究建议](../../experiments/20261221_window_resolution_v1/reports/20261221_screen/gpu.md)

| 问题 | 结论 | 如何处置 |
|---|---|---|
| 第 513 根究竟写入了什么　F02、F03 | 旧记录移出第一根，末尾暂放平收，再同真实新窗相减。共同 511 根价格格一致，末行保留新价。 | 只把倒数第二行变化交给差值头，挡住能直接复制的末行。保留单份 2048 项整数记录，首开锚另计。 |
| 同一根变化合不合背景　F01、F05 | 两段历史和两个新事件交叉配对，单靠其中一方的可加分数只能平局。共同 511 根的还原格价完全一致。合成交叉配对梯度使强弱配对增加 14.82 / 16.20 点，独立波动顺序增加 5.22 / 7.59 点，仍落后固定波动公式，学习快读误差上升。真实只做固定算术。 | 四项同一步，主比较只改变配对是否回传。不能将一次关系得分解释成概率。末端读法不能区分同一均值跨度内的任意次序。 |
| 市场信号能否测清　F11 | 11570 对同合约整周对齐训练窗。每对 224 问平均后固定强弱近端比错位高 3.60 点。平均记录字节上界 2917，最大上界 3270。 | 一对一票，保留末根同题和固定统计。正式设计独立核对开发覆盖、配对精度、价格和方向保护。 |

<a name="price-emergence"></a>

## 前次研究｜价格能教会模型什么，相似度监督还有没有必要

**2026 年 12 月 21 日。当时建议的同钟点配对已被上面的滑动背景问题取代，保留旧证据。** 在价格精度受保护的同一份 z 上，区分从价格学习后能读出的结构与显式相似度带来的额外收益。 真实网络训练为零。合约反向覆盖不足仍未解决，禁止晋升或自动开启最终留出。

[切换问题、种子和训练曲线](../../experiments/20261221_price_emergence_v1/reports/20261221_screen/compare.html) · [四组结果](../../experiments/20261221_price_emergence_v1/reports/20261221_screen/review.md) · [架构与数学](../../experiments/20261221_price_emergence_v1/reports/20261221_screen/mechanism.md) · [同钟点真题](../../experiments/20261221_clock_twins_v1/reports/20261221_screen/review.md) · [一次 GPU 方案](../../experiments/20261221_clock_twins_v1/reports/20261221_screen/gpu.md)

| 问题 | 目前的证据 | 决定 |
|---|---|---|
| 从价格本身能否读出结构　F01、F05 | 在人工新行情上，未训练格号的波动顺序线性读取为 48.93%，只给编码器重建梯度后为 73.37% / 72.69%。方向基本维持初值，专用波动统计为 76.11%。 | 保留价格自监督基线，不声称已经获得通用语义。 |
| 显式相似度有什么额外价值　F01、F11 | 对比重建、差值、遮挡同训，增加配对梯度带来的遮半窗检索增益为 16.65 / 17.63 点，旧方向交换题却下降 20.12 / 15.04 点。 | 按用途判断，不能让检索加分抵消方向损害。 |
| 一份记录能否回答不同问题　F02、F03、F05 | [旧三窗](../../experiments/20261221_price_emergence_v2/reports/20261221_screen/review.md)中 1909/3769 的方向和波动答案相反。[冻结核验](../../experiments/20261221_order_witness_v1/reports/20261221_screen/review.md)中全段均值未能稳定读内部顺序，旧题未排除时段线索。 | 保留 512 根和一份可逆格号向量，提问时区分前后半。原三窗题与全段均值读顺序关闭。 |
| 如何验证真实收益　F11 | 训练区 11708 对同合约同星期时刻，按真实身份拼回两段，时钟必然平分，固定强度 82.17%，方向均值 44.26%。 | 新题有研究资格。实际模型要另考完整状态、相同预算的价格算法、顺序和转折保护。 |

<a name="precision-contract"></a>

## 前次研究｜守住逐根价格以后，向量夹角能否学到波动节奏

**2026 年 12 月 18 日。当时建议比较两种配对，已由上面的新问题取代。** 目前无 CUDA 训练入口，不用租卡。价格算术和人工网络筛查通过，市场上的识别能力待检验。原反向合约覆盖不合格仍保留，禁止晋升和开启最终留出。

[切换品种和训练曲线](../../experiments/20261218_precision_transfer_v1/reports/20261218_screen/compare.html) · [主实验](../../experiments/20261218_precision_contract_v1/reports/20261218_screen/review.md) · [冻结复核](../../experiments/20261218_precision_transfer_v1/reports/20261218_screen/review.md) · [架构与数学](../../experiments/20261218_precision_contract_v1/reports/20261218_screen/architecture.md) · [下一次 GPU 验证建议](../../experiments/20261218_precision_transfer_v1/reports/20261218_screen/gpu.md)

| 决定依据 | 结果 | 边界 |
|---|---|---|
| 单向量价格保护　F02、F03、F05 | 同样 3072 字节，2048 个 12 位坐标。真实训练区 12322 窗，开盘平均误差由 0.9945 降到 0.0018 对数基点。 | 逐项格点化有损，逆映射保护格号。公式回放不计神经学习进步。 |
| 重建、差值、相似、遮挡同一步　F01、F11 | 两种子互补组相对重叠组的合成检索均分高 12.21、6.84 点，方向题低 6.25、12.11 点。 | 波动与方向必须分开判断。辅助重建和差值也有代价。 |
| 保存后比较　F11 | 2048 组独立人工三窗，互补组原生角度正确率 76.86%、77.10%，专用统计 73.58%。真实训练区未学习夹角 49.80%，可见强度公式 57.42%。 | 人工与真实题不能直接比。同容量同预算下，互补和重叠配对哪种能在真实行情上提升波动顺序检索，并守住方向与价格？ |

只有另行实施才建立一套新 GPU 目录，先冻结真实题目、功效与预算。不得把精确回放当作语义或恢复旧实验。

<a name="single-vector-geometry"></a>

## 前轮研究｜只保存一个 K 线向量，能否兼顾逐根细节与直接比较

尺寸勘误。第一份封存说明误写为 216→24。两项合成实现均为 8×24+32=224→24，代码、权重及数值结论不变。

**2026 年 12 月 18 日。保留单向量目标。相似度线性变换与正负响应两份配方结案，等容量价格参照与组内定位均有未通过项。原四组保持暂停，无 CUDA 计划，不租卡。** 已完成两次 CPU 人工行情对照和两次训练区等容量算术。没有执行市场神经权重，不能把算术恢复的峰谷写成学习成果。旧合约反向保护未解除，最终留出封存。

[交互查看维度、种子和品种](../../experiments/20261218_conditional_frame_audit_v1/reports/20261218_screen/results.html) · [结论和代价](../../experiments/20261218_conditional_frame_audit_v1/reports/20261218_screen/review.md) · [单向量张量与数学原理](../../experiments/20261218_single_vector_asymmetry_v1/reports/20261218_screen/math.md)

| 关心的问题 | 这次拿到的证据 | 决定 |
|---|---|---|
| [容量与联合监督](../../experiments/20261218_single_vector_metric_v1/reports/20261218_screen/review.md)　F01、F05 | 真实训练窗上，128 维仿射读取的平衡局部量解释率上限为 23.94%，1536 维为 98.37%。合成同一步联合重建、差值、遮挡、相似度。 | 容量按字段和问题估计。换坐标能保护固定读取，但合成检索增量未在两种子达线。 |
| [方向与波动](../../experiments/20261218_single_vector_asymmetry_v1/reports/20261218_screen/review.md)　F05、F11 | 非对称响应降低波动顺序识别，差值误差也增大。 | 停止该结构。 |
| [漂移与转折](../../experiments/20261218_price_frame_audit_v1/reports/20261218_screen/review.md)　F02、F03 | 只保每组净位移，四价平均误差下降 95.93%，连续八窗全对少 2.152 点。 | 2 点保护线保持不变。 |
| [单独读取与整体比较](../../experiments/20261218_conditional_frame_audit_v1/reports/20261218_screen/review.md)　F02、F11 | 同一份算术记录能回读强度，直接夹角 51.10%，读取后比较 57.42%。逐根价格条件投影能稳定保住同位峰谷，开盘平均误差由 0.732 升到 0.994 基点，未通过。未执行真实神经网络。 | 开盘保护未达线，停止。 |

不对当前方案继续改斜率、换基、调权重或加训。重开须有新的独立证据，先证明价格单项与整体误差可以兼容，保留同一份状态的独立检索对照。

<a name="stable-patch-context"></a>

## 前轮研究｜每根都能回看，整窗向量也记住了吗

**2026 年 12 月 18 日。原互补分钟四组暂停。保留逐根回读和 512 根共同题面。整窗稳定性与加入更早历史均未过，本配方结案，不安排 GPU。** 真实报价仍由原行情保存。中间位置的状态只描述本窗内的历史，需要当时的实时记录就只取截至该根的已收盘行情生成。

[看两种读取与窗口滑动](../../experiments/20261218_stable_patch_context_v1/reports/20261218_screen/compare.html) · [完整结论与下一项结构问题](../../experiments/20261218_stable_patch_context_v1/reports/20261218_screen/review.md) · [架构张量和推导](../../experiments/20261218_stable_patch_context_v1/reports/20261218_screen/architecture.md) · [判据](../../experiments/20261218_stable_patch_context_v1/README.md)

| 要查的能力 | 本地证据 | 判断 |
|---|---|---|
| 逐根能否用到远端　F02、F03 | 1024 根人工配对题，固定组逐根八次全对均为 100%。只读末 512 根或切断回读均为 50%。 | 通路有效。固定算法也能全对，不能据此宣布学到真实行情语义。 |
| 只存一行能否稳定使用　F05、F11 | 同一题只给整窗向量，两种子八次全对仅 68.0% 与 67.2%，未过 80%。固定原点消除槽位变动，学习收益不一致。 | 整窗行在逐根回读以后汇总，能否在不带逐根表的条件下保持稳定，并回答保存后才提出的问题？ |
| 额外 512 根是否值得付费　F01、F11 | 训练区 6379 对同题核对，真历史对互换的误差下降为 −0.183%。只缩幅就取得表面改善的 97.2%。 | 不扩大默认长度。不得解释为其他任务没有长程信息。 |

只保留回读前后汇总的结构假设。须先检查存后提问与长度错位，保持原 512 题面、强基线和既有门槛。没有自动训练。 旧合约反向覆盖不足继续保留，禁止晋升或开启最终留出。

<a name="time-price-research"></a>

## 前轮研究｜哪些远处信息值得写入 K 线向量

**2026 年 12 月 18 日。原互补分钟四组暂停。时间与价格几何、整窗回读补验和事后给例子的原配方全部结案。仅建议一次远端信息机制验证。尚无新 CUDA 入口，不启动、不租卡。** 本轮仅执行合成网络和训练区算术，没有市场模型结论。旧合约反向题有效块 14.98 仍未过 16，禁止晋升与解封最终留出。

[前轮 GPU 研究建议与架构](../../experiments/20261218_remote_information_v1/reports/20261218_screen/proposal.md) · [真实证据与停止规则](../../experiments/20261218_remote_information_v1/reports/20261218_screen/review.md) · [时间和价格的数学推导](../../experiments/20261218_time_price_geometry_v1/reports/20261218_screen/math.md)

| 问题 | 这轮能确认的事实 | 处置 |
|---|---|---|
| [时间和价格怎样互动](../../experiments/20261218_time_price_geometry_v1/reports/20261218_screen/review.md)　F01、F05 | 单一旋转价格分量会把远价当近价。高斯距离的近价偏好可证明，同价回访合成题上未训练网络已经满分。 | 保留时间 RoPE 与可消融的价格项，不把几何先验算成训练收益。 |
| [逐根事实和整窗语义](../../experiments/20261218_window_readback_v1/reports/20261218_screen/review.md)　F02、F03、F11 | 独立整窗回读相对截断提升，未可靠超过自身初值。训练区 512 根原始四价逐窗无损负载中位 2,099 字节。 | 事实保存在报价记录，单独汇报向量读价误差。禁止通过附带原价获语义分。 |
| [先存后给两个例子](../../experiments/20261218_example_correspondence_v1/reports/20261218_screen/review.md)　F05、F11 | 合成过程对照可区分，专用公式也能满分。真实同步合约直接比相对四价已答对 3,828 / 3,832 对。 | 停止用这个问题筛选模型。 |
| [遮住中间 64 根，远处历史还有用吗](../../experiments/20261218_remote_information_v1/reports/20261218_screen/review.md)　F01、F02、F05、F11 | 在 15,673 对训练期历史中，真远端比错配远端的顺序误差低 0.709%，但固定混合比恒零高 7.08%。可以研究能否利用远处信息，不足以证明模型优势。 | 新研究须同时胜过只看附近、零步、恒零、简单算术与错配，保留严格同钟点样本不足的限制。 |

关键限制是统计分辨率。按训练块方差粗算，开发区 27 块的单项 95% 半宽可能约 0.82 个百分点。只支持验证足够大的机制效应。旧方案没有新增预算，下一次正式实现仍待独立授权与预检。

<a name="clock-gpu"></a>

## 暂停实验｜相似度看不到同一分钟，还能学会先后吗

**2026 年 12 月 18 日。用户已暂停 24 轮训练。三版均未开训，以下保留原协议。** 上次合成筛查中，结构对先后的辨别提高，也更容易在平稳位置报告峰谷。本轮要确认这份取舍是否出现在真实行情，尤其在完整窗口上能否保住逐根价格和转折。

**[图解技术报告 · K 线向量怎样记住先后](../../experiments/20261218_disjoint_clock_gpu_v3/reports/20261218_technical_guide/technical-report.pdf)**　·　[网页版可切换四组观察](../../experiments/20261218_disjoint_clock_gpu_v3/reports/20261218_technical_guide/technical-report.html)。第 1 至 3 页讲一个窗口怎样保存和读回，第 4 至 5 页看四组训练，第 6 至 8 页看评测和判断。

[架构与训练入口](../../experiments/20261218_disjoint_clock_gpu_v3/README.md) · [事前判据与停止规则](../../experiments/20261218_disjoint_clock_gpu_v3/DECISION.md) · [逐文件审查与可复核材料](../../experiments/20261218_disjoint_clock_gpu_v3/AUDIT.md)

| 要确认什么 | 本轮如何回答 |
|---|---|
| 结构能否从不同分钟看出同一段的先后（F01、F05） | 只用结构系数，在 1,795 对同期合约上比较每 64 根的前后两半。交错给出奇偶分钟并交换角色，再用两个完整窗口问同一题。加同分钟、同开盘时段异日和固定振幅等对照。 |
| 一个已保存的状态是否保住细节（F02、F03、F11） | 512 个预测涨跌和 64×8 个结构系数共同占 2 KiB。核对 11,214 段单窗的方向、振幅与四价。在 64 次滑动中追踪 25,529 个真实峰谷及 44,163 个非转折位置。分开报告漏掉、报反和凭空增加的峰谷。 |
| 如何归因 | 同种子四组同初值、批次、八份视图和独立优化器，每步共同训练内容、差值、遮挡、同合约相似、合约差异、同期共同变化与跨合约相似。只改变两项相似度如何配对及是否回传。原配方、同分钟、互补分钟、互补但截断梯度，第三组为唯一候选。 |

种子 42、43 各四组，每路 24 轮、11,952 步。判定只用最终权重与指定初值。交错题和完整窗口各自要求相对原配方与同分钟组都提高至少三个百分点，区间下限为正，并胜过初值和截断组。误报增量区间上限要低于两个百分点，另须守住方向、振幅、连续峰谷与真实四问。未决项单列。合约反向有效块 14.98 仍未达到 16，禁止晋升与解封最终留出。

### 怎样分清训练时间和方法的作用

同样的 3,832 对训练行情，前八轮的输入、合约角色、遮挡和原版一致。再连续增加两段八轮，学习率与优化器状态不中断。每组同种子实际曝光 95,616 对次，数据覆盖没有随训练步数扩大。

- 第 0、1、2 轮和之后每两轮保存一次权重，共 14 点。双种子全部完成后统一重放，避免一边看开发成绩一边调整训练。第 8、12、16、24 轮保留完整断点。
- 每点看相同位置的局部和完整顺序、早段及全窗方向与振幅、连续峰谷、分层误报和四价。训练窗口与开发窗口分开画，前者只有两次相邻观察，后者有 64 次。原覆盖与正式判据不变。
- 第 24 轮分别对比第 8、16、20 轮，检查每组自身变化和互补组相对其他三组的优势变化。336 项诊断差异同时校正，独立于原 82 项比较。若互补组末期仍提高，能力上限保留未决。若后期变化区间严格在 ±1 分内，且两个种子相对同一必要对照的区间上限均低于 3 分，才说明这份预算下增益有限。证据不足保留未决，不自动加训。

### 开训前发现的两个评测风险

- **顺序分可能来自位置。** 把价格变化全部清零，两个未训练模型的原全窗分仍为 100%。错日对照会拦住这个极端例子。新增 1,710 对同品种、同一时间块的对照，先减去另一段历史在相同位置的表示再评分。空行情在两个种子上都回到 50% 平局分。
- **窗口滑动后，局部信息可能根本没变。** 原 441 次相邻比较里有 440 次看到相同的局部输入。保留原题，再分别核对刚能确认、即将移出窗口的峰谷及非转折误报。两类位置来自不同事件，不把差值当遗忘率。

四组在同一批时点补测。新增 28 项末步比较和 252 项曲线比较分开校正。原判据不变，原判据和新增检查都通过才支持把收益归于这次观察方式与梯度的改变。

本机只运行合成网络及真实行情算术。发布提交 <code>fbed3ea</code>。原计划由用户在 AutoDL 预检，实测更新、曲线评测、保存和导出成本。估算超过 6 小时不签发计划，通过后单独启动。结果看 download/curves.html、curves.csv、trajectory.json 和复核包。

<a name="disjoint-clock"></a>

## 本轮上机依据｜保住每分钟的变化，能否学出行情的先后顺序

**2026 年 12 月 18 日。建议一次真实 GPU 机制验证。合成筛查已结束，真实训练尚未启动。** 以下为正式实现前的研究判断，现行入口见[时间与价格](#time-price-research) · [暂停的四组对照](#clock-gpu)。最终留出继续封存。

[两个因素的首次筛查](../../experiments/20261218_scale_and_shift_v1/reports/20261218_cpu/review.md) · [相似度定位结果](../../experiments/20261218_disjoint_clock_v1/reports/20261218_cpu/review.md) · [架构与数学证明](../../experiments/20261218_disjoint_clock_v1/reports/20261218_cpu/proof.md) · [上机设计和停止规则](../../experiments/20261218_disjoint_clock_v1/reports/20261218_cpu/gpu.md)

| 问题 | 目前得到的证据 | 决定 |
|---|---|---|
| 短促折返能否得到足够的训练信号（F02、F03） | 逐根误差加全部起点的多尺度均值误差，使等平方和的收盘误差受到的走势惩罚最多相差两倍。固定分组下连续峰谷分提高，平均所有起点时未显示额外增益 | 保留数学保护，检查方向代价。不能把理论界限换算成准确率 |
| 如何避免旧行情随着窗口移动被重新分组（F11） | 保留 512 个位置，聚合每个位置所在的全部 2、8、32 根区间。内部逐根输出共享同一邻域。第一批合成对照中四项分组比较的连续峰谷分均改善 | 验证边界、平收误报及真实反向配对，单纯稳定不能代替正确 |
| 一份 embedding 怎样同时回答细节和描述（F02、F05） | 2 KiB 内保存 512 个学习得到的收盘变化及八列各 64 个时间系数。拿走逐根列，合成试验中仍可用独立线性读取早段方向和振幅 | 无输入旁路，读价和结构分开核查。未解决四价无损还原 |
| 如何验证学习到的相似性（F01、F05） | 原相似度任务拿 14.1% 的合成波动顺序题。两份观察不共用同一分钟，原网络直接比较结构系数得到 65.5% / 67.2%。固定振幅法仍有 85.7%。非转折误报上升 | 双种子过研究线。原配方失败保留。下一步只验证真实增益与代价，不晋升 |

每次更新保留内容重建、向量差值、遮挡、同窗相似、合约独有变化、交叉估计和同期辨认。另有独立振幅观察层。真实训练区算术表明，八选一顺序题仅靠振幅已达 97.7%，只作基础检查。下一步建议考察更局部的先后关系，用原配方、相同可见分钟、互补分钟、截断相似度梯度四组，继续检查同字节固定法、零步、常规全窗与误报。原合约反向保护有效块 14.98，未达 16，禁止据此开放资格。

<a name="capacity-readout"></a>

## 上次真实训练｜较长走势学到了，滚动后的旧转折仍不可靠

**2026 年 12 月 18 日。两种子、两组均已完成开发评测。这份配方结案。** 每次收盘用最近 512 根一分钟 K 线生成一份向量。训练时允许保存 512 个数的 B 比只能保存 48 个数的 A 更能描述一段行情，但两个模型在主要问题上都落后于同存储预算的固定参照。保留固定参照和原有模型资产，不晋升，不开放最终留出，无新训练排队。

[开发复核与证据](../../experiments/20261217_memory_mechanisms_gpu_v1/reports/20261218_development_fa15a98f/review.md) · [原判据](../../experiments/20261217_memory_mechanisms_gpu_v1/DECISION.md) · [训练前审计](../../experiments/20261217_memory_mechanisms_gpu_v1/AUDIT.md) · [原始判定及区间](../../experiments/20261217_memory_mechanisms_gpu_v1/reports/20261218_development_fa15a98f/decision.json) · [资产清单](../../experiments/20261217_memory_mechanisms_gpu_v1/reports/20261218_development_fa15a98f/archives.json)

| 研究问题 | 同一批开发行情的结果，种子 42 / 43 | 如何影响决策 |
|---|---|---|
| 数据和位置能否核对（F01、F11） | 本机从同一缓存复算原始地址、上限和四组固定参照，结果一致。用完整收盘变化能读对所有受测峰谷 | 保留同位置、同背景反转和错配对照 |
| 更多存储有何价值（F02） | 同一独立读法，B 比 A 的方向高 8.50 / 8.19 个百分点，振幅高 5.66 / 4.89 个百分点。把 B 事后压至 48 维，方向反而落后 A | 保存预算与训练时的约束都要交代。仅加维度不能解决细节 |
| 读头漏了多少（F03） | B 原头连续峰谷分 2.86 / 2.88，冻结向量后另作线性校准为 4.62 / 4.62。相同校准办法用在零步向量上有 12.37 / 12.66 | 原头漏读了一部分。此次训练后细节的线性可读性也下降，尚不能断言信息彻底丢失 |
| 滑动后能否再认出旧转折（F05、F11） | 3,516 对真实峰谷中，B 原头只在 9 / 5 对上连续两窗都认对峰和谷，与错配的差距未确认。同字节固定法为 379 对 | 关闭本次配方，保留粗描述进展。查询能力、检索语义和独立验收仍待解决 |

[原预检](../../experiments/20261217_capacity_readout_gpu_v1/reports/20261217_autodl_coverage/review.md)的合约反向题有效时间块仍为 14.98，未达 16。[按品种与方向等权的 16.37](../../experiments/20261217_capacity_readout_gpu_v2/reports/20261217_coverage/review.md)只作补充。原保护结论未决。即使只看数值，两项描述和转折稳定性也均未通过与固定法的比较。

**该批结束时提出的定位问题，后续已在上文执行。** [复核中的算术反例](../../experiments/20261217_memory_mechanisms_gpu_v1/reports/20261218_development_fa15a98f/loss-arithmetic.json)表明，每个尺度先取平均再等权，会低估某些短折返的代价。九级合并也会随窗口起点改变相邻分组。重新立项前，要能在相同存储条件下区分损失的尺度偏好和分组移位的影响，同时保留固定参照、粗走势和反向题。不得用本次结果另挑读头、种子或步数。原训练已结束，只待核对服务器完成标记及两个完整包的离机回执。

<a name="growing-history"></a>

## 机制探索前的研究｜让过去的 K 线留在同一个位置，能让模型一直答对吗

**2026 年 12 月 17 日。暂不采用本次变长训练。保留一次容量与读取诊断的研究建议，正式 GPU 代码暂停。** 原来的命令不适用。真实行情只做训练区价格算术与开发区地址检查，没有启动真实模型。

第 95 根若已由左右两根确认是局部峰，后面出现更高的价格也不改变这一事实。只要三根仍在历史里，查询同一个时间都应答对。我们在合成行情中把历史固定在左边，新行情依次写在后面，到上限才换起点。另两组分别让相同行情靠右、用满 512 根逐根滑动。后两组经常改口。贴左虽然稳定，把答案错配到另一段行情仍能拿到很大一部分分数。

| 已解决的问题 | 证据 | 处置 |
|---|---|---|
| 历史位置与转折（F02、F11） | 同一背景只反转两步顺序，在相邻两次收盘各问峰和谷。每种子 384 段，原读头只全对 3 和 11 段，均低于预定 20 段。第二种子振幅也退步 | [直接变长替换结案](../../experiments/20261217_growing_history_v1/reports/20261217_cpu/review.md)，保留换起点与地址诊断 |
| 读取与表达容量（F02、F03、F05） | 贴左同一批 96 数状态换独立线性读取，全对 58 和 65 段。同权重压到 24 个数后为 28 和 8 段 | [复算与辅助地址修正](../../experiments/20261217_growing_history_v2/reports/20261217_cpu/review.md)。评测分开看训练头、独立读法、同权重压缩，不能换头改判 |
| 真实行情能否出题（F01、F11） | 真实月份合约训练区有 10,248 对同合约、同位置、同原始报价变化幅度但顺序相反的局部峰谷 | [通过题面资格](../../experiments/20261217_confirmed_turns_v1/reports/20261217_cpu/review.md)。不同背景不能当成严格干预，开发覆盖与模型表现尚未验证 |

**下次值得验证的问题**是每根收盘只留一个状态，扩大可存空间后能否在真实行情中反复答对同一历史事实，同时保住方向、振幅与合约自身变化。建议满 512 根作统一观察条件、同宽九级合并，两组训练分别保留 48 和 512 个数。再把同一大状态离线压为 48 个数。每步七项联合训练，振幅诊断不回传主干。原头失效但独立读取有效就先查训练目标。单次准确却跨窗失效就先查写入地址。大状态仍无改善就停加维度。仅方向进步不得宣布分钟记忆成功。

[GPU 诊断设计、四项检查和退出条件](../../experiments/20261217_growing_history_v1/reports/20261217_cpu/gpu.md)。统计覆盖、实际梯度、恢复和资源预算要在独立实现中核对。没有新的自动队列，最终留出继续封存。

<a name="boundary-audit"></a>

## 前次研究｜问同一个已发生的转折，窗口每滑动一根还能答对吗

**2026 年 12 月 17 日。原小模型未能跨窗稳定辨认峰谷，交界网络和平移损失均关闭。全地址评测通过算术灵敏度筛查，建议一次保存容量验证，尚无正式 GPU 入口。** 真实样本只核训练区算术及开发地址。最终留出继续封存。

[完整复核与数学限制](../../experiments/20261217_boundary_audit_v2/reports/20261217_cpu/review.md) · [GPU 决策卡草案](../../experiments/20261217_boundary_audit_v2/reports/20261217_cpu/gpu.md) · [原八处与修复记录](../../experiments/20261217_boundary_audit_v1/reports/20261217_cpu/review.md) · [全地址复算](../../experiments/20261217_address_resolution_v1/reports/20261217_cpu/review.md)

**历史与逐根更新 F02、F03。** 512 条独立合成历史各长 575 根，每份取 64 个满窗。七个对齐考点里有 1,897 个峰谷。原 48 维基础组在指定相邻两窗都答对的只有 39、38 个，换独立线性读取为 108、85 个。单次的交界效应方向不一致。不能用长段正确率代替逐根记忆，也不能断言编码器已丢掉所有细节。

**架构和训练 F05。** 保留无回看的九级合并、七项共同梯度、振幅只读。原收盘分项对同一个小尖峰残差最高可相差五倍。消除这项位置偏差、加入相邻原始信息或两者结合均未达标，到此停止。单个 48 维状态配固定仿射整窗读法受输出秩限制。原提案同时改变训练时的梯度与保存空间，需要同权重对照。

**数据与评测 F01、F11。** 保留固定题作为衔接。改用前半窗 225 个方向、81 个平均振幅比较和全窗 481 个可能反向位置。按母窗和共同时间块处理。原反向题估算分辨差距 3.80 点，全地址为 0.86 点，2 点保护线不变。仅为训练区固定法情景，真实模型的区间仍待实测。

**下一步。** 独立准备同宽 48 与 512 的训练对照，加入同权重离线压缩读法。冻结资源、校准和稳定性判据后再由用户启动。 保留同成本固定法、零步、价格和同位峰谷恢复、直接相似比较的独立结果。两个训练组加同权重离线读取，后者不增加训练。无自动排队。

<a name="causal-revisit"></a>

## 前一轮研究｜每根收盘保存的向量，能否同时记住涨跌和波动节奏

**2026 年 12 月 17 日。基础方案值得做一次真实容量验证。每根收盘只交付一个状态，九级合并，不额外回看。振幅共同更新损伤方向，保留作诊断。未发布正式训练入口。** 研究问题与可以马上开训分开。尚未实测显存、速度或真实学习效果，最终留出继续封存。

[架构与数学](../../experiments/20261217_causal_revisit_v1/reports/20261217_cpu/method.md) · [三组回看对照](../../experiments/20261217_causal_revisit_v1/reports/20261217_cpu/review.md) · [振幅任务与联合表达](../../experiments/20261217_joint_history_v1/reports/20261217_cpu/review.md) · [一次 GPU 验证的建议边界](../../experiments/20261217_joint_history_v1/reports/20261217_cpu/gpu.md)

**历史和逐根更新 F02、F03。** 每根收盘单独生成一份历史状态，主要验证满 512 根的情形。第 512 根见 1–512，第 513 根见 2–513。完整相对价格保留在输入侧，首根不继承窗外跳空。每个时点只用自己的向量做检索与读取，精确原价存档的锚和残差单计。不能把外部存档算作向量本身记住的价格。

**架构与容量 F05。** 实体和上下影逐根编码，合并相邻两根、四根，直到 512 根。交界跳空在两段相遇时引入。左右映射与按栏序旋转的两段注意力共同学习。512 宽候选有 2,968 万编码参数。已构造一套权重能同时表达全部 482 个连续 31 根涨跌、16 段平均振幅与四项总量。未要求训练按这些坐标存。全宽只做数学构造和合成单步恢复。

**训练与复用 F01、F11。** 小模型用七项联合学习自身价格、状态变化、补缺、同窗辨认、两份观察各自涨跌差、同期交叉估计、同期匹配。无回看组在两次合成训练中远段方向约 75%，逐根方向约 52%。把主动查询换错仅改变 0.15、0.05 个百分点，未通过事前增益条件。换独立题目让第八项振幅轮廓也更新编码器，反复检索提高 25.00、20.31 点，独立读取远段方向却下降 13.13、12.89 点，超过 3 点保护线。第八项只作停止梯度的观察，不将它判作整体改进。固定统计基线继续保留。

**当时的下一步，权限和分辨率已由上文修订。** 下一研究只改变保存秩 48 或 512，先核实真实题目的分辨率和两组尺度，再独立发布预检。旧 GPU 方案不启动。 两组同一 512 宽底座，不把限制输出和减少内部参数混在一起。按合约单独编码，读取时禁止使用另一张合约或内部缓存。传给读头的有效自由度也只能有 48 或 512。真实数据只核过训练区价格及开发地址。没有恢复任何旧任务。

<a name="market-process"></a>

## 前次提案｜不同的成交记录能否教会同一套编码器理解过程

本节保留当时判断。192 数索引的三组 GPU 计划已被上方容量研究替代。

**2026 年 12 月 17 日。建议一次有对照的跨合约同期涨跌学习研究。只读 192 个学习数做历史检索。真实行情上未训练，未证明超过固定收盘投影。** 旧三组、远处两根交换都不开训。本次交付为推演、CPU 合成验证和真实行情算术，没有正式 CUDA 脚本。

[本轮报告](../../experiments/20261217_cross_observation_v1/reports/20261217_cpu/review.md) · [架构图](../../experiments/20261217_cross_observation_v1/reports/20261217_cpu/architecture.svg) · [数学与训练](../../experiments/20261217_cross_observation_v1/reports/20261217_cpu/method.md) · [配对数据资格](../../experiments/20261217_twin_capacity_v1/reports/20261217_cpu/review.md) · [GPU 设计和停止条件](../../experiments/20261217_cross_observation_v1/reports/20261217_cpu/gpu.md)

**产品用法 F02、F03。** 一张合约的 512 根同周期 K 线生成一份记录。比较行情只交付其中 192 个学习数，直接算余弦。回放价格另用固定投影、残差与首开锚，整份约 17 KiB。两种能力分开验。滚动到下一根重新取窗，不把双向窗口内的行当历史实时状态。

**架构及学习 F01、F05。** 纯相对价格与可见位，逐根 256 维，8 层近邻和全窗 RoPE 交替。16 条贯穿全窗的余弦时间曲线汇总 12 个学习通道。原价回归、相邻差值、遮挡补全、同窗相似、双合约同期匹配和跨合约同期涨跌估计在同一步训练。最后一项要求从一份观察估计另一份已经发生的收盘变化。实际应用不需要第二张合约，不使用未来预测标签。

**换题与证据 F11。** 在 448 组合成检索题上，新增估计梯度相对同模型截断使两个种子的历史排序复现率高 2.17、1.53 个百分点，但仍落后于固定价格系数。完整约 639 万参数只完成一次合成更新，学习来自小模型。真实训练区 3,832 对可按同品种八个时间块组批，开发期 921 道题只核时间地址。历史候选重复，不能视作独立问题。独立准备 CUDA 版本前核实同品种分批、误差尺度、重复候选与实际分辨率，原路径三组及远处交换均暂停。

**关闭的假设。** [遮挡数据核对](../../experiments/20261217_blind_history_support_v1/reports/20261217_cpu/review.md)发现波幅单独有很强解释力。[隐藏内容归位](../../experiments/20261217_blind_history_code_v1/reports/20261217_cpu/review.md)的初值达 95.18%，要求再高五点的门槛错误，实际成绩也下降。[调平通道尺度](../../experiments/20261217_index_geometry_v1/reports/20261217_cpu/review.md)未挽回。[同期观察交叉核对](../../experiments/20261217_twin_neighborhood_v1/reports/20261217_cpu/review.md)提供新题源。[直接奖励两侧排名一样](../../experiments/20261217_relational_index_v1/reports/20261217_cpu/review.md)能让两侧一起偏离共同涨跌，[隔离价格通道](../../experiments/20261217_relational_readout_v1/reports/20261217_cpu/review.md)也不能解决。停止排名一致损失，保留它作为单独评测。

<a name="reversible-sequence"></a>

## 此前研究｜在逐根可逆记录中学习先后和波动

**2026 年 12 月 17 日。远处交换仅为构造，暂停上机。局部能力合成达标，深层贡献未证实。** 用户决定旧三组不开训。以下神经结果只来自合成学习，真实训练区仅做数据算术，最终留出封存。

[结果、能力边界和下一步](../../experiments/20261217_lifted_history_v1/reports/20261217_cpu/review.md) · [架构图](../../experiments/20261217_lifted_history_v1/reports/20261217_cpu/architecture.svg) · [新目标数学构造与事前判据](../../experiments/20261217_lifted_history_v1/README.md) · [原写入限制及逆算证明](../../experiments/20261217_reversible_sequence_v2/reports/20261217_cpu/proof.md) · [三列初筛](../../experiments/20261217_reversible_sequence_v2/reports/20261217_cpu/review.md) · [三列检索复查](../../experiments/20261217_process_moments_v2/reports/20261217_cpu/review.md)

**历史记忆 F02 和滑动更新 F03。** 同周期 512 根、纯相对价格，首开另存。对全部 497 个连续 16 根区间精确拟合去均值收盘路径，意味着整窗响应必须等于累计价加常数。原三组中的滑动目标受写入幅度限制，在 20,634 个核对过的真实训练窗口上全部违反必要条件。新构造同时满足所有窗口的价格目标，四位报价零变化。该结论是代数和算术证据。旧三组没有真实训练成绩。

**架构容量 F05。** 每次收盘形成一份双向整窗状态。512 个位置经过两次各四层的近邻混合与 RoPE 全窗注意力。总计 632.20 万参数，时序层内约 210.33 万用于跨位置投影。完整八列包含一个读价坐标、三列结合原字段的可逆更新和四列前后分布。每窗 32 KiB，较前一候选加倍。需要固定模型与首开价才能回到原价。中间行带着窗内后来信息，逐根实时状态按当时窗口重新生成。

**联合训练 F01 和迁移 F11。** 每步保留抗噪逆算、相邻状态差分、遮挡补全、视图一致、时间错位、同源匹配和完整滑动价格。新增每个内部位置对左右涨跌分布的评分。本次合成检索禁用读价坐标和原三列，只给新四列。方向和波动的题目有设计先验。缩小版两种子在合成题的同位合计方向为 86.77%、86.89%，左右强弱 79.25%、78.81%。关闭深层修正时后者仍有 79.25%、79.15%。不能据此归功于深层网络。

**为什么值得单独验证远处先后。** 固定中心 17 根，交换两端更远的相对 K 线。247 个距离有解析构造，完整网络七处复算均能区分，局部七处全部同分。单个构造注意力头就能答对，不能用这项成绩证明大模型值得。建议两种子只对比新增顺序项是否回传，在未交换的自然行情上读同一行，判断左右两段累计变化哪段更强。[表达证明、真实训练区计数及上机设计](../../experiments/20261217_remote_order_witness_v1/reports/20261217_cpu/review.md)。该提案未实施，改由本页最前的跨合约研究评估。

<a name="path-supervision-gpu"></a>

## 已暂停｜同一份行情记忆，三种路径监督

**2026 年 12 月 17 日，代码保留，用户决定不运行。以下操作仅供追溯。** [操作步骤](../../experiments/20261217_path_supervision_gpu_v1/README.md) · [事前判据](../../experiments/20261217_path_supervision_gpu_v1/DECISION.md) · [逐项审查](../../experiments/20261217_path_supervision_gpu_v1/AUDIT.md) · [来源](../../experiments/20261217_path_supervision_gpu_v1/configs/origin.json)

**F02 历史和 F03 滚动。** 同一段先涨后跌的行情随窗口移动，价格应能还原，直接从保存向量找出的近邻也应稳定。同合约 512 根 1 分钟相对价格进入可逆编码器，32 段间交流和段内八头逐根查询共同产生一份 2,048 维双精度向量。首开只用于换算报价。整窗编码每次重算，不能把中间行当成对应时刻的历史状态。

**F01 训练和 F05 容量。** 两个种子各从零训练一个 4,096 步的共同底座并冻结。三组从同一个新增层初值分叉，各 2,048 步，使用相同的 16 个母窗、遮挡和噪声。每组保留抗噪价格、完整相邻差值、互补遮挡、视图对齐、错位识别、同源匹配。两种额外损失都计算。A 都不回传，B 回传固定块去趋势目标，C 回传 497 个连续区间内去均值的价格路径。公共副本上用训练数据校准梯度量级。只审查这套监督替换，不扩大网络。

**F11 换题。** 2,682 道真实开发题逐题经过 16 个窗口位置。按 27 个时间块配对复算。C 对 A 和 B 在两个种子上均至少高 2 个百分点，区间下端大于零，全程答对率提高，方向与波动各不退超过 2 点，报价零改动，才保留研究资格。直接价格曲线、固定统计和逆算套规则分列。最终留出继续封存。原训练区 418 题只作设计依据。初步完成离线算术、合成联调和独立恢复，未作真实神经计算。

原发布提交 `b30ab87e19258cc5a9faec8b7312d2d962b3f3bf`，发布清单 SHA256 `6e9105bab18e429a6bd4040acbff748404f7350952d92e5fed148c46aa3ba579`。脚本固定输出在 `/root/autodl-tmp/babel-path-supervision-gpu-v1`。预检与正式入口分开，正式中断可重用 run。结果先取 path-review.tar.gz 及同名 .json，两个完整权重包分别备份。

<a name="temporal-attention"></a>

## 上机前依据｜同一段行情换到别的位置，还能不能认出来

**2026 年 12 月 17 日。当时建议真实对照。后续已暂停，见当前研究。** 固定可逆底座和逐根局部注意力，只比较训练时怎样要求它保留路径。完整相对价格继续保留。后续正式实现见本页最前面的三组 GPU 实验。

[结论、逐位置图和下一次对照](../../experiments/20261217_phase_transfer_v1/reports/20261217_cpu/review.md) · [逐根、全局与多尺度对照](../../experiments/20261217_temporal_attention_v1/reports/20261217_cpu/review.md) · [真实训练区出题条件](../../experiments/20261217_native_order_v1/reports/20261217_cpu/review.md)

**F02 历史、F03 滑窗。** 从同一段过去抽出 16 根，一开始处在一个块里。窗口每移动一根，这 16 根在模型中的位置会变，先涨后落的事实不变。让模型每 16 根重设起点并减去首尾直线，会把刚好被切开的上升和下落分别抹平。160 道新合成题，直接算出这种目标曲线也有 77 题会变答案。直接比较累计收盘曲线时，156 题一直答对，4 题一直答错。无需网络即可发现这一限制。

~~~text
512 根同周期完整相对价 × 4
     ↓
可逆底座在 32 段之间交流，保存逐根残差
     ↓
每段 16 根逐根查询，前两列决定对后两列的加减量
     ↓
一份 z，512 × 4，未归一化，FP64 共 16 KiB
     ├─ 逆序减回，配合首开换算原价
     ├─ 给定一段历史的位置，比较它和另一段行情的顺序
     └─ 根据示例切换方向或波动读法，判断整段像谁
~~~

**F05 架构。** 新层按每根发起查询。两头的全局注意力在首轮短预算下约为猜测水平。小型多尺度同题两个种子 80.73% 和 46.22%，主判未过。另用新种子、更换训练流并让每道题经历 16 个位置，扩大局部组 66.99% 和 68.98%，只有这一组两次都达到单组底线。相对小型局部只在一个种子上显著改善。同参数换成四头局部和四头跨尺度，两次均下降。保留扩大局部作研究条件，停止继续增加参数和跨尺度头。单个向量对应一个完整窗口，窗口内部的第 i 行不能用作截至 i 的独立状态。

**F01 训练与 F11 复用。** 建议两个种子各从零训练一个共同底座。冻结后从同一初值派生三组。抗噪还原、完整相邻向量差、互补遮挡、视图相似、错位识别、同源匹配每步一起训练。另计算两种局部路径损失。甲都不回传，乙回传原固定块目标，丙回传所有连续 16 根区间各自扣掉均值后的累计价格形状。计算真值时窗口起点只添加一个常数，去均值把它消去。目标一致不保证输出一致。新损失尚未训练。首轮建议按底座各 4,096 步、各分支 2,048 步核算，先验证题量、恢复和实测成本。

**怎样决定有没有用。** 真实训练区算术得到 418 道首次高低先后题，固定收盘曲线答对 67.46%。开发集需重新核对数量。正式比较跨窗口答对及排序改变情况、示例选择和方向波动保护。逐价逆算、逆算后按公式答题和直接从向量找相似行情分开。若没有超出强固定方法的证据，不能宣布实际优势。旧版中心化与反射的对照仍留档，本次不混入新的三组比较。未来预测和独立留出不启动。

<a name="reversible-views"></a>

## 上一次提案｜同一段历史，能找走势相似，也能找波动节奏相似

**2026 年 12 月 17 日。建议一次真实 GPU 对照。** 已经完成 CPU 合成学习和真实训练区算术。没有在真实行情上运行新网络，没有新 AutoDL 入口，旧训练不自动恢复。[本批复核及上机建议](../../experiments/20261217_centered_lift_v1/reports/20261217_cpu/review.md) · [架构、预算和判据](../../experiments/20261217_centered_lift_v1/README.md)

例子是给同一段查询和六个候选。一段按涨跌次序最像，另一段按波动节奏最像。给每个问题 32 道独立示例，固定比较方式后回答另外 384 道两问互斥的题。两种子同时答对两问为 **89.32% 和 90.63%**。固定统计仍领先，达到 **96.09%**。在同题上，两个种子的合成价格经存取后各 5,505,024 个字段零变价。

```text
过去 512 根 → 跳空、实体、上影、下影 → 可逆加法编码 → 一份 z
                                                   ├─ 逆算窗口后按位置取价，首开仅换算单位
                                                   └─ 按独立示例选择比较方式，再从同一批 z 检索
```

**F02、F03、F05。** 窗口滚动时独立编码，块内去均值后学习发生在不同方向上的变化强弱。奇偶两半交替更新，反向减回，同一份向量保留价格。采用 2,048 个未归一化 FP64 数，16 KiB 加首开和版本标识，无存储压缩收益。此前 256 维聚合仍为独立原型，不能混用成绩。数学反算不算学习收益。

**F01、F11。** 抗噪逆算、相邻向量差、补缺、视图对齐、错位识别和同源匹配每步一起训。人工阈值标签退出本批训练，部分改为评测。之前的跨品种类别示例监督改为同窗互补观察，跨品种迁移必须另测。翻转对称、块宽、训练信号及两种临时投影仍属人为假设。给示例的结果不归给默认余弦。真实上机重点是新行情下能否超过未训练自身、相同预算反射组和强固定法，且逐价恢复无损。训练区和合成题不代替独立验收。

| 哪个问题改变了决定 | 已保留的证据 |
|---|---|
| 减少重复观察是否够用 | [反复题种子分歧，停止调重叠率](../../experiments/20261217_reversible_views_v1/reports/20261217_cpu/review.md) |
| 让翻转前后的信息分别对齐 | [直接余弦有收益，持续题退化超过保护线](../../experiments/20261217_reflection_memory_v1/reports/20261217_cpu/review.md) |
| 已有向量能否按示例切换比较方式 | [能切换，但影线与波动分开后表现差](../../experiments/20261217_conditional_match_v1/reports/20261217_cpu/review.md) |
| 将局部共同移动与段内变化分开 | [保持原检索判据，增加独立影线考题的底线，两种子通过](../../experiments/20261217_centered_lift_v1/reports/20261217_cpu/review.md) |

<a name="relative-embedding"></a>

## 前置核对｜保留完整相对价格，先存向量再提问

**2026 年 12 月 17 日 · F02、F05、F03、F01、F11。** 只用当时已结束的同周期 K 线。每个收盘时点产生一份向量。用户以后问第 200–305 根时，可以指定位置，不能回头取这 106 根价格再编码。[独立原型与数学定义](../../experiments/20261217_relative_embedding_v2/README.md) · [输入和接口核对](../../experiments/20261217_relative_embedding_v2/reports/20261217_input_and_routes/review.md)

```text
同一合约最近 512 根开高低收
     ↓ 逐根计算开盘跳空、实体、上影、下影的连续对数比例
[512,4] → 共享线性映射 → [512,256] → 加入一个可学习的汇总位置
     ↓ 在已闭合的整窗内做双向 RoPE 自注意力
[513,256] → 只取汇总位置，投影并单位化 → 存下 z [256]
     ├─ 直接比较 z，检索示例、判断相似
     └─ 只给 z 和位置，读取过去的相对价格
```

**原始行情到此为止。** 最终向量没有额外的逐根价格记录或中间特征可查。实际报价需要外存一笔首开，只用来换单位。首根开盘跳空设零，下一根到来后窗口从 1–512 换成 2–513，重算新起点。第 513 个网络位置是汇总位置，没有看第 513 根行情。每个隐藏维度由模型学习。宽度、两层四头与简单线性读取只为检验接口，正式训练规模仍待确定。

**训练和验证分开理解。** 保留价格、滑窗差值、遮挡、相似、短段关系、跨品种示例六条通路。每个视图单独出一个向量。比较时可以有两个向量，问单窗历史时只能用这一个。监督答案只进损失。原型中短段关系从预测路径计算，与价格监督相关，混合权重及任务冲突仍需实测。读头拿不到别的行情只解决了信息归属。要判断学到了什么，须看新行情上整窗向量直接检索、指定位置读价及同一向量换题三种结果，分别对照未训练初值和固定算法。读价失败仍要区分编码丢失、读头表达能力和累计误差。

**已核对输入，还没有训练结论。** 39 个品种共 16,778,752 根训练区一分钟 K 线。旧高收或收低距离上限会截断其中 30.97%。这不是模型误判率。连续四项过早转成单精度时有 397,003 个四价字段在报价末位变化。双精度保留到首层后，进网前四项加外置首开按原库万分位全部一致。合成测试仅证明六项可以反传和存盘向量能独立读，读价准确率仍待验证。

**旧实验单独保留。** 原一字节输入的配对实验和小模型评测继续按原发布处理，旧命令不会启动新模型。新旧输入和网络都变了，以后若要分清收益来自哪一项，须在同输入下比架构，在同架构下比输入。没有自动 GPU 任务，未动独立留出。

<a name="small-reader-eval"></a>

## 上一版小模型先评估是否值得扩大，再评估应用

**2026 年 12 月 16 日。** 已补上[独立评测规则](../../experiments/20261216_small_reader_eval_v1/DECISION.md)和[评测程序](../../experiments/20261216_small_reader_eval_v1/README.md)。使用原训练导出的 readout-review.tar.gz 和 .json，本机只做向量与行情算术，无需改命令、重训或多租 GPU。当前没有拿到这轮真实分数。

| 评测层次 | 具体问题 | 结果影响 |
|---|---|---|
| 同题新行情 | 从单个 512 根整窗向量判断高低点先后、持续和反复。换后来的行情，换给示例的品种 | 对应训练目标，决定有无理由做一次扩大对照 |
| 换长度 | 用已保存的 106 根指定区间向量回答相同问题 | 检查近迁移，明确区间和分段不同。失败不推翻同题进步 |
| 新组合、实用性 | 仍用原来的突破过程、定位、21 个固定对照与原能力检查 | 原分数与通过线照录。未过不得替代已有服务 |
| 不给区间地址却问局部 | 保留原分，单独解释全局和局部关联 | 不作为记忆缺失或否决扩大的证据 |

两种子各与自己的零步比较。匹配后三题同权均分各提高至少 2 个百分点，配对区间下界为正，得分区间下界高于随机，两种子至少相同两题改善，才能作为进一步研究信号。基础组达标即可考虑扩大基础结构。若要把收益归给新增示例训练，示例组必须同时稳定超过零步和基础组。扩大指提出一次独立对照，不代表证明容量不足或自动排队。原任务与小模型补测分别下结论。

<a name="example-readout-gpu"></a>

## 已发布的一字节输入实验｜让跨品种示例辨认参与训练，能否改善同一份向量

**2026 年 12 月 16 日。** [独立实验与完整命令](../../experiments/20261216_example_readout_gpu_v1/README.md) · [架构、训练和判据](../../experiments/20261216_example_readout_gpu_v1/DECISION.md) · [逐文件复查](../../experiments/20261216_example_readout_gpu_v1/AUDIT.md)。代码已准备好，等待用户在 AutoDL 预检和正式启动。还没有真实训练结果。发布文件 release.json 的 SHA256 为 `f48877ab538094093277fe65e1b2e9ef490ea0af4d9c42f17adde252b388c7cc`。

| 需要固定的条件 | 发布实现 |
|---|---|
| 训练数据 | 只用同合约 1 分钟。连续 513 根形成相邻的两个 512 根窗口。每步 3 题 × 32 个母窗，同一题的支持与查询隔开品种和时间块。4,096 × 96 地址表在本地复算，32,612 个不同起点 |
| 架构 | 带误差反馈的每根 1 字节记录，展开 5 项，宽 64 的局部卷积、两层四头 RoPE、自早段到晚段的跨段读取。原始位置和可学习的活动进度各汇总四组，生成 256 维 FP16 向量。每模型 150,898 个参数 |
| 唯一变量 | 同种子复制初始权重与缓冲区。两组训练内容、完整向量差值、遮挡、相似、短段关系，共同计算跨品种示例辨认。control 截断示例损失梯度，example 允许这部分梯度回传。共同项、示例系数、优化器、更新数与评测完全一致 |
| 预算与评测 | 种子 42、43 各配对运行 4,096 步。只看末步，一分钟 1,373 校准窗与 11,214 开发窗。5、15 分钟分列迁移。上下方向、区间读取、整窗向量独立得分。严格定位与原相邻交换题另报，旧资产保持原状 |

只有两个种子两方向全都比对照提升至少 0.03、配对区间下界大于零、前十精度降幅不超过 0.02，才承认原突破组合题上的示例训练净收益。实际使用还须赢过强固定对照。整窗不能借助区间重读得分。完整执行只由用户在 AutoDL 启动，无自动后续或最终留出。

<a name="price-evidence"></a>

## 原示例实验的上机依据｜保留原能力，验证怎样学会比较行情

**2026 年 12 月 16 日。** [旧能力表与本次结果](../../experiments/20261216_price_evidence_v1/reports/20261216_screen/review.md) · [架构、训练与停止规则](../../experiments/20261216_price_evidence_v1/reports/20261216_screen/design.md) · [运行前判据](../../experiments/20261216_price_evidence_v1/DECISION.md) · [实际分支决定](../../experiments/20261216_price_evidence_v1/reports/20261216_screen/decision.json)。四项工作已在同一个独立实验内完成。真实部分只做行情和既有向量算术，八次小网络试验只用合成序列。没有更新旧权重、运行真实训练或打开独立留出。

**同样都收过前高，第一次越过就收上去，和先越过、后来才收上去，能分清吗？** 在 11,214 个一分钟窗口中先保存完整状态，再指定连续 47 根和其后的 59 根。朝下也做。同一份记录换一种比较方式，检索能力相差很大。

| 本批完成的事 | 结果与决定 |
|---|---|
| 1. 旧能力逐项留存 | 重新校验两个 4,096 步原包。逐根价格 H、单份摘要 U 的近期持续和反复、指定区间再定标的强对照各自保留，仍按原题复核。单份摘要未通过精确顺序题 |
| 2. 固定同一批样本和问法 | 高低顺序的九类保护码可把相邻交换题全部答对。新题上向上 587 对、向下 656 对干预样本的 512 字节完全一样而时点答案不同。相邻顺序不等于全部价格事实 |
| 3. 同时检查结构和训练目标 | 双种子各四种合成对照，固定编码后训练读取有增益。让网络改写受限编码在两个种子上均变差。高低收监督的增益没有在两个种子上同时过线 |
| 4. 给下一次上机确定门槛 | 固定带误差反馈的 512 字节记录，按时间分段汇总越界信息时 AUC 为 0.517 / 0.512，按越界活动加权为 0.801 / 0.834，27 个时间块都改善。这是人工读法的开发证据。暂不扩网、不再调该写入器、不引入强化学习 |

**只保留一项真实验证建议。** 同价码、同架构、同初始值、同训练样本与预算。两组都保留内容、差值、遮挡、相似与分区关系。只改变跨品种示例辨认损失是否回传。比较学习带来的净收益，再看是否赢过同成本的简单方法。须把事先存下的整窗向量独立换题和指定区间重新读取分开评分。旧价格记录与旧摘要不替新向量答题。后续实现见上方正式 GPU 入口。

以下按时间保留每轮的原问题和当时决定，旧入口不自动恢复。

<a name="frozen-order-gpu"></a>

## 冻结诊断结案｜影线先后在局部变难读，到全局摘要接近猜测

**2026 年 12 月 16 日。** [逐层结论与苹果合约实例](../../experiments/20261216_frozen_order_gpu_v2/reports/20261216_development_51238ce5/review.md) · [逐组分数](../../experiments/20261216_frozen_order_gpu_v2/reports/20261216_development_51238ce5/metrics.json) · [离机核验](../../experiments/20261216_frozen_order_gpu_v2/reports/20261216_development_51238ce5/receipt.json) · [事前判据](../../experiments/20261216_frozen_order_gpu_v2/DECISION.md)。两个种子各用同一份第 4,096 步权重和相应初始状态。16 项全部完成，未更新权重。四项主判均未决，停止本题，不追加 GPU，不启用最终留出。

只换一段行情中相邻两根的最高价，另做最低价，收盘全程不变。对原版和交换版分别在三个时刻问哪一根的指定价格更大，六个答案全对才算这一段通过。一分钟开发集最高价 1,898 段，最低价 1,880 段，其中重合 711 段。下表为末收参照的两个种子。

| 从哪里读 | 六次全对率 | 对研究的影响 |
|---|---:|---|
| 逐根历史记录 H 逆出价格 | 100% | 保留独立回放。该项只验相对大小 |
| 汇总前 X 的两行，训练前 → 训练后 | 78.78%～80.74% → 41.06%～62.43% | 四项各在全部 27 个时间块变差，后续须保护局部事实的可读性 |
| 全局摘要 U | 0% | 单次平均 50.06%～50.22%。同一对 K 线交换后，答案极少翻转。舍入前也未解决 |
| 同为 512 字节的分段主成分 | 0%～0.11% | 未达到启动按地址写入对照的条件 |

上轮[训练目标](../../experiments/20261216_reference_gpu_v2/src/facts.py)中，逐根四价与差值由 H 单独负责，X、U 直接接收的监督在本次交换前后不变。已确认任务覆盖缺口，不能证明 U 毫无信息，或单独归咎于精度、解码器、容量和注意力。此前收盘持续与反复的证据保留。精确历史查询和整段相似检索须分别说明对同一变化应否敏感。

[前版预检](../../experiments/20261216_frozen_order_gpu_v1/reports/20261216_preflight_42/execution.json)的两处偏差已在种子 42 窗首组重现。[修复版](../../experiments/20261216_frozen_order_gpu_v2/reports/20261216_release/review.md)四组原样例 H、U 与 OHLC 均逐值相同。完整包及两个原始权重包已在本机验 SHA，存于实验目录的 `runs/51238ce5/original/` 下，权重不进 Git。该结论只覆盖此次完整包中实际包含的原模型。

<a name="asof"></a>

## 上机依据｜逐根写入，跨窗追问同一条证据

**2026 年 12 月 16 日。当时立项只恢复既有权重，定位顺序信息在哪里变得难读。** [技术报告、架构图与判据](../../experiments/20261216_order_intervention_v1/reports/20261216_screen/review.md) · [样本分母和指纹](../../experiments/20261216_order_intervention_v1/reports/20261216_screen/result.json)。本节记录立项时的四项本地算术与设计。执行结果和完整权重核验见[上方结案](#frozen-order-gpu)。

**每根收盘都给一份独立状态。** 第 t 根只能使用自己和之前最多 511 根。连续 512 根从空历史开始，第一份只看一根。取 1,023 根才有 512 份满窗状态。固定品种、月份合约、单个周期。断点后重新开始，旧数据到期必须退出。每次查询只许带一份当时保存的状态。要还原实际价格，另说明价格锚和额外字节。保存原始报价、学习可比较的向量、给出人能核对的判断依据分开验证。

| 本批已核查的问题 | 实测结果与决定 |
|---|---|
| [换窗后能否反复读回原位置](../../experiments/20261216_asof_state_v1/reports/20261216_screen/review.md) | 一分钟 2,537 对，固定分组相对每次重分，三次方向与时点均准的配对比率从 69.81% 到 80.09%。保留固定地址对照。示例筛查未到事前门槛。停止双峰题 |
| [排对是否说明指出了依据](../../experiments/20261216_contact_v1/reports/20261216_screen/review.md) | 已给前高分界时，只存收盘可把 91.08% 的上穿样本对排对，但双方首次越界都找准只有 30.77%。排序单项已被廉价办法解决 |
| [有远处信息是否等于记住这段过去](../../experiments/20261216_mask_context_v1/reports/20261216_screen/review.md) | 交换同品种相近波幅的远区，混合读法相对错配的优势仅 0.00246 和 0.00489 比特/根。两窗均未到预设 0.005。保留遮挡，停止据此独立上机 |
| [能否识别旧网络在哪里丢失顺序](../../experiments/20261216_order_intervention_v1/reports/20261216_screen/review.md) | 第 255、256 根只交换高或低，分别有 1,898 和 1,880 个合格一分钟父窗。两项各覆盖 39 品种、27 个市场块。达到诊断的样本要求，已完成上方复核 |

**立项时的判断规则。** 同一段行情读到第 512、513、639 根，旧的两根在窗内从 255、256 移至 254、255，再到 128、129。原版、干预版和已过期版都要检查。对同一权重、同一问题比较逐根局部量、汇总前的逐行特征、落盘的 512 字节摘要与相同容量的分段对照。若逐行可读、摘要失效、同容量局部写法可恢复，才进入写入结构对照。若摘要已有证据，先处理查询。两种子或两个方向冲突，不选有利的一侧。

**立项时的候选架构与训练，未达到启动条件。** 原行情按时间位置落格，格内保留影线和先后，格间学习相对价位与跨段关系。保存时只写一份有地址的向量，提问时才用所选区间重新定标。同一步保留重建、完整相邻状态差值、遮挡、相似度，加入可核对的跨段关系和时点证据。控制各题有效分母和共享梯度，保证因果、可恢复和公平对照。历史内容、示例排序、位置正确及两者联合分别记分。真实训练版本、预算和发车命令均未发布。

<a name="interval-search"></a>

## 上次结论｜先保存局部信息，提问时再确定价格参照

**2026 年 12 月 16 日。** [核心复核与反例](../../experiments/20261216_region_access_v1/reports/20261216_screen/review.md) · [给正反例的跨品种检索](../../experiments/20261216_example_search_v1/reports/20261216_screen/review.md) · [判断规则](../../experiments/20261216_region_access_v1/DECISION.md)。本次交付了一种无需训练的局部检索读法。它是后续的强制对照。已有网络没有在这次复核中更新。暂不开下一轮真实训练。

用户给出 16 个正例和 16 个反例，目标是找最近 128 根收盘反复进入自身中线上方的行情。例子和被检索的行情来自不同品种和不同日期。用规则模拟用户意图，计算相似度时不提供规则。开发集 11,214 个窗口来自 39 个品种，以 27 个时间块重抽。比较同一品种同一块内的正反例，正例排得更靠前的概率是排序分。从该品种全部开发窗口检索时，另算前十有几个真正符合。

| 一次写入，事后怎样读 | 反复排序分 | 前十正例占比 |
|---|---:|---:|
| 上次训练的 U，两个种子 | 66.83% / 71.66% | 37.93% / 41.99% |
| 直接比较全窗混合摘要 | 55.67% | 32.07% |
| 同一份混合摘要，取指定的 16 行 | 55.84% | 33.08% |
| 同一份混合摘要，再用选中区间的尺度定标 | **96.00%** | **85.97%** |
| 写入前就裁到该段，分配四倍局部采样密度 | 96.03% | 86.15% |

**从哪里来的差距。** 每 8 根保留收盘均值、相邻收盘绝对变化均值、实体平均长度和高低平均跨度，存为 64×4 个半精度数，共 512 字节。先选目标 16 行，再以这 16 个收盘均值的中心和标准差为局部坐标，其他通道按相同标准差缩放。全窗中很远处的大波动对本段相似度的影响因此减小。完整的价格锚、绝对尺度和逐根 H 仍有用途。这 512 字节只承担形状检索。四个对齐区间的反复排序分依次为 95.49%、95.23%、94.61%、96.00%，错位读取接近机会水平。没有验证任意区间、真实的人类偏好、预测或收益。

### 哪些方向到此为止

- [旧摘要的早晚区间与边界复核](../../experiments/20261216_span_transfer_v2/reports/20261216_frozen/review.md)覆盖 F02、F03、F05、F11。真实状态在反复上有训练增益。已知公式时逐字节收盘图直接计算反复方向分达 99.74%。原三根题中，窗口进出导致的净变化不足以解释绝大部分错题。修复了本地算术对校准包的误读，未重新训练。
- [多跨度极值分布的模拟筛查](../../experiments/20261216_span_transfer_v1/reports/20261216_synthetic/review.md)覆盖 F01、F05。能用滑动最低收盘分布解释连续站在线上方的过程，但两个种子相对同架构零步的提升没过线。停止这两种训练配方。
- [同品种两张月份合约的自然对应](../../experiments/20261216_shared_episode_v1/reports/20261216_screen/review.md)覆盖 F01、F02、F11。16 选一时，无配对二阶矩方法已达 97.93%，配对后 98.12%。保留对齐诊断，停止以此为主要训练目标。概念来源和边界见[方法记录](../../experiments/20261216_shared_episode_v1/README.md)。

### 哪个问题足以开启下一次 GPU 训练

**当前还不能回答的，是同样的局部波动究竟按什么顺序发生。** 假设 8 根收盘依次为 100、102、102、102、99、99、99、100。反过来走，含义从先高后低变成先低后高。以前收开盘、上下端为高低，嵌入相同背景后，当前 512 字节记录逐字节相同。任何只看这份记录的读法都无法分辨。这个反例证明了局限，不能独自证明应租卡。

若后续立项，只考虑一个问题。给定与检索库分离的正反例，能否在写入后指定时间段，找出先试高再回落、随后二次上试未过的过程，并与顺序不同但轮廓相近的样本分开？命中必须给出三处时间证据。时间单位用已收盘的栏序。先在真实数据确认有足够的易混样本，且结果对少量标签意见分歧稳定。最终留出不用于出题。

- **结构候选。** 保留局部价位和可变尺度通道，地址在查询时选择。预算固定 512 字节。顺序信息只在有符号的局部形状通道竞争存储。简单对照给同样预算，允许存段内极值先后、收盘时间一阶矩或直接价格轨迹。输入和输出不混入原始行情旁路。若仍保留 H，它只做回放和事后核验。
- **训练候选。** 编码器只读完成的窗口。在同一更新中保留回放、相邻差值与遮挡配对，引入局部过程排序。对相同局部尺度和近似轮廓的真实片段做困难比较，避免单靠波动率排名。若另用合成反序，只作机制核验。评测按时间、品种分开，只读同一份已存状态，换未教过的示例和区间。全量程、局部定标和错位读法都单报。
- **租卡条件。** 先查简单顺序表示和直接存图在真实近似形态中仍会怎样出错。只有出现可复现的业务缺口、足够样本和相对强对照的可测空间，才冻结一个双种子比较。不能拿已接近饱和的旧题再训练。此处保留原提案，两个价格参照权重包已经离机核验。

<a name="reference-review"></a>

## 上轮开发结论｜保留当前收盘参照，结束本轮训练配方

**2026 年 12 月 16 日。** [完整复核与白糖案例](../../experiments/20261216_reference_gpu_v2/reports/20261216_development_139952ad/review.md) · [执行与资产](../../experiments/20261216_reference_gpu_v2/reports/20261216_development_139952ad/audit.json) · [冻结判据](../../experiments/20261216_reference_gpu_v2/DECISION.md)。两组、两个种子均跑到 4,096 步。结论只覆盖开发期，不追加步数，不选一组晋级。最终留出封存。

| 我们关心的问题 | 开发集给出的答案 |
|---|---|
| 联合训练与滑窗变化 F01、F03 | 在同一段 510 根历史中，识别相对参照价的连续三根以上段数增、减、不变。当前收组 63.82% / 62.94%，同训窗首开组 34.84% / 35.09%。当前收编码器零步搭配同样校准的线性读法已有 64.04% / 62.19%。训练净变化 −0.22 / +0.75 个百分点，均不足规定的 3 点。只变一段时约一半被判作不变 |
| 历史回放 F02 | 逐根 H 加首开锚通过三周期价格保护。一分钟四价平均误差约 0.0167 对数基点，同字节直接记录约 0.0155。两者峰谷均按规则完全命中。这个成绩属于逐根记录 |
| 单摘要价值 F05、换题 F11 | 单份 U 读三根题，误差相对零步改善 12.68% / 2.05%，第二个种子低于 5% 底线。最近 97 根的持续、反复误差在两个种子的全部 27 个时间块都比零步、均价和专用段数统计低。保留这项辅助证据。先后仍未超过均价，跨周期表现有差异 |

**权重已核验。** 原复核包和两份完整模型包均已在本机核对，见[离机回执](../../experiments/20261216_frozen_order_gpu_v2/reports/20261216_development_51238ce5/receipt.json)。后续若重新研究，优先验证单份摘要在不同历史区间能读出什么，区分旧行情因参照改变被重新解释和窗口进出一根带来的变化。目前没有排队中的训练。

<a name="reference-gpu"></a>

## 已执行方案｜两个价格参照的同步训练

**2026 年 12 月 16 日。** [正式训练与命令](../../experiments/20261216_reference_gpu_v2/README.md) · [冻结判断方法](../../experiments/20261216_reference_gpu_v2/DECISION.md) · [断点修复与恢复验证](../../experiments/20261216_reference_gpu_v2/reports/20261216_checkpoint_repair/review.md)。修复版提交 `3936c29`。原版通过行情、地址和样本核对，在写第一份预检断点时失败，正式训练零步。改用二进制文件流写入，旧目录原样保留。两组设计、数据、预算、评分和停止规则全部沿用。修复版已通过预检并完成训练。

**要回答的问题。** 同一段过去没有改变，最新收盘变了。把每根收盘先减去最新收盘，再送入摘要网络，能让它更准确地记住这段过去相对当前价格的位置和持续情况吗？两组都知道最新收盘相对窗首开的位移。只改摘要局部输入的原点。历史记录 H 和摘要 U 分开验收。

| 交付 | 做法与下一步 |
|---|---|
| 联合训练 F01 | 两组各 16,038 个参数，同种子从完全相同的一份初值出发。42、43 两个种子分别运行，两个组每步共用已生成的输入和七项监督，独立更新，共同保存断点。每组固定 4,096 步，单步各取 32 段 1、5、15 分钟的同周期 513 根，统一采样表已锁定 |
| 价格与滑窗 F02、F03 | 逐根记录 H 要能回放，平线、共同历史、完整四价、局部和末端都要过检查。摘要 U 写入时直接使用已观察的报价。两份已存 U 做差，读出第 2–511 根共同历史中连续至少三根站上参照线的段数变化。另用单份 U 回答段数。训练只教 1、2、4、8 根，三根答案仅用于冻结后的校准读法和评价 |
| 容量与换题 F05、F11 | 一分钟 1,373 窗单独校准，11,214 窗开发。主判要求两个种子的三类宏平均召回各至少 60%，并各比窗首开组、自身零步、同容量两根均价高至少 3 个百分点，配对区间下界为正，单份 U、错换与价格同时过线。另查 228 对困难样本和同容量专用统计，避免把相关题型迁移解释成普遍能力 |
| 训练和停止 | 用户在 AutoDL 完成预检和正式训练，5、15 分钟单列。开发未过，不追加预算。最终留出保持封存，完整包离机哈希待核对 |

同容量的简单均价与专用统计在真实一分钟开发题上的宏平均召回为 40.97% 和 80.62%。这是训练前的算术参照。**只有专用统计和困难配对也过关，才讨论摘要是否超越了已教规则。** 更广泛的语义、检索和预测都需要其他证据。下节保留合成研究、方法和原提案，本项已结束。

<a name="stable-content"></a>

## 本轮依据｜先分清历史内容和当前解释

**2026 年 12 月 16 日。** [主实验与算术反例](../../experiments/20261216_stable_content_v1/reports/20261216_screen/review.md) · [同价压力检查](../../experiments/20261216_reference_precision_v1/reports/20261216_screen/review.md) · [架构、张量和损失](../../experiments/20261216_stable_content_v1/README.md)。两种子均已通过本地合成筛查。真实数据只做计数、精度和样本检查，当时尚未发布 GPU 训练入口。此前真实实验保持关闭，最终留出继续封存。

### 一个问题为什么能检验两种能力

站在第 512 根收盘看第 2–511 根，记录有几段连续至少三根收在当时收盘价上方。第 513 根收盘后，仍看原来这 510 根，只换参照线。历史上的每根价格都应保持不变。解释却可能改变，原来隔开的两段可能连起来，原来只有两根的一段也可能延长到三根。

真实白糖两个案例的参照价都下跌。按连续至少 1、2、4、8 根提问，段数都分别变化 +2、+1、−1、−1。按至少 3 根提问，一个从 3 段变成 2 段，另一个从 10 段变成 11 段。[原始合约、时间和各段长度](../../experiments/20261216_stable_content_v1/reports/20261216_screen/natural_pairs.json)。这两个例子是题目存在的证据，模型没有在真实白糖上作答。

### 同一份状态，两个用途

| 数据流，省略批维 | 怎么得到 | 使用时允许读什么 |
|---|---|---|
| 同周期已收盘 OHLC 512×4 | 1、5、15 分钟分别构造，单合约单周期，不塞品种、周期、量仓与未来信息。相邻两窗从同一连续 513 根取 | 严格同价判断以原报价为准。首开另存，首根不要求知道窗外前收 |
| 逐根记录 H，512×4 个 FP16 | 跳幅和实体为 A，影长为 B。p=A+f(B)，q=B+g(p)，函数只读当前及前两行并包含固定缩放。逆向依次减回。没有右端补零、末收参照或整窗缩放 | H 共 4,096 字节。恢复跳幅、实体、上下影。收盘变化等于跳幅加实体，逐根重建 OHLC。只有实数运算下可逆，实际检查舍入和锚点累计误差 |
| 解释层，512×15 → 512×32 | 每个位置看 H 的四个数、九个左侧及当前相对价、当前收盘相对窗首的位移和可见位。两层逐位网络加残差。最新一根到来后允许重新解释全部位置 | 只用于当前收盘时的状态。历史线上状态必须当时另存，不能用今天重算的旧行回填 |
| 摘要 U，8×32 个 FP16 | 全窗平均加七个学习查询。八维旋转键按栏序表达时间距离。状态展平为 256 个数 | 512 字节。测试描述时只给 U，屏蔽 H、中间层和训练头。连续两次 U 的差与单个 U 分列，不声称靠 U 单独还原行情 |

合起来 4,608 字节，锚与版本另计。目标是先检验 512 字节摘要有没有独立价值。H 用[加法耦合](https://arxiv.org/abs/1410.8516)保护局部内容，按[有限左侧支持](https://arxiv.org/abs/1803.01271)控制哪些旧位置应当不变。U 则允许同一根随新行情改变含义。本次有意把约束放在信息来源、价格等式和能否换题上。各坐标本身没有指定交易含义。不能把 H 的高保真算成 U 懂得行情，也不能把组合当作新的无损压缩算法。

### 每一步怎样共同训练

一个父窗生成相邻两扇完整窗口和一组掩码配对。七个损失同时反传，权重依次为 1、1、1、1、0.5、0.5、0.25，再除 5.25。① 用 U 读回 16 段粗走势。② 用 H 还原全部局部量和四价。③ 在历史行标出相对末收连续站在上方或下方达到 1、2、4、8 根的时刻。④ 用 U 回答两侧段数、最长持续、占用、最大回落和反弹。⑤ 对两窗 H 的完整同槽差分读取局部形态变化。⑥ 对两份 U 的完整差分读取段数变化。⑦ 两个时间段各自遮掉互补位置，只用各自可见收盘匹配另半张卡，按摘要相似度区分原配和交换。分支间共享训练，评价时逐用途隔离。归一化、掩码、监督和梯度路径见[冻结说明](../../experiments/20261216_stable_content_v1/README.md)。

### 这次够上机的依据和限制

1. 逐根记录有足够相同左侧输入的 506 个位置逐数相同，逆出的局部量有 502 个位置逐数相同。全 512 根的误差单独计算。上一轮完全水平输入在末端制造假涨跌的反例，本次 H 回放为零变化。没有证明真实分钟价格全部无损。
2. 两组都知道本次收盘，仅修改价格进入非线性映射前的原点。在 3,072 个新模拟父窗中，1,177 个真值改变。已知有变时，以末收为原点的两份摘要差判断段数增减达到 83.06% / 83.46%，以窗首为原点为 57.34% / 57.00%。同一末收架构未训练已有 76.76% / 77.03%，训练另增约 6 点。三类都要判的宏平均召回约 67%。直接使用原行情计算四类已知次数差再线性读取能达 93.79%，专用统计仍强。
3. 换一批有同价的模拟行情，直接在编码时使用观察价，单份 U 读取三根段数误差 0.655 / 0.598 段，简单同字节价格摘要为 1.756 段。另一个问题“最近 97 根首次最高、最低收盘谁在前”仍由简单价格读法领先。结论目前只支持反复、持续类关系值得验证。
4. 真实同价不能忽略。真实 11,214 个一分钟窗中，只用半精度跳幅和实体累计再硬算，会有 1,992 个方向类别变化。该数属于算术模拟，未运行真实网络。对数收盘先用同一窗首开作基准再转 FP32，本批三个周期严格比较复核均无改判。拟在写入 U 时直接使用当时观察价坐标，两组共同改变。U 随 H 一起保存，不能保证以后只凭 H 重建完全相同的 U。[精度核对](../../experiments/20261216_stable_content_v1/reports/20261216_screen/precision.json)

### 发布前的真实验证提案（已由上方冻结方案接替）

**只回答一个主问题。** 以当前收盘为原点整理历史，能否让摘要在真实行情上更准确地表达同一段过去与当前价格的关系？原始精度坐标在两组一致。对照看相对窗首开的收盘序列并知道本次末收。候选把这条序列先减去本次末收。其余训练、参数、原始行情、视图、随机数、读法和评价一致。

- **规模。** 先保留 16,038 个参数的原型。拟用单卡、两个种子各两组，每组固定 4,096 次更新，每次 96 个父窗，三周期各 32 个，周期内先均衡品种再抽合法位置。AdamW、峰值学习率 0.0025、预热 256 步、余弦至十分之一、梯度裁剪 1。末步唯一候选，零步和中途只检查机制。固定更新数，无自动延长，不要求租 96 GiB。实际显存和耗时由新实现的 CUDA 预检确定。
- **数据。** 只用 tqdata_2015 月份合约合格缓存，主力映射定换月与交易日。不同周期和合约不混窗，禁止跨无效或补齐栏。训练截至 2022 年 10 月 1 日之前。2022 年第四季度另有 [1,373 个一分钟独立校准父窗](../../experiments/20261216_stable_content_v1/reports/20261216_screen/calibration_support.json)供冻结后拟合，窗口按品种不重叠。2023–2024 年开发有 11,214 个一分钟父窗，2,813 增、2,886 减、5,515 不变，27 个共同时间块。5 和 15 分钟按本期读法跨周期观察，分开报告。留出品种和终期保持封存。
- **主判拟议。** 固定两份 U 的差，校准段拟合岭读法，开发不重拟合。用 ±0.5 次对增加、减少、不变三类判定，主看三类宏平均召回。两种子分别至少 60%，比同训对照、自身零步和等字节两根均价读法各高至少 3 个百分点，在原 27 个时间块上共同配对重抽 3,000 次，各差的双侧 95% 区间下界均为正。单份 U 的三根段数 MAE 也须分别优于零步和同字节价格摘要至少 5%，不以双状态分数替代。已知有变的增减分数只作诊断。
- **防取巧。** 同容量增加每窗预存已知长度次数的专用表示，另报 510 根精确算术及稳定价格参照。228 对同价格方向、同四个已教次数变化、三根答案相反的困难样本独立列出，不合并成新的市场样本。按每对预测增量大小排序，平局半分。若两种子不能超过 55%，或未超过专用表示，限制为相关题型迁移，不主张超越规则或形成通用语义。另报告 97 根先后、持续、反复和跨窗口错换。预检冻结地址和判据。
- **保护与停止。** FP32 对数价位严格比较与原始价格真值逐项核对。H 必须过平线、移窗共同位置和末根检查。全窗、最早与最新、跳幅、实体、影线和峰谷必须分列，H 同容量的直接 FP16 局部量作存储参照。正式阈值按训练区报价尺度和支持数在发布前定死。没有完整资格、对照公平性、真实 CUDA 首步和恢复检查就不开训。主问题无可重复增益就结束，不按同一道题加深或延长。

<a name="path-reading"></a>

## 上次判断｜整段更准，最新一根仍会读错

**12 月 16 日，不启动 GPU。** [同一份状态的价格与末端复核](../../experiments/20261216_path_readback_v1/reports/20261216_gate/review.md) · [事前判据](../../experiments/20261216_path_readback_v1/DECISION.md) · [数学说明](../../experiments/20261216_path_readback_v1/README.md)。本次冻结上次的浮点合成模型，在另外 1,536 个模拟父窗上核对。没有重新训练神经网络。

先把同一窗里相邻行读出的涨跌拼成一条价格线，平均价仍由原价格头给出。再用拟合样本决定快慢变化各自更适合用哪条线。两组收盘平均误差从 3.33、3.32 降到 2.14、3.00 个合成对数基点。开盘跳幅误差和滑动一根后的共同历史分歧却都增加。**整根四价一起移动，会把相邻修正量的差全部转成开盘跳幅。停止这一配方。**

### 当前使用要区分三个对象

- **窗口内相邻两行。** 读一份记忆里的第 511、512 行，可以检查历史变化。把全窗学出的读法放到最后一步，会把卷积边缘产生的变化也当成涨跌。完全水平的输入都出现了 +1.54、−5.50 的假变化。
- **相邻时刻的末行。** 新旧两窗均取第 512 行相减，再恢复两份窗首开盘锚的差。末次涨跌平均绝对误差为 0.657、0.705，猜不变为 0.829。这里用到了两份状态。完整 2,048 维状态差使用同类线性读法时未能两种子稳定胜出，保留完整差任务和末行投影诊断。
- **同一根旧行情。** 旧窗末行到新窗倒数第二行指向同一根收盘。已发生的收盘价格应稳定，关于趋势是否仍在延续的解释允许改变。用末行差值读法衡量，旧收盘换位后产生的表观变化比真实最新涨跌还大。应把内容与上下文的要求分开。

### 下一项结构假设，尚无运行入口

保留 512 根同周期、同合约和仅使用已发生行情的前提。设每根都有一份局部内容 h 与一份上下文解释 u。两者一起保存，向量中的具体坐标仍由网络学。局部输入用相邻对数开盘跳幅、实体和影长，首根缺前收须给有效位。局部写入用共享的有限左侧邻域，去掉右端补零的依赖。没有绝对槽号、随窗重估的尺度或来自整窗的反馈。在同一根和完整左侧输入完全一致时，h 由同一个函数得到，滑动窗口后严格相同。窗口最早几根缺少支持，必须单列。u 通过窗内注意力重读这些内容，允许随新行情重新解释。这里的分工只约束信息来源，不指定每个维度存什么。

价格端共同估计开盘跳幅与带符号实体，让两者之和等于收盘变化。在局部变化与价位两边计分，防止校正代价全落到跳幅。保留整窗重建、两份完整状态差值、互补遮挡与相似度、过程事实的同一步训练设想。明确检查最新一根、平移一根后的旧收盘、局部先后与持续反复。先拿恒定输入和同窗换位验证等式，再用同容量的简单表示和未训练网络判断是否有额外复用价值。本次简单四价的高低先后读法仍高于训练状态。只解决价格回放不够。容量分配、优化与新判据未定，未授权正式启动。

<a name="cross-fit-result"></a>

## 上次结论｜逐根地址保留了，局部变化仍可能消失

**12 月 15 日，停止这套组合，不上 GPU。** [独立实验](../../experiments/20261215_crossfit_screen_v1/README.md) · [事前判据](../../experiments/20261215_crossfit_screen_v1/DECISION.md) · [八组结果与事后定位](../../experiments/20261215_crossfit_screen_v1/reports/20261215_synthetic_gate/review.md)。本次跑完了缩小到单层、16 维的 CPU 合成检查，没有训练真实行情。下面的六层模型仍是设计。

**要记住什么可以固定，怎样存仍交给模型学。** 先教价格、最大回落与反弹、在开盘价上下停留多久、反复几次。然后拿掉训练用读头，让模型比较两段四价汇总完全相同的行情，回答哪一段更早到顶。这个问题要求分清内部次序。

| 核对内容 | 新证据 | 对设计的影响 |
|---|---|---|
| 一种读法换一批样本是否更通用（F01、F11） | 相对在本批内学和答，高点先后两种子分别 +2.05、−1.33 个百分点。每四根合成四价的同容量参照达 73.61%，交叉组都只在 63% 左右 | 不把交叉监督定成默认方法。训练配对成功不代表换题成功 |
| 不同的行情会在哪里变得相同（F02、F05） | 1,997 对有效题中，交叉组分别有 106 和 280 对在写成字节时丢掉了两个片段之间的全部逐行区别。八格取平均未新增完全相同对 | 停止这次每根四个两比特值的写法。没有推翻逐根地址或所有 512 字节方案 |
| 价格头有没有用好状态（F02、F03） | 浮点交叉组从相邻行差值线性读取涨跌，相对猜不变的平方误差降低 42% 和 57%。原价格头输出的涨跌只降低 10% 和 9% | 同一状态有额外可读信息。保留局部差值核对，同时检查重建价位和滑窗一致性 |

**接下来应验证什么。** 先把价格路径与已经能从状态读出的相邻变化放在同一尺度上。设 zₜ 是同一扇已收盘窗口内的第 t 行，四系数读取给出 dₜ=wᵀ(zₜ−zₜ₋₁)。只要 w 在窗内共享，任意区间的变化相加都严格等于 wᵀ(z末−z初)。因此可以直接把 wᵀzₜ 当作一条可检查的相对价格线，再让模型从同一状态估计价位修正 rₜ。最终收盘的变化就是 dₜ+rₜ−rₜ₋₁。这里和两次滑窗整串状态做差是两件事。

某一边 |dₜ| 超过转折阈值 τ 时，若 |rₜ−rₜ₋₁| < |dₜ|−τ，该边修正后仍会保留方向并通过幅度门槛。两边都满足，原来读出的转折就能保住。这只是充分条件。简单读法也有误报，不能强迫所有判断都保留。需配对统计原本命中的转折丢了多少、原本虚报的修掉多少、价位是否漂移，同步核对未教问题。单纯写成加法允许修正项抵消全部信号，本身不提供保证。**这是待检验的结构假设。** 尚未选新模型，未排真实训练或追加调参。

<a name="cross-fit-plan"></a>

## 逐根地址原提案｜规定要保留的事实，让网络学习怎样存、怎样换题

**2026 年 12 月 15 日，研究方案，尚无正式实现。** 目标是当每根 K 线收盘时，用同一个编码器得到一份可保存的历史状态。使用者应能检查价格、顺序、持续和反复，也能临时教一个很小的读出器回答新问题。此次只做旧样本重算、可识别性检查与设计。此前[互补观察提案](#disjoint-proposal)仍保留为候选，尚未执行。以下改动及判据供讨论，未批准开训。

### 1. 一段真实行情可以同时出哪些题

[螺纹钢 2305 逐根四价](../../experiments/20261215_disjoint_views_v1/reports/20261215_gate/case.json)。A 从 2 月 16 日 22 时 08 分开始，B 从 2 月 17 日 13 时 36 分开始。各 24 根，合成开、高、低、收都是 4158、4162、4153、4157。按交易所当地时间。表内幅度为便于读数使用的原报价点数，正式拟议目标使用对数基点。

| 逐项询问 | A | B |
|---|---:|---:|
| 首次达到区间最高价 / 最低价 | 第 4 / 11 根 | 第 19 / 4 根 |
| 较早收盘到较晚收盘的最大回落 / 最大反弹 | 9 / 5 | 6 / 9 |
| 收盘严格高于本段开盘价的总根数 | 8 | 6 |
| 共分几次进入该区域 | 1 | 3 |
| 最长连续停留几根 | 8 | 4 |

主张把第二到第五行这类事实教给模型。第一行留下检查换字段与换问法。前者只从各根收盘和起点计算，后者要用盘中高低。两者存在相关性，属于相关能力迁移，不能宣称发现未知语义。判断基于已收盘数据，不猜同一根内部先触高还是先触低。

**旧清单的事后算术核对（F02、F05）**　沿用[同四价配对地址](../../experiments/20261215_disjoint_views_v1/reports/20261215_gate/market.json)，重算后样本摘要一致。只对每段取两个有序幅度及开盘线上下各自的总数、进入次数、最长连续长度。4,424 对中 4,418 对至少一项不同，剩余 6 对仍要靠更细内容分辨。此数仅为真值可区分率，不能当网络准确率。单用八个真实答案的差，按旧规范做线性读取，到顶先后约 64.93%，按高低中点判断连续停留约 72.81%。八个答案本身不能替代完整历史。

### 2. 状态有时间地址，每个地址的内容由网络学

旧草案把 64 行各复制 8 次，然后对指定区间均分八格。对一个通道，设 A 的每个元素为相应小格与原第 j 槽重合的根数除以小格长度，读取即 AZ。24 根正好从槽首开始时，八格只来自三行，A 的秩至多为 3。开发集 8,848 个片段中，8,406 个的 A 秩小于 8。两段共用同一份状态，区间相隔至少八根，4,424 个差值算子中 2,479 个也不足 8 秩。这个结论只约束时间读取的线性自由度。某行可以编码很多内部信息，不能据此认定时间细节已经消失，更不能解释上次采用插值读取的合成结果。

**建议把 512 字节从 64 个高精度位置改成 512 个低精度位置。** 保留同一预算，先给每根一个地址，不为具体知识划坐标。对长度至少 8 的区间，八格直接从各自互不相交的逐根地址均值取得。对应线性算子形式上满行秩。量化和表示坍缩仍可能让实际有效秩很低。

| 位置 | 张量，省略批维 | 决定和约束 |
|---|---|---|
| 输入 | 512 × 5 | 开高低收分别转成相对窗首开盘的对数基点，附可见位。尺度由训练区一次确定。遮挡发生在计算任何衍生特征之前，首开始终可见。量仓、指标、品种、周期和未来标签不进网络 |
| 局部特征 | 512 × 96 → 512 × 128 | 每根共享两层投影，配宽 5、步长 1 的残差卷积。保留逐根分辨率，编码器没有跨 8 根或 16 根降采样的必经通路 |
| 上下文 | 512 × 128 | 拟用六个预归一化注意力块，每块四头，每头 32 维，前馈宽 384，RoPE 用栏序。已发生窗内双向，全窗重编码。第 j 行可含其后到窗末的信息，不能当作 j 时刻的在线状态 |
| 写入 | 512 × 4 → 512 个字节 | 四个学习坐标各量化到四档，每行 4⁴=256 种组合，按每个坐标 2 比特打包。码值没有价格、强弱或类别的预设意义。一个时刻的 embedding 为整串 512 字节。连同模型版本和另计的窗首价格锚才能做报价回放 |
| 价格解码 | 512 × 4 → 512 × 96 → 512 × 4 | 解包后投影，四个核宽 3、膨胀 1、2、4、8 的残差卷积，输出相对开收和两侧非负影长，合成合法四价。单根解码最多结合含本根在内的 31 个位置。边缘遮罩单列。禁止从编码器中间层跳连 |
| 结构与检索 | 512 × 4 → 8 × 4 → 32 | 固定区间读取 R。第 j 格为从 s+⌊jL/8⌋ 到 s+⌊(j+1)L/8⌋ 前一根的四通道平均。可用前缀和。只需状态、起点与长度。短于 8 根保留逐根回放，不承诺八格统计 |

建议用 u=tanh(h)，d=round(1.5(u+1))，输出 q=2d/3−1。训练前向和保存回放都用真实离散档，反向对舍入使用直通近似，tanh 仍有饱和风险。[有限标量量化](https://arxiv.org/abs/2309.15505)提供离散码设计的依据，[直通梯度研究](https://arxiv.org/abs/1308.3432)解释这种近似。四个坐标不能理解成各存一个 OHLC 字段。编码器可跨位置分配信息，但 4,096 比特无法对任意精度的 2,048 个价格保证无损。应测逐通道熵、联合码使用率、真实打包差异、量化前后丢失及滑窗稳定性。若硬量化损坏事实读取，先否决这项存储选择，不据此否决多任务。

### 3. 同一步训练三类能力（F01、F03）

同一连续段取 513 根真实栏。前 512 和后 512 各编码一次，再对后窗做一次互补遮挡。所有支路共享编码器，看到的是独立前向的各自状态。两组、两个种子用同一批次清单。保留原始同合约和同周期限制，1、5、15 分钟分开成样本，不拼接。沿用[前案](#disjoint-proposal)的数据切分与休市、缺失、换月规则。60 分钟无合格满窗。只用训练区拟合尺度、网络和临时读法。

**第一类，价格与局部变化。** 两扇干净窗都回放全部 512 根。对数价位一组，逐根开盘相对前收跳幅、带符号实体、上影、下影一组。首根无前收，只屏蔽这一格。各字段先按训练期尺度和有效数平均，用 Smooth L1。每窗先平均两项再平均两窗。共同 511 根用于两个快照，但不按独立市场样本加倍。价位与局部变化由同一份 OHLC 导出，分同一份预算。

**第二类，过程事实能否被新读法取出。** 对后窗的 32、64、128、256 和 512 根各问一次，短段起点在合法范围内均匀抽，不强制对齐。另按距离和切口分层评测。对每段令 c 为收盘对数价，o 为本段第一根开盘对数价。

- 有序幅度为 D=max(0,maxᵢ<ⱼ(cᵢ−cⱼ)) 和 U=max(0,maxᵢ<ⱼ(cⱼ−cᵢ))。在对数基点上取值。D 和 U 能分辨一部分涨跌顺序，不能唯一确定路径。
- 对 c>o 和 c<o 各自统计处于该侧的比例、连续段数除以段长、最长一段长度除以段长。收盘恰好等于开盘时，不算任一侧，且中断连续段。首根就在该侧计一次进入。对长度 L 的布尔序列 b，次数为 b₁+Σⱼ₌₂ᴸ(1−bⱼ₋₁)bⱼ。用一次扫描取得所有真值。
- 八项标签由原行情直接生成。每个长度用训练期固定均值和尺度，常数目标另报无效。先对两项幅度平均，对两侧的时间、次数、最长各自平均，再按幅度、占用、反复、连续四族等分预算。组合只是训练目标，不能解释为八个独立自由度。

**关键变化是训练时就拆掉永久结构头。** 同一步把 32 个父窗分成两组 S 和 T，同一品种、同一合约及其衍生周期不能落在两边。早晚训练时间块分开，保证不重叠。两边都只来自训练期。每组约 16×5=80 行问题，但只有 16 个父窗，不能拿行数当独立证据。X 是 R 取得的 32 维特征，Y 为八个标准化答案。拟合组中心化 X、Y，只用拟合组的统计量处理另一组，预测时加回拟合组答案均值。

    W_S = solve(X_SᵀX_S + 0.01 n_S I, X_SᵀY_S)       [32,8]
    L结构 = (误差(X_T W_S,Y_T) + 误差(X_S W_T,Y_S)) / 2

公式省略了中心化和截距，误差用上述分族均方。正则项使正规矩阵正定。用 FP32 或更高精度做线性求解，梯度经过求解过程回到两边的编码器。每步结束丢弃临时 W。借鉴[可微闭式求解器](https://arxiv.org/abs/1805.08136)。两边都参与训练，交叉出题没有提供独立验证成绩。这种做法不能保证语义理解。这个训练目标只鼓励一种性质，即从其他行情学会的简单读法也能在这一批用。

**为什么答案固定，坐标仍可以自由学习？** 在直接使用中心化 X、各向同性岭惩罚、无逐列重缩放的条件下，对所有行同时做正交换基 X′=XQ。新读法为 W′=QᵀW，故 X′W′=XW。结构误差不会指定某一列存回撤。用两张 80×32 四档矩阵、八列目标与同一随机正交矩阵作双精度代数复核，最大预测差小于 10⁻¹²。该不变性只描述结构损失。任意旋转后通常不再是四档，真实打包至少保留逐通道换位和翻号的对称性。其他头、优化器和量化仍影响最终坐标。

**第三类，互补观察配对、完整状态差与共同历史。**

- 保留[此前的互补观察](#disjoint-proposal)，在同窗中把两段与匿名卡片做两种配对。两边都用有序目标，遮挡视图的 R 直接参与相似度。差分分数 Δ=(u₁−u₂)ᵀ(v₁−v₂)，损失 softplus(−yΔ/0.2)。甲乙不共享原始栏，卡片只能看到自己的观察，配对头在复用时拿掉。相隔时间短不能直接标为相似。
- 相邻窗的完整状态差按解包后的四档数值逐坐标相减，不对打包整数做减法。设旧窗为 1…512，新窗为 2…513。若所有价格每根都乘相同常数，且每根形状成比例，则两窗除以各自首开后完全相同。零差值不可能单独辨认不同的恒定涨幅。故只用一个共享的小线性卷积从完整差值读同槽相对价格变化，目标为 log(Pⱼ₊₁/Pⱼ)−log(O₂/O₁)，四价各算，乘 10,000。首项开盘恒零应屏蔽。第 512 槽是新增栏相对前一栏的去锚变化，使用真实锚另行恢复实际涨幅。新增栏完整四价仍由新窗状态回读。差值读头只看两个状态的差。
- 共同历史使用不同对齐。把旧窗第 2…512 根和新窗第 1…511 根还原到同一价格坐标，再约束 511 根已发生价格的分歧。允许上下文改变状态，禁止要求整个向量相等。若用整窗 D、U 的差作为唯一更新任务，训练银行可平移的 2,047 窗里仅 96、116 窗发生对应变化，零答案捷径很强。
- 三类损失每步全部计算。第三类内部将配对、差值、共同历史各按自己的有效数等分。起始三类等份，在训练区预检用相同初值校准共享写入梯度，锁定两组通用的尺度。保留各项实际权重、量化前后数值、梯度夹角、裁剪率与实际更新投影。只看损失数字或梯度范数不能判断谁帮助谁。出现零梯度、持续饱和或信息旁路就暂停，不静默撤掉任务。

### 4. 能证伪什么，怎样避免再走回头路（F11）

当前只推演。上一项“配对梯度是否传回”的提案保留，不能把它和这轮设计当作同一个对照。这里建议优先查**同样的结构知识，要求换行情读是否比在本批自读更有用**。两组都跑全部任务、两次岭求解及所有窗口。对照把 W_S 用于 S、W_T 用于 T。候选交换应用。两边保持相同初值、容量、提问、权重、步数和评分。自读分数存在拟合优势，决策只用冻结后的新行情。该比较只识别交叉训练的增量，不单独证明量化、配对或显式任务本身有效。

1. 价格和过程已教内容分开验。冻结编码器，读取和复核真实打包字节，移除训练用读头，重新用训练银行的小样本拟合一次固定读法。保留 3,687 对高点、3,713 对低点、4,112 对中点持续题，高低点看各自片段内第一次出现的相对时间。持续改用高低中点。主动训练过最长连续这一概念，必须标为换阈值，不称完全未教。原高点次序专用规则满分仍列出。
2. 若后续实施，沿用前案的主评下限作为起点。两个种子分别胜过同训对照 3 个百分点、各自初值和既有等字节线性参照 5 个百分点，且按原 27 块配对区间下界为正。其他任务的进步不能抵消价格、持续或滑窗损伤。另加八个真实答案作反作弊参照。若只能复述这八项，不认通用迁移。直接检索、读出后分类与规则还原仍分列。
3. 比较前须先以相同初值、相同合成窗口测实打包、量化前后和无头读取，核对早晚组隔离、错换状态、滑动一根后的真实地址和外部价格锚。全精度诊断不当同容量候选。已有的 96% 合成配对率不能替代这些验证。若合成测试仍只有配对读头提高，去掉它后状态没有可重复的进步，先停，不增加规模。
4. 本次没有新建训练入口。当前未锁定新方案的饱和度、价位与波动尺度、滑窗稳定性阈值、实际时长和内存，不能据此开训。原拟议预算仅供成本估计。需另行确认、实施与审计，旧代码和已封存的结论保持原样。

<a name="disjoint-proposal"></a>

## 前次建议｜小规模 GPU 验证配对信号是否进入状态（未执行）

**12 月 15 日，方案与上机判据。** [数据和合成原型](../../experiments/20261215_disjoint_views_v1/reports/20261215_gate/review.md) · [拿掉读头后的复核](../../experiments/20261215_disjoint_readback_v1/reports/20261215_readback/review.md) · [上轮失败的具体限制](#position-review)。真实网络尚未运行，本节不是 CUDA 启动入口。只建议做一次机制比较，不启动大模型扩容，也不重开上一套残差配方。

**要回答的问题。** 同样一份 512 字节历史，如果只用原生价格与片段的真实对应关系，让配对误差直接更新编码器，去掉配对网络后，是否比只用价格训练更容易读出行情的先后和持续？以后若用户问形态，应该能在同一份状态上换读法，不必重新打开原始行情或训练编码器。

[真实例子](../../experiments/20261215_disjoint_views_v1/reports/20261215_gate/case.json)来自螺纹钢 2305 合约。两段各 24 根一分钟线，开 4158、高 4162、低 4153、收 4157。第一段第 4 根见高、第 11 根见低，第二段第 4 根见低、第 19 根见高。模型在训练时没有老师告诉它哪段先摸顶。训练后我们用这类问题检查它留下了什么。

### 为什么这次值得做，哪些结论还不能说

1. 上次的初始数学编码已能取得 74.21% 条件检索，两个候选训练后只有 74.08% 和 74.37%。那道题限制了写入内容和读头能修正的幅度。本次不输入顺序叉积、时间差基、波段标签、技术指标或专家决定的相似度。旧方案留下的容量、按区间提问与严格对照有价值。
2. 从一分钟开发集 11,247 个不重叠父窗中找到 4,424 对同合约、同周期、等长、开高低收逐一相同的真实片段。甲每八根看第 1、2 根，乙只看第 5、6 根。用原始观察的归一化内积配对，保序为 70.93%，按字段分别排序后为 58.07%。这是数据中存在信号的证据。两个视图分开取样，行情相关性、价格惯性和报价粒度仍可能成为捷径。5 和 15 分钟只有 84 对和 1 对同四价样本，不外推。
3. 合成配对得分 96.09% / 96.88%，拿掉配对网络后，在新合成路径上判断哪段先到顶只有 71.31% / 71.31%，无序组 71.71% / 70.42%。而且无序卡在合成交换题上必然打平。**原型通过信息通路检查，状态独立增益未通过证明。** 不把配对率当主结果。
4. 每根只存一字节最高价次序，3,687 对真实到顶题直接按规则能全对。限制到相同的简单线性读取，该编码为 68.00%。这说明“特定问题有没有答案”和“很多新用途能否低成本读出来”是两件事。原高点题保留为事先指定的迁移测量，单题不作晋升依据。主决策还要求持续和价格保护。

### 先把问题变成可以自我监督的观察（F01）

例如同一窗内抽两个不相交的 64 根片段 I、J。甲看到完整历史背景，但两段内部每八根只保留两根，两段使用相同相位。乙拿到各段中另外两根组成的两张独立卡片。乙看不到品种、价格锚、绝对时间、片段位置与外部历史。两张卡的顺序随机。要判断哪张来自 I，哪张来自 J。**唯一配对标签由原始采样地址给出**，无需老师给行情定性。训练不要求两段的四价相同，不按测试规则挖负例。

- 一窗仍取同一月份合约、同周期 512 根已收盘 OHLC。继续使用唯一 tqdata_2015 缓存及原切分。训练早于 2022-10-01，开发限 2023—2024，保留五品种、校准和最终区。每种周期独立产生窗口，1、5、15 分钟可同批。交易日期、官方换月、无效及补齐栏、休市与缺失遵循已核验的连续段。无品种、周期特征、时间戳、量仓或未来预测梯度。
- 每窗等概率抽同长片段，训练长度 32、48、64、96、128，至少隔 8 根，两端留 8 根。对合法起点对均匀抽样，随机交换标签。相位取 0 至 7，甲看相对位置余数 φ、φ+1，乙看 φ+4、φ+5，模 8。甲在片段外另遮两根邻栏防止开盘复制前收。用观察掩码区分缺失与实际平栏。不可由未遮挡全窗生成局部收益、均值、方差、技术指标或缓存后再遮挡。乙仅依自身观察做对数价去单一均值和均方缩放，常数卡置零。相同卡配对按平局记录，不能丢弃难题。
- 先全窗一次干净编码，再用同一套参数编码甲。**甲的状态和干净状态分开**，不许把干净编码的任何值传到甲。无跨批归一化。甲卡看到的每个时间位置真实属于已经发生的历史。这里遮挡的用途是让两份不重叠的观察彼此辨认，不要求从少量线索猜出唯一一条随机路径。

### 让写入端学习坐标含义（F02、F05）

建议的正式结构比已测 CPU 小原型增加上下文层。唯一保存对象为 Z。原型检验了重叠写入和可学习配对，未测下面的注意力层、固定区间读取及真实迁移。

| 位置 | 张量（省略批次） | 作用 |
|---|---|---|
| 逐根输入 | 512 × 5 | 四价相对窗首开盘的对数基点和可见位。首开始终可见。尺度用训练银行各窗高低幅度的共同中位数，固定、记录，不传逐窗尺度 |
| 局部写入 | 512 × 96 → 64 × 128 | 宽 5 卷积加 SiLU，再核宽 16、步长 8、两端补 4 的卷积。邻近记忆位置共享观察，保留子栏顺序。没有求和或最大值硬编码 |
| 上下文 | 64 × 128 | 四个预归一化残差块，四头，每头 32 维，按栏序 RoPE，前馈 128→384→128。仅在当前收盘以前的窗口内双向建模。整窗为一个样本，不能把中间行当历史时刻的可用输出 |
| 保存 | 64 × 4 → 256 | 每个位置同一可学习线性层 128→4，实转 FP16，恰好 512 字节。无四价旁路、无固定坐标语义、无解析初值或残差上限。价格锚、时间和合约另计，检索不读取 |
| 价格监督 | 64 × 4 → 64 × 96 → 512 × 4 | 只从 Z 按行恢复八根相对四价。输出开收和两侧非负影长，组合为合法高低。与配对分开，训练后可拆。报告锚定的实际报价误差和不加外部锚的相对误差 |
| 区间读取 | 256 → 8 × 4 → 32 | 将每行按覆盖范围展开八次，每个待问区间按相对长度分八格。利用前缀和作差求每格均值，展平。位置边界不必是 8 或 16 的倍数。读取不引入参数 |
| 乙卡目标 | L/4 × 4 → L/4 × 64 → 32 | 逐根共享网络，乘按相对位置插值的可学习向量后取均值再投影。两张卡权重共享，只有训练时使用。没有独立大教师，没有类别字典 |

区间用零起点、左闭右开。令 `D[j] = Z[floor(j/8)]`，`P(t) = sum(D[0:t])`。任意一格 [a,b) 的读取为 (P(b)−P(a))/(b−a)，八格边界为 s+⌊j(e−s)/8⌋。P 仅是展开 Z 的临时运算，使用 FP32。**能精确减去的是已编码坐标的覆盖量**。同一行的四个数已受邻栏和上下文影响。这个等式不保证从中精确切掉原始价格，更不能消除槽内碰撞。八根以内的时间分辨率和每步换相位是明确风险，要用下文的切口和移窗测试单独验证。接口支持至少 8 根的区间。

用完整 512 根状态回答当前行情，历史滚动一根便重新编码。向量本身可持久保存。按范围比较时临时取 R(Z,I)，无需原行情。需要描述标签时使用冻结向量训练小型读出，不能再称零样本。恢复原价始终另报价格锚的开销和有效性。没有能力恢复同一根内部未知的成交顺序。

### 数学依据与训练步骤

设两个单位化区间读数是 u₁、u₂，两张单位化卡片是 v₁、v₂。比较两种一一对应的总分，分差为

    Δ = u₁·v₁ + u₂·v₂ − u₁·v₂ − u₂·v₁
      = (u₁ − u₂)·(v₁ − v₂)
    L配对 = mean softplus(−yΔ / 0.2)，y 属于 {−1,+1}

对两种配对按指数分数归一化，正确配对的负对数概率就是上式。若打分中额外加任何只取决于行或列的项，两种配对各出现一次，相减为零。若两段或两卡完全相同，分差为零，损失为 ln 2。这个性质排除单独偏好某一张卡的取巧，无法排除两视图恰好共享相同价格水平、方差或局部纹理。恒定输出也可能是驻点，必须监测有效秩、方差、错换状态和未训练对照。该目标没有保证自动发现人类语义的定理。

同一步另训真实价格。使用训练区共同尺度归一的对数四价。价格损失为完整四价与相邻四价差的 Smooth L1 均值各半，各自按实际元素数平均，β=1。价位限制累积漂移，差分处罚把波动压平。两者不是独立标签，需分列贡献。模型不直接拟合“高点在前”“站稳”“突破”等规则。历史相邻满窗的整向量差这轮只用于诊断。当前直接参与学习的差值是同窗区间向量差。两种差值含义不同。

**建议的单因素对照**。两个训练组均可看有序卡、均使用相同价格回读、掩码、目标和无参数区间读取。对照在配对通路上将 Z甲 截断梯度，乙卡网络仍更新，写入只受价格监督。候选打开同一条梯度。关闭配对梯度不关闭配对计算。相同种子复制同一份初始权重，独立 AdamW，两个目标方向共享写入权重，无权重跨组共享。这个对照在 GPU 方案中取代已暴露结构性平局的无序卡。它能估计引入整项配对梯度的增量，不能单独归因于遮挡、排序或某层注意力。

为避免重演上一轮裁剪失衡，两组先算两项未截断的写入梯度。用两组对应范数的平均值作共同尺度，指数滑动均值衰减 0.95，首步直接初始化。各项权重取尺度加 1e−8 的倒数，再归一使和为 1，权重脱离反传。写入梯度 g = w价 g价 + λ w配 g配，其中对照 λ=0、候选 λ=1。价格头和乙卡头两组都按各自加权项更新。写入、价格头与卡片头分别裁剪到 1。这样只控制任务量级，无法保证两项同时改善。每 256 步记录裁剪率、夹角、各项梯度与实际 AdamW 更新的内积，后者只是一次局部变化的一阶估计。无事件头参与训练，不用未来信息。

### 如何决定是否继续

- **预算**　一次单卡机制验证，42、43 两种子各跑成对两组，每组 4,096 步，批量 32，每周期 10 或 11 窗轮换，131,072 次干净父窗曝光，每窗另算一个遮挡视图。按周期等机会、品种均衡、品种内合法训练地址均匀。峰值学习率 0.0003，256 步预热，余弦至十分之一，权重衰减 0.01。每 256 步同存配对断点及随机状态，末步唯一候选。可用显存上限取 84 GiB 与实际显存的 88% 中较低者，缓存就绪后另留 5 GiB，预检、两种子、验证、独立恢复和导出总执行预算 2 小时。预检保守估计不够就停，不删任务或更换步数。尚未测本架构的 CUDA 耗时。
- **主比较**　沿用锁定的同四价配对及其顺序。主迁移题为谁在片段内部更早首次达到各自最高点，平局剔除。只给干净 Z 和边界，拆掉两头。读取 R(Z,I)−R(Z,J)，用同样的无截距岭回归读出。仅以训练配对标准差缩放，正则取 0.01 乘训练题数。主评 764 对拟合、3,687 对开发。权重不传回写入。第一道题检验信息能否被简单读取，不宣称超过专用规则。
- **机制通过**　两种子分别比同训截断组高至少 3 个百分点，同时比自身零更新与最强等字节固定线性参照分别高至少 5 个百分点。参照先按[已复算的完整表](../../experiments/20261215_disjoint_readback_v1/reports/20261215_readback/ridge.json)逐题取最大，最高点题为 68.4567%，因此至少约 73.46%。每项均按原 27 块共同重抽 3,000 次，随机种子 151215，配对差 95% 下界为正。真实卡片配对率只作诊断。须同时检查时间、品种、片段长度和波动率捷径，只有错换状态后落回 45% 至 55% 方可解释。错位按开发父窗序列循环移半数，保持原问题地址。
- **不可牺牲的内容**　相同方法读另一侧低点与最长连续停留，每题相对同训对照、各自最强等字节线性参照的降幅各不得超过 2 个百分点。持续题均指超过整段最高与最低中点的最长连续收盘根数，平局排除。历史同一批一分钟父窗按距今 1–64、65–256、257–512 根拆分，四价各自 MAE、相邻收盘差 MAE、四价合并绝对误差 P90 均不比对照高 5% 以上。两侧影长 MAE 同限，真实临近涨跌两侧大于 0.5 对数基点的同位峰、谷分别评精确率和召回率，最多下降 2 个百分点。平段误报率最多增加 2 个百分点。无有效输出记不通过。另报相对简单编码、旧问题的原值，不替代以前未过的价格验收。
- **稳定和直接复用（F03、F11）**　同一连续段中允许向后移一根的父窗，比较两窗口都覆盖的同一绝对区间。价格先各自换回真实锚，再比较共同 511 根。平均绝对分歧不超过对照的 1.05 倍。主迁移问题在可用交集上改判比例最多高 2 个百分点。按区间起点模 8 全列，不把移窗作新独立样本。单列冻结后的区间余弦直接检索，使用训练银行中异品种的有序片段对，用高点先后真值选择同号和反号的历史片段对各一组，固定种子 151215，按倾向方向等概率左右随机。比较的是两段关系向量，不传真实符号。直接检索只有双种子均较同训对照及最强等字节同读法各高 5 个百分点、配对下界为正才支持该独立用途，不能替代主判。强规则上限仍并列。
- **停止**　主判和保护均过才保留为机制候选。只配对有进步则关闭该训练方式。价格受损、种子不一致、主提升不足或区间跨零，分别记录代价或证据不足，均不追加同配方。直接检索单列。即便全部通过，只说明特定样本和读出成本下有迁移信号，未证明通用语义。独立留出、预测、MoE 扩容均不自动开启。
- **工程条件**　另建实现并封存。执行前生成相同训练清单及所有区间、卡片相位、验证与移窗地址哈希。以合成同价异序、颠倒候选、扰动不可见原价、断开配对梯度、误接干净状态、置换位置做反例检查。审计对照组卡片仍更新且配对对编码器贡献恰为零，候选该项梯度非零。验证实际存储、两组首步、全梯度、重启复现、预算和恢复全包。只有用户可在 AutoDL 启动。

### 理论借鉴和本项目的新假设

[TS2Vec](https://arxiv.org/abs/2106.10466)给出多尺度时间表征及上下文一致性的参考。[I-JEPA](https://arxiv.org/abs/2301.08243)研究从上下文恢复被遮挡区域的表征。本方案用两组实测互补观察的一一配对，既不要求恢复唯一不可见行情，也不使用预训练教师。[PPT](https://proceedings.iclr.cc/paper_files/paper/2025/hash/7ffafadc6100ef20a85d449bb05291a9-Abstract-Conference.html)研究时序块顺序监督，这里只交换配对候选，不对真实 K 线重新拼接。[对比学习捷径研究](https://arxiv.org/abs/2106.11230)说明需独立查取巧，[GradNorm](https://arxiv.org/abs/1711.02257)启发梯度量级校准。这里使用两组共用的滑动尺度，未完整复现 GradNorm。创新假设是把互补观察、可直接按地址相减的紧凑状态、天然四价同形反例与梯度截断对照组合检验。文献不能证明该组合首创或在期货上有效。

<a name="position-review"></a>

## 上轮结论｜段内信息用上了，检索没有稳定超过数学初值

**2026 年 12 月 15 日，结束本次配方。** [逐题复核及切口诊断](../../experiments/20261215_position_memory_v1/reports/20261215_development_ee069d44/review.md) · [运行核验与备份状态](../../experiments/20261215_position_memory_v1/reports/20261215_development_ee069d44/audit.json)。两个种子、两个组均完成 4,096 步。主评为 11,247 个一分钟开发窗。检索和幅度均值均未过线，较早区间误差保护未通过。停止这套写入与修正方法，不重训，不开最终留出。

- **顺序与幅度同训、条件检索（F01、F05）**　数学初值检索 74.21%，保留子段后两个种子为 74.08% 和 74.37%，错换状态后约 50.7%。同一个向量在回答问题，现有结果没有证明顺序能力因训练而稳定提高。
- **段内位置和读头贡献（F02、F11）**　候选比同训对照仅多 0.057 和 0.262 个百分点，幅度误差增加 0.063 和 0.051 对数基点。临时关掉候选的子段信息会变差，说明有依赖，不能据此判断净增益。
- **发现与边界**　109 根由开头 13 根加六个完整段构成。固定数学写入时，即使允许每道题单独最有利地调节受限读头，检索至多 78.03%。事后给开头一段原始真值则达到 82.59%，这是借助答案的定位值。正式模型也更新写入端，上界不约束训练后的模型。若重新研究，先检查任意切口能否从状态扣除区间外贡献。当前不排下一轮训练。
- **资产**　两份配对模型已收到导出清单，实际离机文件待核。保留云端权重与回执。

<a name="position-memory"></a>

## 已完成实验｜同样的 512 字节，记住段内位置有没有用

**12 月 15 日已按下述方案完成。** [执行命令](../../experiments/20261215_position_memory_v1/README.md) · [训练与判断规则](../../experiments/20261215_position_memory_v1/DECISION.md) · [逐文件复核](../../experiments/20261215_position_memory_v1/reports/20261215_readiness/review.md)。这次只检验一项改动。将 16 根 K 线分成四份，写入时看见各份的差异，能否让同一个向量既分清先后又记准幅度？

- **写入与检索（F02、F05）**　每组都把同周期的 512 根开高低收写成 256 个半精度数。对照把四个子段相对父段的差异置零，候选保留，查询端只接收状态和问题。两组共享计算方法，各自有 48,588 个参数。段内输入列在对照上不传任务梯度。
- **顺序、幅度与条件排序同一步训练（F01）**　种子 42 和 43 各配一组。从每个种子的一份权重复制两套，共用每一步的行情、问题和候选，分开更新。损失权重 0.35、0.35、0.30。按训练题的统计量检查过排序饱和，两组统一用 tanh(t/4)。各 4,096 步，每步 32 窗，末步一次判断。预检与正式入口分开，执行合计上限两小时，命令间等待不计。配对断点每 256 步一次。
- **定位收益（F11）**　主评和保护线沿用下方立项判断。另在同一批题上用数学初值、关掉读头修正、关闭候选子段和错换状态、区间、字段做诊断，不新增训练组。只有双种子分别过线、相对同训对照重复同一优势才认定位置带来独立收益。5、15 分钟只观察，最终留出不开启。
- **完成情况**　原始数据重建与哈希核对、真实训练地址和评测清单复算、全步数合成演练、短流程恢复均已完成。两个种子已完成真实训练及开发评测。详见[当前结论](#position-review)。

<a name="conditional-capacity"></a>

## 上机依据｜值得验证同一份 512 字节记忆能否保留段内位置

**2026 年 12 月 15 日 · 只建议一次有限的 GPU 比较。** [完整复算与反例](../../experiments/20261215_conditional_capacity_v2/reports/20261215_gate/review.md) · [原型失败记录](../../experiments/20261215_conditional_capacity_v1/reports/20261215_capacity/review.md) · [事前判断卡](../../experiments/20261215_conditional_capacity_v2/DECISION.md) · [复核清单](../../experiments/20261215_conditional_capacity_v2/reports/20261215_gate/audit.json)。已执行真实行情算术和合成网络检查。当时提出的配对试验已独立实现，见[当前实验](#position-memory)。更早的 GPU 结果见[冻结价格读出](#consensus-review)。

- **写入前能丢掉什么（F02、F05）。** 同一对上影和阴线在 16 根内平移，可以让新原型的 3,072 项聚合输入逐数相同，切到指定历史后却必须给出相反的先后答案，最大回落分别为 2、8 个对数基点。保留四根子段就能区分这对输入。位置是在区间聚合时被抹掉的，盲目加深后面的注意力或解码器无法补回。
- **为什么值得验证（F01、F11）。** 11,247 个一分钟开发窗中，暂时保留全部时间差，分组由 16 根细到 4 根，检索由 80.26% 升到 92.23%。直接硬压回 512 字节只剩 63.98%。真实问题是能否通过学习，在相同存储下同时留住局部顺序与幅度。两次固定合成试验已通过最低通路检查，幅度却比数学初值差，必须保留零更新对照。

### 一次真实训练需要作出的决定

**目标与范围。** 用截至当前收盘的一份状态回答多个历史问题。下一次只验证顺序和幅度能否共存，属于对当前通用记忆的一条研究分支。旧的多尺度模型、整窗行、价格重建和描述任务均保留原记录，不替换线上候选，不重训旧模型。严格比较一份状态的全部字节。原 32 行状态及未压缩行情仅作定位。原价与量仓、单行完整回放、跨任务迁移仍是分开验收的目标。

**建议的独立实现。** 一条样本仍为同合约、同周期 512 根已收盘 OHLC，无周期编号、外部价位、品种或未来标签。以对数价差生成先后和跨栏幅度的必要统计。每个精确间隔 1 至 24 都保留两种顺序、两个方向幅度的贡献。先以结束位置按四根分段，得 [B,128,4,24]，重排到 [B,32,4个子段,4个量,24]。这一步只在写入时发生。

- **对照**先对四个子段的顺序求和、幅度取最大值。**候选**还可读取各子段与父段的区别。两组同形状、同初值，子段差异通路在对照组置零。两支均从相同的两个数学基向量起步，父段两类顺序、两类幅度各有两个坐标。每支用父段和四个子段的 240 个数，经 240→96→4 的小网络作残差修正，输出层零初始化。只比较能否利用额外的位置证据，不把效果归因于更多有效输入之外的独立因素。
- 最终只存 [B,32,8] 展平的 **[B,256] FP16**，每窗 512 字节。原始行情、子段、聚合前张量、问题答案一律不能进入查询端。问题在写入之后才给出，包括起止位置、字段对和最大间隔。两组用相同的边界读取，按两根均在区间内的条件计算重叠。顺序可相加，幅度比较最大值。另让一个共享的小型边界读头只凭本段的 8 个数和相对切口位置调整非完整段，输出层也从零开始。冻结读头的基础投影另测，确认收益是否在状态中可用。
- **每步同时学两类连续事实和对应排序**。对训练窗抽取 71 到 133 根长的任意区间，跨度从 2、4、6、8、10、12、14、16、20、24 抽取。分别监督上影与阴线、下影与阳线的有序偏向，以及高到后低和低到后高的最大价差。由相同批次构造保持与反转两类候选，训练条件排序。用各侧有效题先平均，方向 softplus、log1p 幅度 Smooth L1、候选得分差 softplus 权重 0.35、0.35、0.30。保留全项梯度、零值覆盖、分支范数与实际更新记录。不用测试跨度 7、13 作训练目标，原子特征仍含相应位置。本次不是未教语义的独立证明。

**预算与停止。** 建议单卡 CUDA，两个种子 42、43 各同时训练对照与候选，均从零修正起步。每组 4,096 次更新，每步 32 个训练窗，1、5、15 分钟各 10 或 11 窗轮换，两组共用地址、问题、候选顺序和独立优化器。各组 131,072 次曝光，末步唯一候选。AdamW 峰值 0.0003，256 步预热，余弦降到十分之一，裁剪 1，权重衰减 0.01。每 256 步保存三类随机状态、地址、模型及优化器。建议总预算 2 卡时，按一次预检的四组耗时、导出与安全余量核对后再启动。预算不足不偷减样本或删任务。

**主门槛来自两个最强的同容量对照。** 固定一分钟最近 109 根的同一组查询，分别为 11,247 个窗及 2,048 个更早候选。每个窗两对候选、每对两个问题，保持与反转各半。两次分别要求检索比逐根量化至少多 5 个百分点（约 80.72%），连续误差比四根合成至少低 10%（约 2.48 对数基点以内）。以未四舍五入值计算，按原 27 个时间块配对重抽 3,000 次，两个增益的 95% 下界都须为正。对照同样接受这一标准。候选若要证明子段位置有独立增益，须较同训对照检索多 3 个百分点或幅度误差再降 10%，对应下界为正，另一项不得退步超过 1 个百分点或 5% 相对误差。保持和反转两组、较早 109 根、幅度第 90 百分位分别保护，按各自最强同容量非神经对照，排序最多损失 2 个百分点、误差最多增加 5%。若仅同训对照达线，保留更简单的对照。若都未过，停止该压缩配方。两种子或区间不一致则记证据不足。所有结果只作开发决策，不自动开留出。

**立项时的工程要求。** 配对代码须独立发布，核对四根子段在同输入反例中的可分性、原始形态旁路、初值、批次、掩码、错位反例、查询是否偷用答案、精度、显存、保存恢复、完整包与运行时长。未完成不得用算术脚本冒充训练入口。只有用户可在 AutoDL 执行真实训练。已有六个完整模型的离机校验仍待回执。

<a name="conditional-memory-audit"></a>

## 上一阶段｜先确定在比较什么，再让同一份记忆回答不同问题

**12 月 15 日 · [开发算术复核](../../experiments/20261215_range_reentry_v1/reports/20261215_development_arithmetic/review.md) · [事前口径](../../experiments/20261215_range_reentry_v1/DECISION.md) · [结果](../../experiments/20261215_range_reentry_v1/reports/20261215_development_arithmetic/results.json) · [真实反例与数据资格](../../experiments/20261215_range_reentry_v1/reports/20261215_development_arithmetic/mechanism.json)。** 未训练，未使用真实权重。已结束对上一套回放网络的局部修改。两项最高目标仍是保留历史和描述当前，最终留出继续封存。

- **问哪段历史（F02）。** 沪银同一段 32 根的收盘，按前 32 根最高收盘 5433 看，突破后始终守住。按前 128 根最高收盘 5437 看，突破后曾退回再上。相同两名历史候选的正确排序随之反转。对一对固定向量只算一次距离，无法同时排对这两个问题。可以保留同一份向量，让读取方式响应所问的区间与字段。
- **保留什么信息（F05）。** 一分钟开发区 11,247 个完整不重叠窗口中，480 个满足更换回看长度、同一候选对须反向排序的条件。512 字节的收盘次序编号配合明确规则，可使其中 479 组全部标签正确。单独模仿这种规则没有必要。改问前高取最高收盘还是盘中最高，另有 861 组需要换排序，收盘编号缺少这个字段。两个样本数不能相加，也不是神经模型成绩。
- **能否直接复用（F11）。** 已导出向量可做的同方向跨品种检索有 455 问。同类排在异类前面的概率，过程向量 54.06% / 54.24%，原四价 53.87%，次序编号 54.02%。没有达到多 5 个百分点的门槛。按规则可读和直接检索要分别验证。价差按最小变动价位取整仍未守住原转折保护，停止在这个局部问题上追加训练。

### 下一次 GPU 应当换来什么证据

下面保留当时的拟议方向，最新选择见[当前判断](#conditional-capacity)。**交付目标是一份只需编码一次的 512 字节状态，能在不回看原始 K 线的情况下按范围、价格字段和过程寻找历史。** 真实原价档案另存，不给向量成绩免费使用。明确的规则通过程序即可准确判定，学习模型的增量必须来自复用、迁移或相同预算下的信息保留。

1. **让每次读取得到不同的比较依据。** 仍是一窗 512 根同周期 K 线，1、5、15 分钟分开成样本。固定上轮两个过程编码器。对照只用原整窗行，候选从内部 [32,256] 的区间行加入起止地址，以一次可学注意力汇总为 [256]，均按 FP16 存储。32 行在编码结束后释放，不准读头回连。保留全 32 行作容量参照。训练组和对照用同规格的可训练汇总器，单行组只供应整窗内容。既有单行也单列供参照。
2. **问题不包含答案。** q 只指明参考段、观察段、比较字段和关系类型。两侧共享读取器。候选接口为 r(q,z) = normalize(M(q)z)，由问题决定 64×256 的线性投影，输出 [64] 便于按同一问题批量检索。可用少量共享矩阵的加权和产生 M。比较两个投影后的夹角，不能输入真实边界、真实突破方向或候选标签。冻结同一 z 后打乱问题、改错时间或换字段，分别测退化。距离固定、问题固定及专门规则各自单列。
3. **同一步联合训练。** 从已经发生的窗口采样参考段与观察段。学习不同字段的相对高低与距离、先后及持续时长，用同一批片段比较同一关系下的相似过程，再用随机时间地址读取价格变化、实体和影线。最后一项保护历史细节。困难对照保留相近净变化与振幅、改变发生次序。用真实历史的可复核事实造题，避免把某个固定距离作为全部语义。先后、持续、反复的旧未教题保留作桥接，正式迁移题的完整关系和组合不进入训练或挖掘候选。尤其不直接训练本轮的二次突破标签。
4. **同一次验证给出归因。** 固定内容只换提问方式，检验现有行能否直接复用。相同提问器换成局部汇总的单行，检验单行写入。若全 32 行能答而两种单行均失败，限制在当前汇总或存储预算。若全 32 行也失败，先复查监督与题目。上述失败均不能证明所有编码器无解。若条件读取已足够，不为更新编码器再跑一轮。
5. **开卡前的硬条件。** 先用同样 512 字节的收盘次序、含高低价的简单编码和同预算读出建立强基线。仅靠规则能做好的问题只作边界检查。至少一类不直接教答案的跨字段检索和一类独立连续事实必须有可靠样本与提升空间。比较还需有不要求反转的反例、未提供方向的自然查询，防止学成逢问必换。用合成同价异影线、同幅异顺序和重复参照验证输入、梯度与旁路，固定阈值、成本、双种子、停止条件后才交用户预检。未满足这一条不安排 GPU。主动保留原四价、转折、原单行和全状态的差异，不用新的检索分替代过去未通过的验收。

**同容量反例已经把下一轮的难度抬高了。** 事后把 512 根收盘和每 16 根的最高、最低价共 576 个值在同一窗内编码为 7 位次序数，实打包 504 字节。加上规则后，换长度的 480 组能完整答对 474 组，换字段的 861 组能完整答对 838 组。这些题以 16 根边界对齐，对这种编码有利。它没存逐根影线、开盘和真实幅度。它与用 512 字节保存全部收盘次序的方案是两个不同对照。

**建议把主挑战改为同一份记忆的跨用途复用。** 同时问不按 16 根对齐的任意区间、幅度大小、影线发生的先后及回到区间内所用时长，再看按题找相似历史。例子是两段走势收盘次序相同，高点也一样，但一次长上影发生在退回之前，另一次发生在退回之后。还要检验价格整体缩放时保持形态、幅度改变时按问题区分。输入只包含已收盘 OHLC，不能判断同一根内部先到高还是先到低。

**出发前先用算术挡掉没有胜负空间的 GPU 实验。** 预留新的关系组合，不把当前已反复查看的题当独立确认。建议成本上限为每窗 512 字节且每条记录只编码一次。需要至少一类直接检索和一类连续事实在强基线下有明确提升空间，再决定训练。拟议最低增益为检索多 5 个百分点、连续误差相对下降 10%，两种子分别满足并检查配对时间块下界。已接近满分的规则题只做能力保护。不允许靠牺牲已学到的先后和反复换取新题分数。具体抽样、保护线和时长预算须在独立实验中事前固定。只满足已知规则题时停止，保留确定性工具，不能将其记作模型进步。

<a name="consensus-review"></a>

## 上轮开发结论｜完整记忆里还有价位线索，段内平滑压小了真实转折

**2026 年 12 月 15 日 · 两个种子各 6,144 步，三组读法均已完成。** [结果与决策](../../experiments/20261215_price_consensus_v1/reports/20261215_development_648999be/review.md) · [复算明细](../../experiments/20261215_price_consensus_v1/reports/20261215_development_648999be/recomputed.json) · [运行与备份核验](../../experiments/20261215_price_consensus_v1/reports/20261215_development_648999be/audit.json)。完整修复未过，保留两项机制发现。本配方结案，最终留出继续封存。

- **历史能读多准（F02）。** 两个旧过程模型的编码器和原解码器全程冻结。在相同的 238 个一分钟开发窗口中，距今 65 至 256 根的四价平均误差从 17.72 / 16.65 降到 6.07 / 6.07 基点。峰谷位置、类型和同根四价同时正确的比例从 11.02% / 10.90% 提高到 35.72% / 33.72%。
- **额外记忆有没有价值（F05）。** 只校正旧报价已能降到 7.62 / 7.13 基点。再读区间状态，误差再降 20.41% / 14.86%。允许局部信息修正第 256 和 512 根收盘也有独立收益。保留多个区间共同定价的思路。结论限于完整 32 行与本次读法。
- **能否交付（F11）。** 中段平盘误报从约 22% 降到约 4.6%，但真实峰谷召回从约 96% 降到 85.50% / 83.50%，跌幅超过允许的 2 个百分点。价位误差仍高于余弦压缩。事后只保留分段校正，召回仍接近 96%，平段误报却回到约 21% 至 23%。真正的取舍在逐根区分小幅转折与噪声。若后续继续，优先查局部记忆能否在相近波幅下区分二者。未启动新实验。

本机已留开发复核包和回执。本次两个完整模型与上次四个完整模型仍待离机核验，保留服务器原件。

<a name="price-consensus"></a>

## 已执行方案｜同一份记忆，能不能把峰谷放回正确价位

**12 月 15 日 · 本次代码与判据已封存，执行结果见[本轮复核](#consensus-review)。** [启动与模型](../../experiments/20261215_price_consensus_v1/README.md) · [何时算有效、何时停](../../experiments/20261215_price_consensus_v1/DECISION.md) · [推演与本机复算](../../experiments/20261215_price_consensus_v1/reports/20261215_cpu_readiness/review.md) · [上轮归档清单](archives/20261215-event-memory.json)。

上轮用完整记忆回放，在距今 65 到 256 根的一分钟行情里，约 96% 的峰谷能定位。再要求同一根的开高低收都足够准，合格的只剩约 11%。两次训练的收盘误差平方和约 96% 来自每 32 根的平均偏移。把真实分段收盘代入旧报价做算术试算，全窗四价平均绝对对数误差从约 14 降至约 4 基点。只改第 256 和 512 根则仍约 13 基点。试算用到了答案，正式模型推理看不到这些端点。

1. **历史价格究竟能读多准（F02）。** 固定上轮两个过程模型及各自的原价格网络。每次只读同一窗口的完整 32 行，保留原始回放作参照。新读法让大小 31 个历史区间各自估计价差，共同确定 16 个收盘修正，再在每段内连续还原 32 根。模型始终只用窗首开盘换算原价。
2. **局部记忆有没有额外用处（F05）。** 同步训练三组。第一组只用原模型还原的全部四价。第二组加读记忆，同时锁住原第 256、512 根收盘。第三组加读记忆并允许修正全部收盘。再用第三组同一套参数重锁两处评分。两种子各 6,144 步，三组同初值、同样本、独立优化器。每步合算四价、区间价差、两处收盘、变化和转折、平段变化五项误差。
3. **冻结状态能交付什么（F11）。** 两种子都须在一分钟全窗和中段把四价误差相对旧报价降低至少 10%，同位峰谷和四价共同合格的比例提高至少 5 个百分点，守住价位、峰谷精度、远近端和误报限制。额外记忆的作用与锁定两处的影响分别判。若仅报价校正有用，保留后处理结论。若额外读取没有稳定增益，结束同类读法，不继续加步。5 和 15 分钟另报。整窗单行、描述、检索和预测都不由这次回放验收。

**本轮由用户在 AutoDL 启动，开发评测已完成。** 原目录固定在 `38fbac7`，上轮标签为 `codex/babel-event-memory-20261215-0fe1ea31`。代码、实验记录与开发复核包已在本机封存。上轮四个模型完整包有服务器回执，离机备份尚待核对。新工作目录为 `/root/autodl-tmp/babel-price-consensus-v1`。每个新版本独立，禁止回写上轮目录。最终留出继续封存。

<a name="single-row-review"></a>

## 上轮结果｜单行能辨过程，局部行保留了大量分钟转折

**2026 年 12 月 15 日 · 四路开发结案。** [逐项结果、误差定位和资产](../../experiments/20261215_event_memory_v3/reports/20261215_development_0fe1ea31/review.md) · [执行核验](../../experiments/20261215_event_memory_v3/reports/20261215_development_0fe1ea31/audit.json) · [原判据](../../experiments/20261215_event_memory_v3/DECISION.md)。四路各 12,288 步。过程组保留为描述用途的研究候选，整套配方不晋级。停止训练，最终留出继续封存。

1. **整窗一行看得出大结构。** 一分钟行情用 512 根行回答整段问题，过程组两种子先后 88.11% / 88.01%，反复 76.83% / 77.38%，都胜过未训练初值、排序与固定算术对照。提问只涉及末 64 根时，整窗行的反复准确率降到 54% 左右，近期行约 76%。短问题需要对应时间范围。直接搜索与原四价参照接近。
2. **完整状态保留了局部变化。** 同一批 238 个一分钟窗口，过程组只用整窗行找回约 1.2% 至 1.3% 的真实同位峰谷。加入局部行后找回约 96%，报出的转折约 81% 至 82% 正确。再要求同根四价误差都在 5 基点内，只剩约 15% 的真实峰谷同时合格。完整 32 行与原始双精度四价等大。
3. **先后与反复两题提升，但价位保护未过。** 距今 65 至 256 根，过程组平均四价误差比排序组高约 12.7% / 8.3%，超出 5% 保护线，平段误报也超过 15%。分段价格整体偏移是主要误差来源。整窗行已确定第 256 与第 512 根收盘，后续局部行无法修正这两处。没有证据表明只需要扩大容量或延长训练。

上轮到此结案，原始判决不变。[旧方案与复核](#event-memory) · [新问题及备份进度](#price-consensus)。

<a name="same-window-review"></a>

## 上一版补评｜一次训练，把行情分类、换边次数和时间位置分开看

**2026 年 12 月 14 日 · [启动和恢复](../../experiments/20261214_event_memory_v2/README.md) · [原判据和补评](../../experiments/20261214_event_memory_v2/DECISION.md) · [本机核验报告](../../experiments/20261214_event_memory_v2/reports/20261214_cpu_readiness/review.md)**。本次版本只增加末步复核和打包。训练仍是同一架构、两种方法、两个种子。已重建 44 个品种的缓存，核对四路采样和样本，33 项测试通过。该版本的同题复核由 12 月 15 日的入口沿用。

- 近期 64 根行与整窗 512 根行都答最近 64 根的同一组问题。看近期、整窗、未训练初值与算术对照之间的差距。整窗自身的三道题与 32 行价格回放另计。
- 对反复题再问一共换了几次，并让模型只指出一个最可能的换边位置。用训练区内算术试算，简要统计的次数误差小于直接读四价，定位命中却较低。不能用分类正确替代数量和位置。
- 四路完成后自动在同一份开发复核包里增加同题表、配对区间和逐窗答案。补评不会改变原判决。没有新增训练、改步数或打开最终留出。

<a name="pre-gpu-review"></a>

## 开训判断｜值得比较两种训练方法，先看 CUDA 预检

**12 月 14 日 · [模型、训练与评测复核](../../experiments/20261214_event_memory_v1/reports/20261214_pre_gpu_review/review.md)**。当时的[训练方案](#event-memory)后来增加了单行价格训练。四路由用户启动，目前尚无真实成绩。模型每行表示一个独立区间，近期 64 根的成绩无法证明整窗行保留了这些内容。完整 32 行的回放能力另判。

- [训练地址复算](../../experiments/20261214_event_memory_v1/reports/20261214_pre_gpu_review/train-exposure.json)与发布版全长摘要一致。三周期各抽 65,536 个父窗，1、5、15 分钟每根已用栏平均出现 2.16、10.07、36.90 次。保持四路配对，分周期解释，不能将重复窗口视作独立历史。
- [换边真值复算](../../experiments/20261214_event_memory_v1/reports/20261214_pre_gpu_review/question-coverage.json)显示，最近 64 根训练样本的反复题有 8,901 个正例，其中 4,268 个超过三次。保留原二分类判决。对应补评已在[同题复核](#same-window-review)实现，不改变正式判断。

<a name="route-review"></a>

## 训练前决定｜结束合成压缩分支，回到真实行情上的复用

**12 月 14 日复核。** 真实方案发布后有 8 项合成研究结案，末三项沿用同一对合成编码器做分组、检索与换题检查。核对了权重来源和发布文件。合成研究发现了分组不稳定、检索选对却数错等问题，仍没有当前真实编码器的开发成绩。此前建议继续在八步组内移动反例，现撤回。那套四步边缘压缩只在合成模型里使用，查出或查不出更多碰撞都不会改变当前真实方案的选择。

**当时的待判问题。** 在真实月份的同周期行情里，直接学习行情过程，相比学习人工规定的相似排序，能否让冻结后的形态向量更容易读出先后、持续和反复？[真实对照与判据](../../experiments/20261214_event_memory_v2/DECISION.md)已发布，尚无运行回执。主判看一分钟最近 64 根，512 根整窗另报。优于简单方法、直接检索和整段还原各有自己的结论。整段回放用 32 行记忆和开盘锚，不能代替单行复用的证据。

按[防止小步绕圈的约定](BABEL_EXPERIMENT_WORKFLOW.md#analysis-principles)，下方历史记录中的研究建议均不自动排队。只在新证据能改变真实方案取舍时重开合成问题。当前不新增训练，原发布、预算和验收门槛不变。

<a name="conditional-result"></a>

## 最新合成验证｜两题都能找对，进出次数却可能少一半

**2026 年 12 月 14 日 · 冻结复用 F11、历史内容 F02、分组稳定 F03、读出训练 F01。** [一段行情换两道题](../../experiments/20261214_conditioned_events_v2/reports/primary_3bc29b65/comparison.svg) · [结案与根因分析](../../experiments/20261214_conditioned_events_v2/reports/primary_3bc29b65/review.md) · [事前判据](../../experiments/20261214_conditioned_events_v2/DECISION.md) · [同向量反例](../../experiments/20261214_conditioned_events_v2/reports/primary_3bc29b65/counterexample-replay.json)。本机合成收盘验证，2,048 组查询，两个编码器种子和各自初值冻结，只训练四个小读出网络。

1. **同一行可以按问题换排序。** 读出时只学习每根是否越过给定的线。持续、次数、前后分布由明确的时间运算得到。六题平均首位命中 64.18%，同一行直接解码 69.94%，初始编码器配同款读头 70.25%，同容量低频投影 70.36%。新读法未获晋升。
2. **排名正确也可能记错。** 逐根判断正确 96.96%，精确进入起点 F1 只有 0.33，门槛为 0.55。问最长时间和进入次数时，两题均命中的得分中，查询次数也正确的份额仅 12.12%。今后同时看排名、被问到的数值、发生位置。
3. **两处都有损失。** 同一行改用原解码，能重新碰到新读法完全漏掉的短段中的 30.15%。另构造两段仅边缘短暂来回不同的序列，进入两次和一次却写成完全相同的 192 个数。该例只定位到四步边缘片段。完整八步组内部的补验建议已撤回，见[当前决定](#route-review)。

<a name="disjoint-result"></a>

## 前次合成验证｜轮廓相近，行情过程未必相同

**2026 年 12 月 14 日 · 冻结复用 F11、历史内容 F02、时间地址 F03、记忆写入 F05。** [查询与候选示例](../../experiments/20261214_disjoint_retrieval_v1/reports/primary_20162ad3/comparison.svg) · [检索报告](../../experiments/20261214_disjoint_retrieval_v1/reports/primary_20162ad3/review.md) · [判据](../../experiments/20261214_disjoint_retrieval_v1/DECISION.md) · [分项结果](../../experiments/20261214_disjoint_retrieval_v1/reports/primary_20162ad3/review.json)。四份权重冻结，3,072 组不重叠合成行情八选一，没有更新模型或启动真实训练。

1. 以两种子平均首位命中率计，找八段方向相同的粗轮廓，解码后比较达到 76.95%，同容量低频投影也是 76.95%。原行直接求余弦为 35.50%，未训练原行为 60.60%。本次研究不能把轮廓能力归功于训练。
2. 给八个候选同一套涨跌数值但改变排列，要求高低点先后、最长同侧时间和穿越次数的类别全部相同。原行余弦命中 13.04%，解码后比较轮廓 20.36%，原始价格比较轮廓 20.41%，随机为 12.50%。明确给出三条规则后，从同一行解码再核对可达 53.70%。独立生成各候选的另一组题也未通过无提示检索门槛。
3. 保留可定位的历史记忆。单独看历史内容是否可读、距离是否适合当前问题、训练是否超过简单方法。停止把原行余弦当成通用检索标准。下一项值得检验的是同一份冻结状态能否根据问题改变排序并返回具体时间证据。未改变真实训练方案。

<a name="anchored-result"></a>

## 前次合成验证｜固定历史分组后，移一根时改判明显减少

**2026 年 12 月 14 日 · 滑动一致性 F03、记忆写入 F05、历史精度 F02、冻结复用 F11。** [图示](../../experiments/20261214_anchored_memory_v2/reports/primary_d6827b77/anchored.svg) · [诊断报告](../../experiments/20261214_anchored_memory_v2/reports/primary_d6827b77/review.md) · [预定判据](../../experiments/20261214_anchored_memory_v2/DECISION.md) · [分项结论](../../experiments/20261214_anchored_memory_v2/reports/primary_d6827b77/review.json) · [近期统计更正](../../experiments/20261214_anchored_memory_v1/reports/primary_b736d701/review.md)。四个模型冻结，合成收盘路径，未启动或改动真实训练。

1. **保留固定时间边界。** 每个窗口 511 个涨跌，中间为 63 个完整八元组，两端按 4、2、1 分解，含地址共 192 个数。波动分段变化时，主模型相邻窗口同一位置改判率由同预算随窗对照的 52.14% 降至 0.38%。原先 64 组的逐根峰谷 F1 为 48.91%，新法 48.83%。最近 8 个位置的改判率为 6.19%，此值取代首次版本误取单个中心的 0.12%。
2. **准确性和复用仍有限制。** 主场景与连续变波动场景通过稳定及内容保护。独立随机游走种子 43 的高低点先后判断下降 2.24 个百分点，超过 2 点容许值。三场景解开时间地址后的独立读取均保持，原行直接线性读出的保护均未通过。
3. **使用时需要稳定序号和明确地址。** 同一批价格错编一根，主场景约 52% 的位置改变判断。跨组时原行余弦会跳变。对齐共同历史后保持接近，仍需在没有时间重叠的历史片段上检验检索和复用。本项结案，未自动安排新训练。

<a name="residual-result"></a>

## 前次合成验证｜小转折找回更多，换一个窗口却容易改判

**2026 年 12 月 14 日 · 写入 F05、历史精度 F02、滑动一致性 F03、同一步训练 F01、冻结复用 F11。** [同一段历史的平移图](../../experiments/20261214_residual_allocation_v1/reports/primary_5f0e8b04/shift.svg) · [报告](../../experiments/20261214_residual_allocation_v1/reports/primary_5f0e8b04/review.md) · [判据](../../experiments/20261214_residual_allocation_v1/DECISION.md) · [分项结果](../../experiments/20261214_residual_allocation_v1/reports/primary_5f0e8b04/review.json)。本机四路合成训练完成，已独立恢复。沿用 192 维总容量，专门研究 512 根合成收盘的涨跌。未改变真实训练入口。

1. **找回了更多逐根细节。** 波动强弱分段变化时，配套解码下的逐根峰谷 F1，整窗低频参照 26.30%，普通联合编码均分 49.11%，分开写入走势与残差再动态分配 48.72%。新方案漏报减少、误报增多。主要优势出现在学习式局部编码解码上，尚不能归给动态分配。分开写入保护了部分大波段。
2. **当前写法不能满足滚动使用。** 动态分配组平均相邻改判率 51.26%。原九窗补充复核发现，相对首窗移动一至七根，约一半的共同位置改判，移动八根、分组对齐后降到 1.52%。同一行换独立线性读头，逐根 F1 仅 24.66%。专用解码和直接复用仍有明显差距。
3. **停止随窗首重分组的方案。** 分开写入、动态分配与超过同容量简单参照三项均未满足完整双种子判据。保留局部非线性读写参照。后续优先核查相邻窗口能否沿用同一时间分组，首尾不完整组与所有地址仍计入总预算。没有自动排入新训练。

<a name="frozen-address-result"></a>

## 冻结诊断｜逐根细节主要在哪里变得难读

**2026 年 12 月 14 日 · 历史精度 F02、记忆写入 F05、冻结复用 F11。** [图示](../../experiments/20261214_frozen_address_readout_v1/reports/primary_0b796746/readout.svg) · [报告](../../experiments/20261214_frozen_address_readout_v1/reports/primary_0b796746/review.md) · [事前判据](../../experiments/20261214_frozen_address_readout_v1/DECISION.md) · [分项数据](../../experiments/20261214_frozen_address_readout_v1/reports/primary_0b796746/review.json)。本机冻结上一轮 16 份合成模型，七处分别校准同容量线性读头，已全部独立恢复。下列分数取预先指定的四个主模型平均。没有改动真实训练。

1. **修正此前对查询平均的怀疑。** 对同一批 512 根合成路径分八段读取，峰谷按同一根、同方向核对，F1 兼顾漏报和误报。压缩前的局部特征为 89.90%，整窗投影后的 192 个系数已降到 27.12%。最终向量直接按地址读为 27.18%，走原查询为 26.16%。直接读少漏了一部分，也增加了更多误报。主要差距在局部信息写入单行时就已出现。证据范围为这套线性读取，不能判定剩余信息全部丢失。
2. **大波段好读并不等于学到了可复用的行情语义。** 用前后各 16 根的涨跌判断峰谷，直接读取达到 87.71%。事后用 191 个不经训练的低频系数做相同题得到 88.77%。按单根判断，两者也很接近。简单压缩仍须作为参照。
3. **处置。** 本次有界定位结束。保留逐根局部编码，停止对这条查询尾部和原基底的微调。若继续，优先研究在单行总容量内分别写入整体走势与局部残差，比较同容量算术参照，守住走势和顺序，同时减少峰谷漏报与误报。未自动安排新训练。

<a name="basis-result"></a>

## 前次合成验证｜收盘点位更接近，逐根涨跌却更不准

**2026 年 12 月 14 日 · 记忆写入 F05、滑窗一致性 F03、多任务 F01、冻结复用 F11。** [同一段行情的三种读法](../../experiments/20261214_learned_basis_v1/reports/primary_1269f0f0/same-window.svg) · [完整报告](../../experiments/20261214_learned_basis_v1/reports/primary_1269f0f0/review.md) · [事前判据](../../experiments/20261214_learned_basis_v1/DECISION.md) · [复算结果](../../experiments/20261214_learned_basis_v1/reports/primary_1269f0f0/review.json)。本机完成 16 路合成对照，全部从独立目录恢复。四路固定组逐值复现上轮结果。本配方收束，未开启真实行情训练。

1. **稳定、点位与转折分别验收。** 同时学习压缩的频率组合与通道方向，保持低改判率。与同种子同训练的固定组比，四次的收盘点位误差下降 5.81%–12.43%，逐根涨跌误差却增加 9.40%–49.93%。只学频率在基础训练中改善了逐根变化，换训练方式后没有稳定复现。
2. **从整窗查短段仍然是薄弱环节。** 同样的 64 根随机游走单独编码时，实际峰谷找回 81.8%–88.4%。从 512 根的单行状态查回来，沿用短段读头只找回 32.6%–41.8%。冻结同一查询结果，换专门校准的读头降低了涨跌误差，但只找回 22.1%–23.8%。事后谱核对显示查询响应集中，仍不能断言长窗向量已经丢失这些信息。
3. **新先后题偏易。** 固定组已超过 98%，无法再提高事前设定的 2 个百分点。这项缺乏判断改进的空间，旧难题也未见稳定提升。保留原门槛，独立的逐根误差已经足以决定本配方不放大。后续优先区分同一个状态里的信息能否绕过局部平均直接读出，题目须先在独立样本上核查难度。未追加训练。

<a name="sliding-result"></a>

## 滑窗合成验证｜逐根写入让同一段历史更稳定

**2026 年 12 月 14 日 · 滑动一致性 F03、有序记忆 F05、多任务 F01、冻结复用 F11。** [结果与取舍](../../experiments/20261214_sliding_memory_v1/reports/primary_fa37162d/review.md) · [事前判据](../../experiments/20261214_sliding_memory_v1/DECISION.md) · [复算数据](../../experiments/20261214_sliding_memory_v1/reports/primary_fa37162d/review.json)。12 路合成对照完成，全部独立恢复。保留逐根写入方向，本轮没有满足所有放大条件的配方。未启动或改动真实行情训练。

1. 每次用一行 192 维状态从 512 根中问同一段 64 根。基础对齐加四价回放时，逐根滑动写入与重叠展开让两个种子的平均改判率由 19.09%、22.50% 降至 1.83%、1.78%。三题平均二选一正确率为 85.32%、85.09%。种子 43 的先后判断比对应分组下降 2.86 点，超过预先允许的 2 点，不能宣布全面通过。
2. 按编码器梯度动态调整累计变动的权重，相对固定等权有益，未稳定超过不加两项价格关系的基础训练。控制任务保留，不能把调平梯度直接解释为学到更多结构。
3. 同一段前后读得稳定与逐根还原准确还要分开。冻结权重后换成无标记背景也看到稳定性改善，但仍是合成题。优先追查时间先后在哪一步受损，不自动加训或放宽标准。

<a name="cpu-interval-result"></a>

## 早期合成验证｜能找回子段，滑动一根后仍会读错内部走势

**2026 年 12 月 14 日 · F01、F05、F11。小型网络的四组双种子均已完成，联合配置未通过，按事前判据结案。** [验证结果](../../experiments/20261214_interval_mechanism_v1/reports/primary_06e0e71a/review.md) · [预先判据](../../experiments/20261214_interval_mechanism_v1/DECISION.md) · [结果分项](../../experiments/20261214_interval_mechanism_v1/reports/primary_06e0e71a/metrics.json)。本轮在 Mac 上只训练合成路径，不替代下方真实行情的已发布版本，不启动新 GPU 任务。

1. 仅从 512 根的 192 维状态查 64 根。联合组八选一定位至少 98.5%，无整体常数坍缩。分别核对相邻两窗，先后、持续、反复均未在两种子同时过线。独立短段过于容易，不能用其满分宣布已学到语义。
2. 加入净变化和累计变动，持续题相对对齐加四价回放下降 36.52 和 13.48 个百分点，其他题没有稳定增益。未见整体严重抵消，但净变化与方差项多次反向。两个价格关系等权时，累计变动的梯度范数中位比为净变化的 12.39 和 16.61 倍。
3. 事后保持同一段内容并移动地址，改判随八根分组的位置明显起伏。在 384 条没有固定脉冲的随机游走上也复现周期敏感性。优先隔离分组写入的影响，不能据此断定唯一原因。未改已冻结任务、权重或门槛。

<a name="interval-geometry"></a>

## 研究判断｜整窗、局部与相似检索各能证明什么

**2026 年 12 月 14 日 · 训练信号（F01）、有序记忆（F05）、冻结复用（F11）。** [推导、反例和训练建议](../../experiments/20261214_event_memory_v1/reports/20261214_interval_geometry_review/review.md) · [复算证据](../../experiments/20261214_event_memory_v1/reports/20261214_interval_geometry_review/evidence.json)。这次修正下方的子段提案。现有发布与判据不变，没有启动或追加训练。

- **记住路径。** 训练区内部按时间分开。在较晚的 10,644 个一分钟满窗中，优先拟合收盘价的 192 维线性压缩解释了 99.57% 的价位离差平方和，却只找回 14.87% 的同位峰谷。给相邻变化同等权重，召回升到 57.79%，含平腿的非转折误报也升至 49.36%。这是数学对照，不能当作神经网络成绩或任意模型的上限。
- **读取局部。** 子段对齐加方差约束容许模型只认一根重复影线。建议在研究方案中增加独立于教师的净变化和累计变动核对，覆盖局部每条相邻边与跨块连接。整窗行、局部行和完整回放各自评分。
- **检索与复用。** 同样的信息换一套可逆坐标，最近邻仍会变。即使使用真实净变化和累计变动，持续题检索仍接近随机。两种运算只提供记忆检查。优先用合成对照验证修正能否隔离无关线索，不能直接宣称已经形成通用语义。

<a name="low-prior-research"></a>

## 研究补充｜怎样让向量记住行情，又少规定几条形态规则

**2026 年 12 月 14 日 · 训练信号（F01）、有序记忆（F05）、冻结复用（F11）。** [研究备忘与可手算反例](../../experiments/20261214_event_memory_v1/reports/20261214_low_prior_audit/review.md) · [复算数据](../../experiments/20261214_event_memory_v1/reports/20261214_low_prior_audit/evidence.json)。已完成训练区算术，下面的发布版本、验收判据和运行状态保持不变。

把最近 64 根一分钟线的高低收直接存成 192 个数。同一批行情中，只允许加权求和，读出反复的平衡准确率为 57.93%。允许两两相乘后达到 70.26%，判断持续时间却退步。现有等宽人工特征在反复题仍有 74.61%。三项都是算术对照，没有神经网络成绩。今后要分清信息能否找回、能否低成本读出和能否迁移到新问题。

**值得研究的替代方法。** 用覆盖整窗的一行形态向量，给出起止位置，读出该段独立编码的形状、在整窗中的高度和振幅。滑窗后对准同一段真实历史，分别校验形状和坐标。完整记忆仍要保护四价、影线和峰谷。若打乱向量或改错位置仍能答对，先查捷径。若只是更强的读头有效，也不能据此宣布向量更好用。该提案尚未实现或排入 GPU 训练。

<a name="event-memory"></a>

## 本轮已执行方案｜单行记住行情过程和价格路径

**2026 年 12 月 15 日 · 已结束，见[开发结果](#single-row-review)。** [启动、恢复和模型细节](../../experiments/20261215_event_memory_v3/README.md) · [判据与停止条件](../../experiments/20261215_event_memory_v3/DECISION.md) · [反例与训练前审计](../../experiments/20261214_event_memory_v1/reports/20261214_release_audit/review.md)。前一版发现的[训练盲点](../../experiments/20261214_ordered_geometry_v1/reports/20261214_training_target_check/review.md)已经保留。各版本独立，不需要先运行旧版。

**原先遗漏了什么。** 第一次站住三根、第二次两根，和第一次两根、第二次三根，可以拥有相同的汇总四价、总时间和最长时间。上次的结构和远近目标可能完全相同。整份记忆的价格网络即使能画回区别，直接拿出来检索的那一行也未必还留着这条信息。

| 顺序 | 怎样做 | 当前证据与交付 |
|---|---|---|
| 1. 固定数据和编码器（F02、F05） | 同一真实月份、同周期 512 根，1、5、15 分钟独立组织。六维相对价格，局部卷积、八层序号注意力和有序统计。两组都输出 32 行，每行 192 个形态数和 64 个强度数，末四行各自覆盖 16、64、256、512 根 | 两个种子各自共用的全部模型参数初值、四路所有训练地址已核。额外的事件读头只在新组训练使用 |
| 2. 把发生过程写进单行（F01） | 旧组 rank 模仿人工排序。新组 event 用同一线性层从每行形态直接读取时间轨迹、首次触及、连续停留、再次进入、可连续守住的上下界、每一次停留的比例。真实路径和扣除整体方向的路径各问一遍 | 旧反例在最近 64 根行产生 188 个不同的监督答案。已有[真实开发成绩](#single-row-review) |
| 3. 三项同训与滑窗核对（F01、F03） | 两组同时接受原 104 项结构与三项强度监督、各自中间目标、单行与完整两路九层二分价格还原，两路价格损失各占一半。外层系数按共同主干梯度校准后为 0.35、0.35、0.30。新组同时比较本段的答案和同一题在批内的变化。只在分次停留比例上，要求相邻形态向量之差能读出答案变化 | 把时间格整体做差在位置平移时会读反。新组保留共同历史监督。两组各两个种子，每路从零训练 12,288 步，单卡串行，只判末步 |
| 4. 拿掉读头验能力（F11） | 单独拿最近 64 根和完整 512 根的一行，回答相对首开末收连线的偏离先后、持续和换边问题。另查不用新读头的余弦检索、单行与 32 行的回放、冻结后独立读取的收盘及同位峰谷 | 64 根的开发三题分别有 9,607、3,632、9,801 个可判窗口。与同初始化未训练向量、原排序训练及等宽算术对照。已完成，分开判定描述与价格 |

**哪些证据值得花 GPU。** 只用训练区真实答案做算术，192 数对照相对原 104 项事实，在 1、5 分钟反复识别各提高 13.87、11.47 个百分点。先后与持续没有一致增益。合成反例的专项目标能学，但未训练网络在部分题上也很强。固定四对合成行情联合更新后，价格损失仍高于旧组。因此新组要在两个种子中都能读出三项，至少两项同时胜过旧组和自身未训练初值，且保护原有检索、迁移、四价、影线及峰谷。超过简单方法、余弦检索可用、整段还原通过，分别判断。未过即收束该配方，禁止自动加训、改门槛或解封最终留出。

<a name="ordered-geometry"></a>

## 前次方案｜一个向量能否分清行情的先后过程

**2026 年 12 月 14 日 · 可用于比较有序汇总的开发对照。** [开训、恢复与架构图](../../experiments/20261214_ordered_geometry_v1/README.md) · [通过与停止条件](../../experiments/20261214_ordered_geometry_v1/DECISION.md) · [审查记录](../../experiments/20261214_ordered_geometry_v1/reports/20261214_release_audit/review.md)。这是该对照的执行入口。旧查询式模型和专家对照保持冻结，不需要先跑。真实权重和 CUDA 成绩待用户在 AutoDL 运行，最终留出继续封存。

**发布后的训练信号复核（F01、F05、F11）。** [反例和训练区算术](../../experiments/20261214_ordered_geometry_v1/reports/20261214_training_target_check/review.md)显示，把一次连续站稳移到另一次拉升，主问题答案改变，32 行的直接结构目标却完全相同。历史损失可以分辨，单行检索未必保留。训练区内 1,275 个查询，排序项规定的形态距离得分 57.28%，完整四价路径为 58.44%。这些是规则分数，模型成绩未知。当前对照可以检验加有序汇总的增益。单行事件定位与持续时间仍是训练目标的薄弱处。原协议不变。

**要验证什么（F05、F11）。** 一根 K 线用影线试探上沿，收盘退回中间。此后八根里，价格有没有连续三根收在上侧？下沿做同样判断。这是过去 64 根里已发生的结构，外侧按整段对数高低范围的上、下三分之一定义。让向量找相似历史，再给少量标注看它能否答出这道未教过的组合题。逐根还原另验。一个问题通过，只支持对应的用途。

| 按实际执行顺序 | 已做的工作与交付 | 哪一步还缺证据 |
|---|---|---|
| 1. 确定数据和题目 | 一条样本固定一个真实月份合约和一个周期。1、5、15 分钟分别组成 512 根，60 分钟无合格满窗。核验一分钟训练库 4,285 个试探窗口、开发 1,412 个，开发两类各覆盖 27 个时间块 | 题目有筛选条件，不能代表所有交易时段 |
| 2. 固定编码方式和比较对象 | 每段重算六维价格特征。局部卷积加八层旋转位置注意力，普通组用注意力和均值汇总，有序组额外记录三个关键事件能否按顺序出现。各 1,066 万参数，相同种子所有初值一致 | 有序汇总可能只抓到一次极值。冻结后只反转汇总中打分的次序，另查反复和持续 |
| 3. 合并任务与检查梯度 | 本地合成测试已验证三项目标可一起优化。固定四路所有父窗的抽取轨迹，预检测共享主干的梯度、实际显存和恢复 | 用户在 96G 单卡启动。两组各用 42、43 两个种子，从零各 12,288 步。每 256 步保存，只判末步 |
| 4. 验独立向量与整段记忆 | 冻结后新进程读单行，检索用形态余弦距离，对照直接比较完整四价。迁移用 1,024 个标签的线性读出，对照 104 个几何事实。整段回放独立检查四价、影线、峰谷 | 完成后先复核开发包和每路恢复回执。未独立确认前不声称通用，完整权重另作离机备份 |

**模型每次收盘输出什么（F02）。** 单根输入为本段内的相对开、高、低、收，开盘与前收的差和前收有效位。已完成区间用栏序定位。休市时长用于数据资格，实际价格跳空保留。无周期编号、品种、量仓及未来标签。树上 512 根全段、两个半段、四个四分段、八个 64 根段、十六个 32 根段，另加末尾 16 根，共 32 行。每行 192 个形态坐标和 64 个强度坐标。最后四行可各自代表最近 16、64、256、512 根。独立检索只取对应行。完整状态是 16 KiB，另带首开锚换算实价。存下整份状态与原始双精度四价等大，价值要在向量复用上证明。

**一步怎样训练（F01、F03）。** 每步取 16 个连续 513 根的父窗口，分别读前后两个 512 根。结构项让每行直接读出分段走势、影线、反复和停留。排序项让同周期同尺度、几何事实更接近的行情排得更近。还原项从预测的父段逐层拆出左右两段，同时约束相邻满窗共有的实体、影线和收盘变化。按两组共享的初始主干梯度尺度校准后，三个系数为 0.35、0.35、0.30。差值与遮挡做滑窗变化和局部压平诊断，不能据此声称能单独解码增量或补全。去掉专家路由、真实间隔和复杂问答网络，是为了把先后汇总的增益单独测清。

**怎样决定是否保留（F11）。** 新题在同方向、净变化与活跃度相近的更早异品种候选里，比较同类能否排在异类前。两个种子各比四价路径高至少 5 个百分点，比普通组再高至少 2 点，配对区间下界都须大于零。另有错配、线性迁移、换边次数、价格、影线和峰谷保护。历史主档为一分钟距今 65 至 256 根。若通过检索却画不准，只报告检索。未通过则结束本轮，不临时改问题、改步数或自动加训。具体阈值见判据卡。

<a name="geometry-and-order"></a>

## 研究推演｜同样的四价，过程有没有被记住

**2026 年 12 月 14 日，训练区算术复核。** [完整推演与反例](../../experiments/20261214_queryable_memory_v1/reports/20261214_geometry_and_order/review.md) · [各周期计数和配对结果](../../experiments/20261214_queryable_memory_v1/reports/20261214_geometry_and_order/arithmetic.json)。下方已发布的 Dense 与 MoE 实验保持原样。此处记录新证据、解释范围及候选设计，未启动新训练。

**修正验收解释（F11）。** 旧回试题先筛出了突破和回试都已发生且结果明确的样本。在此条件下只用参考段最高、最低与末收，就能答对一分钟训练区全部 6,454 例。该题可以测给定资格后的区间位置，无法单独证明模型记住了突破和回试。原定评分规则不改。今后研究过程理解，先查答案是否能从汇总四价、末收、振幅或题目筛选条件直接求出。

**更有价值的差异（F02、F05）。** 一分钟训练区配出 1,155 对同合约、16 根汇总四价完全相同而高低点顺序相反的行情。同样条件在 256 根没有配到。看 256 根的全段高低先后，四根粗栏又能确定 90.69% 可判例。长窗必须额外检验放大后才看得到的内部路径。在新的折返诊断中，同时匹配区块序号、开收位置关系和活动程度，剩 675 个查询。比较完整四价路径的平衡同类排序率为 49.76%，事后设计的有序摆动量为 56.99%，打散顺序后为 49.83%。该题已用于设计，不能继续充当独立新题。

**首选假设（F01、F03、F05）。** 以完整开高低收的可逆二分定义细节，用同一编码器生成各区间的有序证据。只对同一组固定分数施加可组合性，独立缩放后不能凭两个形态向量复原中间的跳空。真实时间负责数据资格，候选形态分支只用栏序，保留价格跳空。结构、几何排序、价格还原仍需同一步训练。先比较相同骨干下的有序汇总与普通学习式汇总。持续与反复次数、峰谷、影线和单行复用都要核对。推演时尚未锁定训练预算与通过线。现已形成上方独立实验。

<a name="queryable-memory"></a>

## 历史技术设计｜怎样让 K 线向量脱离问答网络独立使用

**2026 年 12 月 14 日 · 已发布原协议。回试题的解释范围见上方复核。** [K 线行情记忆与语义向量技术报告](K线行情记忆与语义向量技术报告_时间对齐与专家对照.pdf) · [可编辑版](K线行情记忆与语义向量技术报告_时间对齐与专家对照.docx)。[单卡启动和恢复](../../experiments/20261214_queryable_memory_v1/README.md) · [判据与停止条件](../../experiments/20261214_queryable_memory_v1/DECISION.md) · [发布审查](../../experiments/20261214_queryable_memory_v1/reports/20261214_release_audit/review.md)。取代 12 月 12 日的 3 KiB 提案与 12 月 14 日早期对照建议。既有实验的结果与待核回执不变。

**本次要回答的问题。** 拿掉问答网络后，能否只用一行向量找到走势相似的历史，并迁移到训练没教过的行情结构？完整状态还能还原多远的价格与转折？在同一训练方式下，两层动态专家是否值得保留？

| 顺序 | 当前进度 | 交付和判断 |
|---|---|---|
| 1. 核实行情与题目 | 已按 44 品种固定清单复核 | 1、5、15 分钟各自构造满窗。36 组训练配对各有 3,608 至 4,096 个三元组。1 分钟回试题在训练区和开发区各有 6,454 和 2,401 个可判窗口 |
| 2. 固定代码和预算 | 已实现并完成本地合成检查 | 两个种子各比较 Dense 与 MoE。共享初值、24,576 步地址、微批逻辑和评价口径已固定。没有读取旧模型权重 |
| 3. 真机预检和执行 | 待用户启动 | 在 96G 单卡核对显存、每步用时、专家负载、梯度、断点恢复。四路从零串行，失败保留现场，不减任务与步数 |
| 4. 分用途验收 | 等待四路末步开发包 | 检索、冻结迁移、价格与转折独立判断。没有额外收益就不增加专家依赖。旧开发窗口不能改名为独立留出，盲评和离机备份另核 |

**应用先确定读取范围（F02、F05）。** 每个合格时刻取同合约、同周期最近 512 根。完整记忆 32 × 256，前 28 行保存细节，后四行独立表示最近 16、64、256、512 根。整窗语义向量直接取第 32 行。每个尺度重新构造本段起点，共用编码参数，禁止跨尺度混读。只截取全窗最后 64 个隐藏行仍会带入更早行情。替换前 448 根可检验范围是否隔离。

| 要做什么 | 最小读取方式 | 不可省略的核对 |
|---|---|---|
| 找走势相似的历史 | 取所需行前 192 维做余弦距离。后 64 维另查波动强度。每行半精度 512 字节 | 同版本同周期同尺度，用更早、异品种、来源不重叠的候选，不接问答网络 |
| 检验新用途 | 冻结后取指定尺度的 256 维，另训练少量标签的线性读头 | 与简单统计、分段摘要、原路径、固定四价编码、随机特征等配对比较 |
| 回放历史 | 完整 16 KiB 状态、价格读头与外部首开锚，按时刻另存地址 | 四价、影线和峰谷分距离核验。完整状态大于原始单精度四价 8 KiB，不主张存储优势 |

**怎样训练（F01、F03）。** 结构读取、跨窗排序、历史保真每步合并一次更新，校准后固定系数为 0.40、0.35、0.25。四尺度直接线性读出 92 个结构值，排序直接作用于交付坐标。数值、位置和跨段一致性问题另走受限读头。相邻满窗共同历史仍有一致性监督，完整状态相减与遮挡保留作诊断。结构题、查询器和价格读头都不能成为在线检索依赖。

**这次新增的证据（F11）。** 复用已核验的开发包 `08a0d9c5`，只做算术，不运行权重。在 225 个一分钟查询、25 个时间块上，最近 37 根先见最高还是最低收盘，单看首尾净方向即可取得 88.21% 平衡准确率。按 37 根净变化找十个邻居投票为 85.44%，按真实 64 根走势为 85.39%。前者减后者的描述性配对区间约为 −3.9 至 +3.7 个百分点。仅匹配净方向、要求先后相反且每段只用一次，最多 23 对。样本和问题均来自旧开发集，不能作新方案成绩。

**网络怎样区分交易距离与休市时间（F02、F05）。** 单根六维输入先到 256 维，六层因果卷积后进入 12 层宽度 512 的主干。每层 8 头按交易顺序旋转查询与键，后 4 头再学习实际额外间隔的权重。28 个记忆查询和 512 个价格查询按同一套地址读写。完整状态由四轮写入产生。价格端联合估计价位和涨跌，解带差分约束的最小二乘方程后构造合法四价。

**两组唯一的结构差异。** Dense 用 1,536 宽前馈。MoE 只在第 6、10 层使用 1,024 宽共享通道与四选二的 256 宽专家。两组每个位置激活的前馈宽度相同，总参数分别为 58,671,387 和 60,248,347。专家入选偏置按整批负载于更新后调整，推理冻结。该对照估计专家方案的整体收益，不能单独归因路由、容量或共同时间设计。这次不额外启动只训价格的对照。

**开发判断（F11）。** 冻结编码器后，只读最近 256 根对应的一行。用训练未直接教过的突破回试题，分别评估前十邻居投票和 1,024 个标签的线性读出。两种子分别比训练区预选基线提升至少 5 个平衡准确率百分点，配对区间下界为正才通过相应用途。MoE 的直接检索还须各比同种子 Dense 提升至少 2 点且区间下界为正，同时保护迁移和主档历史。历史主档为一分钟距今 65 至 256 根。具体误差、峰谷、影线和支持标准见判据卡。支持不足不放宽门槛，独立留出不自动打开。

<a name="structure-proposal"></a>

## 12 月 12 日结构表征提案留档

本节保留早期方案的大小、对照和依据。最新接口以[当前技术设计](#queryable-memory)为准。

**2026 年 12 月 12 日 · 技术设计，未实现、未排队。** 任务数量由要交付的能力决定。建议同一步训练结构读取、跨行情检索和价格保真（F01）。设计详见 [K 线结构表征学习技术报告](K线结构表征学习技术报告.pdf) 和 [可编辑版](K线结构表征学习技术报告.docx)。原实验照原协议结案，本文不修改既有结果、权重或训练代码。

- **数据和状态（F02、F05）。** 真实月份行情，单窗同合约同周期 512 根。实体、两侧影长、开盘跳幅、前收有效位和额外间隔构成六维输入。局部因果卷积、重叠波段读取与全局注意力分别写入逐根 512 × 2、波段 64 × 4 和结构 4 × (48 + 16)。拼成 1,536 个半精度数，共 3,072 字节。价格锚和元数据另算。
- **直接学习用途（F01）。** 最近 16、64、256、512 根内按整段、二分、四分读取涨跌量和顺序。对互不重叠的真实历史，分别训练形态和强度排序，加入匹配一种属性只考另一种的样本。用单状态读回完整四价，另让结构部分直接读出粗走势。三项按训练区初始尺度归一，建议初始份额依次为 40%、35%、25%。同一步一次更新。
- **差值和遮挡（F03）。** 保留相邻满窗及共同历史核对。完整状态差值和遮挡改作冻结诊断。进出一根会改变内部顺序关系，向量做差无法天然隔离新栏。同窗补全也无法规定不同历史怎样排序。代价是缺少这两种专用梯度，如实际用途暴露增量解释或缺失鲁棒性短板再评估。
- **两项能力分开验（F11）。** 冻结编码器、关闭价格解码器，用未参与训练和选对的区间突破回试题、跨品种检索和盲评检验复用。直接与手工分段摘要、原始路径和简单模型比较。逐根历史另按距今位置、四价、影线与峰谷核对。先查训练区事件及匹配样本覆盖、简单规则能否猜中，支持不足时不作结论。预测保持为条件下游用途。

### 已完成实验的使用约定

1. **按收盘时刻滚动。** 本轮第 512 根收盘时，取第 1–512 根生成一个向量。第 513 根收盘时，取第 2–513 根生成新的向量。每个合格时刻都有自己的完整窗口。一次计算中第 200 个位置只看到了前 200 根，不能用它代替以该时刻结束的完整窗口。
2. **把行情内容和报价依据分开。** 已完成实验每个向量有 768 个数。读取历史时，解码器只拿这一个向量恢复 512 根的相对变化，不能回看原行情或编码器中间结果。换回实际报价时另用窗首开盘价做锚。合约、周期、时间范围与价格锚随记录保留，便于追溯。
3. **同一套模型读不同周期。** 1 分钟原始行情可各自合成 5、15 分钟样本。不同样本可以同批训练，单个窗口始终是同合约、同周期，按该周期还原。正常休市保留间隔，换月、真实缺失和无效栏切断窗口。周期编号、品种、量仓和技术指标不作为本轮网络输入。量仓的独立价值仍待验证。

### 已完成实验的承诺与通用研究原则

- **训练和验收分开。** 已完成的四任务实验用已发生的行情自身提供监督。完整重建、相邻满窗向量做差、同窗相似度、遮挡补全必须每次共同更新。只用完整输入的单个向量还原 K 线验收。相似度训练约束同窗的完整与遮挡视图，时间相近本身不能证明语义相似。
- **研究问题和实现分开。** 四任务怎样共同学习（F01）、状态能记多远多细（F02）、有限容量怎样保留细节（F05）、哪些能力可交付（F11）是本轮问题。窗口长度、维数、网络深度和损失权重是本轮已锁定的选择。让每个内部位置都重建自己的前缀仍是候选思路。改变结构需讲清张量怎样传递信息、数学假设和可验证的收益。删减任务、改变输入或改动评价前，先说明依据、代价和验证方法，确认后另记版本。
- **每个问题都要能结案（N07–N09）。** 提前写清机制、对照、预算和停止条件。审查从原始数据到最终评分的实现，按同一批样本给出图、数字和反例。区分代码跑通、能力达标与权重能恢复。独立保存代码、记录、断点和完整包。复盘先讲结论、证据和对下一步的影响，缺少能区分原因的新证据时不反复微调同一分支。

[旧四任务进度](#current-stages) · [数据](#current-data) · [架构](#current-encoder) · [四任务](#current-training) · [验收](#current-acceptance) · [实验与回复原则](BABEL_EXPERIMENT_WORKFLOW.md#reply-principles)

<a name="single-period-sequence"></a>

## 已完成实验｜四项任务共同学习一个 K 线向量

**2026 年 12 月 12 日。两个种子均完成 24,576 步。主评测未通过，停止本配方。** 同一合约、同一周期过去512根，压成一个768维状态；最终只用完整输入的K线还原判断记忆能力。[原方案与代码](../../experiments/20261212_four_task_embedding_v2/README.md) · [判定规则](../../experiments/20261212_four_task_embedding_v2/DECISION.md)

前一轮只保留三个重建损失，没有完整实现用户要求的跨状态与遮挡任务。这个收窄没有充分交代，不能用“多项重建损失”代替原要求。该实验按当时要求实现四项同一步训练，代码和资产独立保存，不改变旧实验的事实或冻结源码。

<a name="current-stages"></a>

| 顺序 | 当前状态 | 交付与决定 |
|---|---|---|
| 1. 数据资格与状态定义 | 固定数据资格可复用 | 同合约同周期512根，正常休市保留，换月/无效/缺失切断 |
| 2. 上一轮局部/直接解码矩阵 | 用户已安全停止 | local-42第11008步SHA已由用户命令核验并保留，GPU已退出；矩阵未完成，不做胜负结论 |
| 3. 四任务同一步实现 | 代码及本地范围审计完成 | 两个种子最初均从零训练，每一步四项必需。断机后只恢复本次四任务训练自己的断点 |
| 4. CUDA执行 | 两次训练均完成 | 核验 42 的末步和 43 的续跑来源、两种子末步回执与每种子 96 份梯度抽查 |
| 5. 能力与资产交付 | 完整历史未达标 | 仅末根影线入围。1 和 5 分钟的确认结果、两个完整包的离机回执待核 |
| 6. 当前描述与复用 | 已探索开发集近邻 | 直接比较向量难辨高低先后。固定原模型读出走势后有更多可用信息。技术形态与跨期迁移待独立验证 |
| 7. 未来概率预测 | 条件后续 | 引入当时可用的外部信息后另行立项，不自动入队 |

[旧任务停止回报](../../experiments/20261211_local_price_reconstruction_v1/reports/20261211_user_stop_11008/execution.json)。旧断点仍在AutoDL，尚无本机完整权重回执；历史失败、未完成对照和冻结诊断保留，均不是本轮前置。

<a name="current-data"></a>

**数据。** 唯一来源tqdata_2015，使用真实月份合约OHLC和官方映射。1分钟合成5/15分钟，不跨停盘拼bar。一个窗口只含一个周期，原生周期还原原生周期。1/5/15分钟混在同一步；60分钟无合格满窗。量仓、品种及周期编号不入网络；周期仅用于制备、训练期损失尺度与分组评价。

每根输入7项：四个asinh局部价格比例（实体、上下影、开盘跳幅），窗内前收有效位、休市时长、新增隐藏标志。完整视图隐藏标志恒0；首根没有窗外前收信息。输入隐藏本根OHLC时，下一根依赖该收盘的跳幅也隐藏；保留实际位置和公开时间。

<a name="current-encoder"></a>

**架构。** 共享编码器价格4→256→256，拼回7项，263→1024；16层因果注意力与RoPE，最后位置1024→768。完整解码器768→512×16→512×768，16层双向注意力，每层以完整z做有界FiLM，输出局部对数比例再累计成512根OHLC。总参数346,532,492。窗首价格锚仅用于换回原价，网络不读取；没有历史token跳接。

```mermaid
flowchart TD
 A["16段连续513根 → A/B完整与遮挡视图"] --> E["共享编码器：共64个768维状态"]
 E --> R["完整状态→共享解码器→完整重建R"]
 E --> M["遮挡状态→同一解码器→隐藏内容M"]
 E --> D["完整zB-zA→进入/退出字段Δ"]
 E --> S["同窗完整/遮挡→共享投影→相似度S"]
 R --> L["四项梯度合并，一次AdamW更新"]
 M --> L
 D --> L
 S --> L
```

差值头只读取完整768维之差，回归进入bar四个连续字段和退出bar三个形态字段。不是假定差值天然等于新bar；用真实标签训练和验证。相似度头768→512→128，只用于训练/诊断；不预定原embedding每一维存什么，也不保证原始余弦距离已有可用语义。

<a name="current-training"></a>

**四项同一步。** 每步16个513根母窗口，A=1…512、B=2…513，各自再遮挡64根，得到32个完整和32个遮挡状态。四项如下：

| 必需任务 | 范围与预算 |
|---|---|
| R 完整重建 | 512根形态、路径、涨跌转折，内部0.50/0.25/0.25 |
| Δ 差值 | 第513根实体/上下影/跳幅、第1根实体/上下影；两端各半，不要求退出根的窗外跳幅 |
| S 相似度 | 同一窗口完整/遮挡投影适度接近，并约束方差与协方差；A/B分别按16母窗口计算后平均 |
| M 遮挡 | 仅隐藏字段和受影响相邻边，局部/边各半；不把可见位置的完整重建再计算一遍 |

外部基础份额R/Δ/S/M=0.60/0.15/0.10/0.15。训练期一次梯度校准，乘子0.5–2，保证R≥0.50、每项辅助≥0.05，总和1。两个种子共同固定权重；无轮换、无warmup期间关闭任务、无任务静默置零。重复监督是有明确预算的联合约束，不能说同一个市场事实只被监督一次。

遮挡按步数、地址和视图身份确定，固定12.5%，最长8根连续片段。隐藏内容不一定能唯一推断，不能把遮挡误差直接解释为完整历史没记住。相似度采用VICReg型一致性/方差/协方差，不要求时间越远越不相似，不把其他行情一律当负例。[VICReg](https://arxiv.org/abs/2105.04906) · [遮挡重建研究](https://arxiv.org/abs/2111.06377)。这些是方法依据，不证明本项目有效。

**完整批次和显存。** 相似度统计必须使用全部16母窗口。实现缓存分微批计算的状态值，再计算四项状态梯度，然后用相同参数重算编码器回传。缓存与重算状态必须相同，无dropout/批次归一化；模型只在所有任务完成后更新。合成检查以直接计算图核对梯度，CUDA还须通过实测预检。每256步记录四项全参数梯度及实际AdamW更新方向，分编码器、解码器、辅助头。

**训练进度与预算。** 96G 单卡，原预检和四窗拟合已通过，两个从零种子各 24,576 步，微批 16。实际四项权重依次为 50%、22.5%、5%、22.5%。用户回报种子 42 已保存到末步，43 在日志第 13,024 步断机，磁盘断点为 12,800。原时钟剩余 5.40 小时时触发预计耗时检查。用户已取消时间限制，续跑只补齐原计划，原检查点、日志和完整包保留。

<a name="current-acceptance"></a>

**最后仍只用完整行情还原验收。** 按1/5/15分钟和距今0、1–16、17–64、65–256、257–511根分别评价，主档为1分钟65–256根，两个种子共同通过价位与峰谷。全可判距离档过线才能说整窗对应能力。

| 能力 | 保持的门槛 |
|---|---|
| 价位 | OHLC各MAE≤15基点，合计比平线、768数DCT、错配状态各低≥5%，市场块配对收益95%下界>0 |
| 影线 | 两侧MAE各≤3基点，保护零影/典型影线，优于DCT与错配 |
| 转折 | 峰谷各≥64个，召回≥50%、精确率≥55%，平段/单边误报≤15%，通过DCT/错配保护 |

开发集固定共同配对窗1/5/15分钟为238/95/45，市场块27/25/8；最终15分钟只有2块不能确认。最终只打开双种子共同入围的1/5分钟能力格，一次确认。辅助任务训练/开发诊断独立记录，不参加晋升；没有去任务消融，不能声称某个辅助任务单独有效。旧对照未完成，不能用其部分checkpoint作为同预算正式对照。

<a name="current-evidence"></a>

**这次能读出大走势，直接比较向量却很难辨认波段顺序。** [结果、口径与复算记录](../../experiments/20261212_four_task_embedding_v2/reports/20261212_development_08a0d9c5/review.md)使用两次训练共同的一分钟开发行情。238 个窗口的整窗对数收盘相关中位数为 0.943 / 0.948。逐根绝对对数涨跌之和的保留比例中位数仅 13.1% / 12.9%。距末端 65–256 根的 16,416 个真实峰谷，两种子均未报出转折。最近 1–16 根分别命中 169 / 1,350 和 191 / 1,350。只认可实际可见的能力范围。

**探索性检索。** 225 次查询只使用严格更早、异品种、同周期的历史。用前十邻居投票判断最近 37 根先见高还是先见低。原向量余弦的平衡准确率为 51.7% / 52.2%，比较同一状态解出的最近 64 根为 62.3% / 65.1%，比较真实最近 64 根为 85.4%。换读法与范围影响结果。这个诊断不参与本轮选模，不证明独立迁移。原始相似度训练只约束同窗视图，不能把同窗一致性等同于跨行情的结构相似。

<a name="current-next"></a>

**接下来。** 本配方不再加训。新的[行情记忆与语义向量设计](#queryable-memory)按用途确定训练目标。已核对配对和未教事件覆盖，正式训练等待用户在 AutoDL 启动。

**交付核对。** 服务器目录为 `/root/autodl-tmp/babel-four-task-embedding-resume`。开发包已复核。独立确认只涉及 1 / 5 分钟末根影线。尚未收到 `download/final-review.tar.gz` 及对应 JSON，不能推断最终留出仍封存。两个完整权重包的回执记录服务器已干净恢复，离机核验待完成。[续跑来源](../../experiments/20261212_four_task_embedding_v2/reports/20261212_resume_seed43_12960/execution.json) · [原代码审计](../../experiments/20261211_four_task_embedding_v1/reports/20261211_release_audit/review.md) · [续跑审计](../../experiments/20261212_four_task_embedding_v2/reports/20261212_resume/review.md)

<a name="representation-design"></a>

## 早期设计留档｜一个状态怎样同时保存行情、描述当下

**早期候选，现行建议见[当前技术设计](#queryable-memory)。** 保留下面的行情复算、数学推导和当时的四任务设想供查证。已执行的四任务实验按[原决策卡](../../experiments/20261212_four_task_embedding_v2/DECISION.md)和[开发复核](#current-evidence)独立结案。

本设计覆盖四任务共同训练（F01）、记忆距离与精度（F02）、相邻窗口变化（F03）、多尺度写入（F05）和冻结复用（F11）。F03 仍在 F01 内部，不单开一轮。

**建议保留单状态和四任务，改造信息写入、价格读取和复用验证。** 给定任一合格收盘时刻，输出一个可以脱离原窗口独立保存的向量。用它按位置还原过去，用它描述当前，再看它能否回答训练时没教过的问题。三个用途共用同一份编码器权重。建议并行考察完整 K 线记忆和冻结后的描述与检索，各自独立验收。任何预测都留在这个范围之外。

[三个反例](#rep-evidence) · [复原与语义](#rep-semantics) · [数据与状态](#rep-data) · [写入架构](#rep-write) · [价格解码](#rep-read) · [四任务](#rep-loss) · [验收与归因](#rep-check) · [实施与停止](#rep-stop)

<a name="rep-evidence"></a>

### 1. 先用三个反例检查设计

使用[旧 96G 开发复核](../../experiments/20261208_price_autoencoder_96g_v1/reports/20261210_development_8232febd/review.md)的原始价格。外包、内包、成员哈希和原发布身份已查，两种子同一真值只数一次。只做价格与统计运算。旧开发集已反复使用，以下是事后诊断，不能替代独立确认。主表取 1 分钟回看 65–256 根，238 个窗、27 个市场时间块、45,696 根。

| 同一段已知历史的保存方法 | 每窗有效载荷 | 四价平均误差，基点 | 当根四价均在 5 基点内 | 同位置同方向峰谷命中 / 16,416 | 漏掉长影 / 24,832 |
|---|---:|---:|---:|---:|---:|
| 原有分块余弦压缩 DCT | 3,072 字节 | 2.5541 | 73.06% | 1,975 | 1,826 |
| 只存相对收盘，开盘取前收、双影填零 | 2,048 字节 | 1.1081 | 78.74% | 16,416 | 24,832 |
| 每根 5 字节的固定价格编码 | 2,560 字节 | 0.0367 | 45,694 / 45,696 | 16,414 | 0 |

**第一，收盘转折可以全部正确，影线同时全部丢失。** 这个范围里 45,342 根开盘与前收相等，约占 99.23%。第二行靠这个特点就能得到漂亮的平均误差。它只在 13,242 个真实峰谷上同时做到四价达标和峰谷命中。峰谷统计取相邻三根收盘，长影统计按上下两侧分别计数，长影 ≥3 基点、还原 <1.5 基点算漏。完整验收需要保留原有各分项，还要看它们在同一根上是否同时成立。

**第二，极好的还原精度可以来自简单的报价存储。** 第三行直接读原价格作量化，完全没有学过行情。它的意义在于给存储成本定价。它不能当作模型成绩，也不能把整数代码拼进神经状态交差。相同字节数无法保证相同的连续函数表达能力、检索价值或计算开销。现有向量的 3,072 字节本身不足以解释曾经画平的现象。

**第三，向量的距离取决于用什么坐标表达。** 同一批 238 个一分钟窗口内，分别取第 1–511 根与第 2–512 根，按各自首收归零的对数收盘序列直接对位，余弦中位数为 0.9949。换成两个窗口的逐根对数涨跌，直接对位只有 −0.0732。按真实时间对齐后，共同的 509 个涨跌完全相同。这是两段各 511 根的原价算例，和正式训练两段各 512 根时共有 510 个涨跌分开。不能用相邻窗口余弦大作为学会行情的证明。

<details>
<summary>复算定义、精度边界和多周期结果</summary>

旧包 SHA-256 为 `8232febd66d3cf22b3ca9a3c1025d82fb0322a5aafab34d13ef9fbd89ff3e5a5`。按[原核验程序](../../experiments/20261208_price_autoencoder_96g_v1/reports/20261210_development_8232febd/verify.py)检查包身份。开发价格数组使用 whole_block 为真的行，先在整个原生窗上求转折，再取零起始索引 255–446。每个方法共用另存的窗首开盘价，字节数均不计同样的元数据。收盘对照保留 512 个 FP32 的 $\ln(C_i/O_1)$，第一根开盘用锚。

固定编码在对数基点上把相对窗首开盘的收盘乘 8 按最近整数取整（正好一半时取偶），存有符号 16 位。开盘相对前收的跳幅（首根零）、最高相对实体顶部、实体底部相对最低的对数距离各占 1 字节。量化为 $\operatorname{sign}(x)\operatorname{round}(n\log(1+|x|)/\log4096)$，跳幅 $n=127$，两影 $n=255$，绝对值超 4095 截断。解码时用指数逆变换，开盘从上一根解出的收盘乘跳幅还原，收盘逐根以同一个锚换算。越界单报，本批三个周期都没有越界。按 16+8+8+8 位实际逐根打包再读回，复核 1 分钟主档与向量化算术一致。

| 周期 | 同块配对窗 / 品种 / 时间块 | DCT 四价误差 | 只存收盘四价误差 | 固定 5 字节四价误差 | 固定编码命中峰谷 / 真值 |
|---|---:|---:|---:|---:|---:|
| 1 分钟 | 238 / 39 / 27 | 2.5541 | 1.1081 | 0.0367 | 16,414 / 16,416 |
| 5 分钟 | 95 / 31 / 25 | 4.9215 | 2.5830 | 0.0495 | 7,604 / 7,604 |
| 15 分钟 | 45 / 16 / 8 | 9.2023 | 5.0033 | 0.0728 | 4,017 / 4,017 |

这里沿用原评分公式，FP64 报价与前收乘指数阈值严格比较。量化后恰落在 0.5 对数基点边界的涨跌容易受浮点舍入影响。1 分钟主档含两侧边共有 146 条恰好在边界，FP64 计报 16,431 个峰谷，整数域严格比较计报 16,413 个、命中 16,413 个。不要把这几个临界点解释为模型差异。全窗计数、支持数和精度复核见[机器记录](BABEL_ROADMAP.json)的 representation_design。

</details>

<a name="rep-semantics"></a>

### 评审补充｜能复原价格，离识别行情还有多远

**建议并行检查历史记忆（F02）和冻结后的复用（F11）。** 本轮仍按原判据结案。下一版设计应当允许在重建有缺陷时也检验描述能力，避免因图画得平就错过有用的状态。第 7 节的价格对照只回答如何改善保真，不能据此选出更通用的 embedding。

**两个可复核的反例。** 沿用[旧开发行情与固定编码](#rep-evidence)，这一节按整个窗口出题，每窗只算一次。只读取每根 5 字节中的 2 字节收盘记录，另用共同窗首锚。解出收盘后直接套用第 6 节的三道公式。接着对同一份整数收盘记录做可逆差分，两种表示各自按余弦查找最相近的历史。

| 周期 | 37 根高低先后正确 | 128 根最大回撤平均绝对误差，对数基点 | 96 根回落占比平均绝对误差，百分点 | 两种写法检索首位相同 / 合格查询 | 前十平均重合数 |
|---|---:|---:|---:|---:|---:|
| 1 分钟 | 238 / 238 | 0.04084 | 0.05499 | 4 / 225 | 1.79 |
| 5 分钟 | 95 / 95 | 0.03867 | 0.02666 | 5 / 84 | 2.96 |
| 15 分钟 | 45 / 45 | 0.04767 | 0.01323 | 1 / 27 | 4.56 |

公式题说明价格足以计算这些事实。限制为很少的标注和简单的读取器，才有机会检验模型让它们变得多容易读。两种写法还原的量化价格完全一致，检索却差别很大。这个差别无法裁定哪份邻居更合理，需要独立的用途标准。各周期候选库大小不同，不能直接比较重合率。这些都是旧开发价格算术，没有评测本轮权重。

<details>
<summary>复算定义与误差边界</summary>

令 $a_i=\operatorname{round}(80000\ln(C_i/O_1))$，按最近整数舍入，恰在中点取偶，存有符号 16 位，$a_0=0$。本批无溢出。解出 $\tilde C_i=O_1\exp(a_i/80000)$。高低先后取最近 37 根收盘首次最大和首次最小的位置。最大回撤取最近 128 根内 $\max_{i\le j}10^4\ln(C_i/C_j)$。每点误差最多 0.0625 对数基点，任意两点的差及最大回撤误差上界为 0.125。回落占比取最近 96 根的 $(\max C-C_{\rm end})/(\max C-\min C)$。原价和解出价都无常值题。

检索坐标分别为全窗的 $a$ 与 $(a_i-a_{i-1})_{i=1}^{512}$，差分在宽整数域计算并逐窗核对累加无损。各窗只查同一开发面板内异品种、市场块编号更早、末根早于本窗首根的记录，至少 10 个候选。余弦从大到小，平分按面板顺序。两者的前十交集总数依次为 403、249、123。复核用逐根打包回读及独立标量计算。开发面板在此只作坐标变换演示，不作正式检索库。

</details>

**怎样把结构教给模型。** 甲为 100→96→104→100→101，乙为 100→104→96→100→101。起点、终点、极值、最后一步和全程对数涨跌平方和全相同。甲先探低，随后冲高回吐。乙先冲高，随后下探收回。按波动强度二者应当接近，按事件顺序要能分开。模型应当用同一个状态支持这两种读法。

- **关系学习。** 从无重叠的真实窗口取三段行情。固定查询，找一段关键波段顺序相近、细碎波动不同的行情，再找一段累计涨幅、振幅、波动与尾段走势相近、关键顺序不同的行情。让形态投影优先找回前者。若三者的形态向量分别为 $q,p,n$，可最小化 $\log(1+\exp((\cos(q,n)-\cos(q,p))/\tau))$，$\tau>0$ 控制对差距的敏感度。另按强度配对。先用训练期多尺度分段变化生成弱监督，分界不清的样本降权。要查去掉较早上下文、只给末段、只给波动时还能否轻易答对。距离公式能教会的规则只算已教用途。
- **四项同一步。** 相似度负责上述跨行情关系，保留同窗一致性与防坍缩。差值保留完整向量相减及进出两端的读取，增加对已确认结构变化的训练，例如收盘是否刚跌破最近一个已确认的波谷，并与只看进出两根的对照比较。差值可能不足以判断原先处在哪个阶段，需要单列与同时给前状态时的差距。遮挡保留缺失价格补全，同时估计被遮段与两侧的先后和幅度关系，信息不足时允许多解。重建仍覆盖 512 根，保护局部四价、影线和转折。新设计要按独立复用收益和历史保真约束一起选，不能从压缩结果推算损失配比。以上尚未锁定或实现。
- **独立验证。** 预留整类未教关系，例如价格越过前期区间后，回试时守在区间外还是重新进入。只用截至查询时已经发生的证据，未确认单列。固定编码器和检索投影，不准访问解码器。先看直接检索，再用同样少的标签和相同复杂度的线性读取，分别同统计量、归一化原路径、固定编码及随机特征比较。检索可让评审隐藏品种、日期和结果来源，盲选邻居并标出关键位置，报告分歧。换时期、换品种、隔离重叠分钟，按市场块衡量不确定性。规则算出来的事实、人的相似判断和预测能力分开报告。
- **决定。** 当前开发包已有完整状态、真值、重建、时间和品种，可先做无需重训的探索性检索。若只改善价格，认可实际记忆范围。若检索和少量标注下的读取能稳定胜过简单方案，认可相应用途。两项分别成立才能主张兼顾。若可直接按公式完成任务且成本更低，使用原行情即可。新证据不足时不扩大模型或调整原验收线。

<a name="rep-data"></a>

### 2. 一条状态的使用契约

| 问题 | 约定 |
|---|---|
| 何时产生 | 第 $t$ 根收盘且有合格历史时，$z_t=E(X_{t-511:t})$。第 513 根重取 2–513。窗口内短前缀不能冒充满窗。第一版按完整窗口重算，测过等价性才允许缓存 |
| 保留什么 | 一份学习得到的向量。外部只保存可追溯信息，包括市场、合约、周期、起止时间、时区、数据和模型版本、价格锚及资格标志。绝对报价只在最后换算。若要画真实墙钟横轴，需另存或从对应日历恢复时间索引，计入部署成本 |
| 遇到缺口 | 仅使用 tqdata_2015 真实月份合约与官方映射。午休、隔夜、周末保留间隔，正常跳空保留。换月、补齐平栏、坏价或无法解释的缺分钟切断。中断后尚未满窗返回缺少历史，不能补造价格。跨段展示分段用锚，不声称一个状态记住了断段前的原价 |
| 何种分辨率 | 1 分钟生成独立的 5、15 分钟样本。单窗单周期，完整时段内聚合，按原周期还原。合成 K 线无法唯一恢复内部分钟顺序。周期、品种、量仓及技术指标不进此价格编码器。60 分钟无合格满窗，不插补 |
| 哪些用途另验 | 趋势与回撤可以使用已发生价格。绝对价位、实际时长给外部元数据。价量背离需要量仓输入。技术指标预热超过窗口要标不可判。预测不传梯度，不做交易结论 |

**数据资格会改变能推广的范围。** 旧训练池 1、5、15 分钟合格的 513 根起点分别有 18,926,857、2,729,626、556,912，支持 39、39、35 个品种。15 分钟开发配对实际只有 16 个品种。周期等份抽样会让单个 15 分钟起点的期望曝光约为 1 分钟的 34 倍。保留各周期共同训练，披露重复起点、重复原始分钟、品种与市场块覆盖。对照两臂重用同一份母窗地址表，不能根据结果换一批行情。比较周期时补报共同品种；不能把周期、窗口、种子当作独立市场样本相加。

继续按原日期与品种隔离。沿用原配置的北京时间边界 2022-10-01、2023-01-01、2025-01-01，依次划分训练、校准、开发、最终留出，IF、SA、lh、sn、OI 仅在最终段有资格。其余品种最终窗口另受 2026-09-13 起未见范围限制。先按源分钟归属切分，再聚合和取窗，母窗和所有遮挡视图在同一区。同一品种跨周期有原始时间重叠时从检索候选中剔除。估计尺度、阈值、近邻库和任何统计先验都只能用允许的训练资料。对闭市跳空、罕见大波动、小实体长影、死区附近、平段与新上市合约分别报覆盖和误差。


<a name="rep-write"></a>

### 3. 架构选择｜让每根都有写入机会，让一段行情有整体表达

**主候选为单个 1,536 维 FP16 状态，落盘 3,072 字节。** 这是与 768 维 FP32 同字节的设计提议，尚无证据表明它最优。新方案把更多独立坐标给价格细节，同时给学习整体结构保留空间。768 维继续做同架构对照，外部使用一次只交付一个状态。时间长度固定 512，便于和历史证据比较。模型权重、存取带宽、索引和运行开销另计。

这个选择也有代价。一个窗口保存一份 3 KiB 向量，一百万个收盘时刻仅向量约占 2.86 GiB，另有时间键和检索索引。重叠历史不宜逐窗重复存档。只保留一份原始分钟行情，向量按查询需要建库，单状态还原验收时严禁回查原始库。与 768 个数的比较也要报告同一新网络的读出精度和存取成本。

~~~mermaid
flowchart TD
 X["每个完整或遮挡窗 B × 512 × 7"] --> A["点式映射 + 3 层因果卷积<br/>每个位置看 8 根"]
 A --> F["逐位置写入 F<br/>512 × 2"]
 A --> B["3 层因果卷积<br/>每个位置看 64 根"]
 B --> M["重叠读取 M<br/>64 × 4"]
 B --> C["4 层因果注意力 + RoPE<br/>最远可看 512 根"]
 C --> G["内容查询 G<br/>8 × 32"]
 F --> Z["只交付 z<br/>1024 + 256 + 256 = 1536"]
 M --> Z
 G --> Z
 Z --> L["浅层读取逐根涨跌"]
 Z --> D["并行读取位置、波段、全局<br/>共享解码器"]
 L --> P["价位与涨跌联合求解"]
 D --> P
 P --> O["用外部窗首开盘价换算 512 根四价"]
 Z --> R["冻结后按用途读取<br/>描述、顺序、检索"]
~~~

**每个维度的内容可学习。** 固定的是写入的范围、带宽与读写关系。没有一个坐标直接赋值原始价格或指标。下面每行省略批次维 $B$。

| 层 | 输入 → 输出 | 信息通道与理由 |
|---|---|---|
| 逐根编码 | $512×7→512×256$ | 沿用实体、双影、跳幅的 asinh 比例，前收有效位、额外休市时长、遮挡标志。价格四项经 4→128→128 的 SiLU 网络，与原七项拼接，135→256。只做逐位置归一化 |
| 局部与波段 | $512×256→512×256$ | 六个因果残差块，二点卷积，间隔 1、2、4、8、16、32，逐位置通道门控。左侧越界用固定空边界。第 3、6 层的特征感受野为 8、64 个输入位置。跳幅还依赖上一根收盘 |
| 逐根 F | $512×256→512×2$ | 从第 3 层每行经共享 256→64→2 写入。每根都有到瓶颈的短路径。两值是可学习的局部代码，所有四价都需要与 M、G 联合恢复 |
| 波段 M | $512×256→64×4$ | 第 6 层产生 $K:512×64,V:512×4$。64 个相对时间查询，中心均匀间隔 8 根，位置偏置宽度初值 16 根，约束 8–32 根。相邻读取重叠，保留尖峰影响多个相邻位置的可能 |
| 全局 G | $512×256→512×384→8×32$ | 4 层 6 头、每头 64 维的因果 RoPE 注意力，前馈宽 1024。8 个查询在全部行上汇总。4 个全窗内容查询，另 4 个加随距今衰减的软偏置，初始半衰期 8、32、128、512 根。均可读全窗 |
| 合并 | $1024+256+256→1536$ | 顺序拼接，训练前向显式模拟 FP16 存取，解码、差值及检索均从落盘精度恢复到 FP32 后计算。只对检索投影做单位化，保留幅度信息。无额外逐窗比例、动态索引或未计费隐藏缓存 |

波段注意力的具体形式为

$$
 M_j=\sum_i a_{ji} V_i,\qquad
 a_{ji}=\operatorname{softmax}_i\left(q_j^\top k_i/8-\frac{(i-\mu_j)^2}{2\sigma_j^2}\right).
$$

$G$ 同样用查询读取，键宽 64，值宽 32，替换时间偏置。全部注意力权重止于写入端。解码不能使用原来的 $a_{ji}$、键或特征。候选来自[因果膨胀卷积](https://arxiv.org/abs/1803.01271)、[多尺度时序表征](https://arxiv.org/abs/2106.10466)和[有限维投影记忆](https://arxiv.org/abs/2008.07669)中的设计思路。这些研究没有验证本项目的通道数和性能。

**沿时间移动一格时，什么应当保持不变？** 窗口 A 为原始第 1–512 根，B 为第 2–513 根。原第 200 根在 A 的 200 位、B 的 199 位。局部写入使用相同的第 193–200 根输入行，故同一权重的无随机前向应得到同一局部代码。原第 2 根前收和休市位被重置，8 根局部输出只从原第 10 根起保证等价，共 503 个位置。64 根特征从第 66 根起保证等价。M 与 G 会因新上下文变化。这个设计避免了硬分组引起的跳变，向量中的相对位置仍会移动。实现时可把局部缓存做成环形队列，第一版先与逐窗重算对照，不用绝对时间编号制造位置捷径。

**对上一版设想的三处修正。** 逐根只给一个数会把时间细节压得很紧，因此仅保留为对照。若用正交 $Q$ 融合后立即用 $Q^\top$ 还原，精确算术下抵消，欧氏距离也不变，故不专设这层。先不加 MoE，路由若只学会品种、活跃度或周期，很难说明收益来自更好的记忆。只有同等资源下出现可复现且可区分的容量问题，才值得引入新分支。

<a name="rep-read"></a>

### 4. 解码｜用相对价位限制漂移，用相邻涨跌保住转折

读取时从 $z$ 拆出 F、M、G。每个位置用 F 的共享升维得到 128 个数。另用相对位置与该行 F 产生查询，从 M 和 G 各自读取 128 个数。三路拼成 $512×384$，经过 4 层 6 头双向注意力。此处可双向，因为解码的是截至当前已发生的完整历史。解码地址只使用相对位置。价格锚、真实历史、原编码器的 512 行都不传入。

用对数基点表示价格。令 $p_i=10^4\log(C_i/O_1)$，$p_0=0$。$D$ 为主对角 1、次对角 −1 的差分矩阵，$Dp$ 第一项是首根实体，后面是收盘涨跌。两条读法各负其责。

- 浅层线性读取 $q=W_r z+b_r$，$W_r$ 大小 $512×1536$，结果是逐根变化的初估。它有独立的真实涨跌监督，并与差值任务共享权重。
- 解码网络输出 $512×5$，分别为相对价位 $\ell$、涨跌修正 $\delta$、开盘跳幅 $g$、非负上影 $u$ 和下影 $d$。约束 $g_1=0$，两影用 softplus。令 $r=q+\delta$。各输出使用全训练池的固定尺度，解码时不需要周期标签。

用一个可微的三对角方程得到唯一的相对收盘路径：

$$
 \hat p=\arg\min_p\{\|p-\ell\|^2+\lambda\|Dp-r\|^2\}
       =(I+\lambda D^\top D)^{-1}(\ell+\lambda D^\top r).
$$

实际解方程，不显式求逆。任意非零 $v$ 满足 $v^\top(I+\lambda D^\top D)v=\|v\|^2+\lambda\|Dv\|^2>0$。固定 $\lambda=64$ 作为首个可复核候选，同单位下兼顾约 8 根范围的漂移，事前不宣称最优。若两路完全一致，解精确等于各自支持的路径。思想可对照[带值和梯度约束的泊松重建](https://grail.cs.washington.edu/projects/screenedPoissonEq/)，此处是单向时间差分的一维推导。

用 $\hat o_i=\hat p_{i-1}+g_i$，$\hat b_i=\hat p_i-\hat o_i$，$\hat h_i=\max(\hat o_i,\hat p_i)+u_i$，$\hat l_i=\min(\hat o_i,\hat p_i)-d_i$。对每个对数坐标 $x$ 乘回 $O_1\exp(x/10^4)$。实体、路径和转折等所有对外成绩均从这同一组四价计算。没有逐段校正真值、真实末价或人工移动峰位。

**公式能救什么，救不了什么。** 在 512 根零路径上，若仅第 257 根涨跌误差为 +1 基点，直接累计会让最后 256 根都高 1 基点。此式在错误位置偏高 0.469 基点，32 根后只剩 0.0086 基点，前一根也会偏低 0.469 基点。若真实第 257 根有 1 基点单点峰，只有涨跌路正确、价位路全平，峰高恢复 0.938。反过来只剩 0.062。两路都正确恢复 1。以上由稠密解与带状解交叉核算，是响应特例。它暴露了风险，涨跌路失败会明显压低转折。两路的原始输出必须分别导出，实际改善只能由真实行情证明。


<a name="rep-loss"></a>

### 5. 四项任务在同一次更新里怎样相互配合

以 16 个 513 根母窗为一个逻辑批次。仍按 1、5、15 分钟在 5、5、6 对间轮换配额，三种周期每步都在。每个母窗提供完整 A、完整 B 和各自的遮挡视图，得到 $64×1536$ 个状态坐标。A/B 以各自窗首重新构造，不能从 513 根一次因果前向直接截两个末状态。每项损失先按有效字段、位置、窗口、母窗归一，再按预定权重合并，只做一次参数更新。不得按微批轮换任务。

以下为候选预算，便于审核同一事实经过哪些路径反复出现。未根据本轮结果回调候选权重。四个总项分别除以其在固定训练样本上的初始中位损失作一次量纲校准，分母下限 $10^{-3}$，取独立预检种子 6301 的主候选在固定训练批 1–64 的零更新结果，跨对照和种子共用。校准后的比例是目标系数，不能当作实际梯度份额。

$$
 L=0.50R+0.225\Delta+0.05S+0.225M.
$$

#### 完整重建 R｜负责把已看过的内容读准

| R 内部份额 | 对应误差 | 防止什么 |
|---|---|---|
| 30% | 实体、上影、下影、开盘跳幅各占四分之一 | 只保存收盘。首根跳幅无效。训练集定义的长影与其他、真实非零跳幅与零跳幅各分一半组内份额，空组转给有值组 |
| 20% | 10% 最终收盘路径，10% 解码器原始价位 $\ell$ | 逐步累计的低频漂移，或解码器某一路被另一条路掩盖 |
| 20% | 10% 浅读 $q$，10% 最终 $D\hat p$ 的真实逐根变化 | 保障短路径有监督，允许验证涨跌信息是否容易读取 |
| 10% | 从最终收盘计算 4、16、64、256 根跨度变化，四档等分 | 只有局部纹理、没有完整波段 |
| 15% | 相邻两条边共同构成的有符号峰谷强度 | 只会判断方向，或在单边行情中制造震荡 |
| 5% | 共同真实历史的跨窗一致性 | 同一根 K 线移动一个位置就被改写 |

回归项采用按训练期尺度标准化的 Smooth L1。局部量转回输入的比例坐标，跨度变化用 $p_i-p_{i-s}$。以周期与字段在训练期的绝对值第 75 百分位定尺度，对数基点不低于 1，形态按对应 asinh 比例下限。只在损失中使用分周期尺度。完整与遮挡共享物理单位。

内部第 $i$ 根用最终路径的两腿 $r_i,r_{i+1}$ 算峰强 $P_i=\min(r_i,-r_{i+1})$ 和谷强 $V_i=\min(-r_i,r_{i+1})$，仅 $2\le i\le511$。保留负值以约束非转折，预测与真值用相同公式。按真实峰、谷、其余各三分之一，空类按剩余类均分。这里考核较弱一腿的幅度，两腿原值还受涨跌误差监督。避免把二阶差分大直接等同于翻转。

**按时间对齐**时，A 的第 2–512 根与 B 的第 1–511 根比较实体、双影。跳幅与涨跌只比 A 的第 3–512 根与 B 的第 2–511 根。两个窗口的报价锚不同，不能直接拿相对窗首价相减。一致性必须和真值误差一起看，两边同时画平也能完全一致。

#### 完整向量差值 Δ｜负责在时间推进时表达改变

只给 $z_B-z_A$。一半预算维持出入两端，进入第 513 根的四个字段和退出第 1 根的三个字段各半。另一半使用完整重建里同一个线性矩阵，**按相同槽位对齐**：

$$
 W_r(z_B-z_A)=q_B-q_A,\qquad
 [q_B-q_A]_i\longrightarrow r_{i+1}-r_i,\quad i=2,\ldots,512.
$$

右端的 $r_i$ 此处指母窗真实收盘涨跌。第一个槽位没有同口径前收，排除。511 个变化量保留加速和反转信息。原第 200 根在相同槽位下会与第 201 根比较，在上一项共同历史里会与原第 200 根本身比较。把两道题混在一起就会让模型惩罚真实行情变化。

这个约束不能单独恢复整段行情。恒定上涨和恒定下跌的二阶差分都可为零，差值丢失了共同分量。所需一次变化和价格基准由 R 与边界读取分别监督。二阶差分会强调短时噪声，因此不沿它反向累计生成正式价格，也不把 Δ 的成绩冒充独立记忆证据。

#### 相似度 S｜负责让相近有明确含义

**只保存一个状态，距离随问题变化。** 同一对行情可以走势很像、波动强度很不一样。对 $z$ 中的全局记忆 G 设两个线性投影，各输出 64 维，分别关心形态和强度。仅检索时做单位化，原始 $z$ 的余弦作为对照。同时报告只给 G、只给细节和完整 $z$ 的冻结读取结果。索引若缓存派生向量要另计空间。

- 50% 做不同真实行情的关系学习。每个母窗只选一个完整视图作关系样本，A/B 随步确定性轮换。排除同源重叠，正负关系分开按同周期主报，跨周期仅诊断。形态参照取最近 16、64、256 根各分 8 段的净对数变化，各尺度按自身均方根加训练期噪声下限归一。强度参照取三个范围的实现波动与绝对涨跌中位数，以训练期统计量标准化。两类参照各占一半。距离转成 $\exp(-d^2/\tau)$，$\tau$ 用独立训练对子距离平方中位数并设正下限。以均方误差拟合投影余弦映射到 [0,1] 后的分数。相同母窗不参与，必须有合法非重叠关系。对候选池内同涨幅异顺序、同形态异强度分层记录，防止只靠波动大小。
- 25% 保留同窗完整与遮挡投影一致性。若遮挡覆盖关键拐点，对该形态配对降权，隐去的信息不强行等同。权重由训练真值确定，只参与损失。例行规则为遮住窗口最高或最低收盘首次出现位置时该对形态权重取 0.25，其余为 1。
- 25% 保护表示散布。每种用途从投影取固定轮换的 8 个坐标，按完整逻辑批分别做方差下限与非对角协方差约束，各半，在单位化之前计算。每步 16 个独立母窗，中心化秩至多 15，不能要求 64 或 128 维同时严格白化。轮换坐标仅是正则计算方式，四项训练任务每步仍同时存在。跨步监测全部维度的有效秩和近邻集中度。

这些参照只定义两种可解释的关系。不能再拿相同距离公式作“新语义”的验收标签。关系学习可对照 [SoftCLT](https://arxiv.org/abs/2312.16424)、[VICReg](https://arxiv.org/abs/2105.04906) 与[自监督视图选择](https://arxiv.org/abs/2005.10243)。

#### 遮挡补全 M｜负责理解上下文能确定到什么程度

保留每窗遮挡 64 根、每段最长 8 根。先遮原行情再构造输入的等价变换，连带遮住下一根依赖前收的跳幅和有效位，保留时间位置与真实休市长度。替换全部隐藏价格后，可见输入必须逐值不变。不能让完整状态、接续价、窗口归一化统计、未来行情或另一个视图参与恢复。

隐藏区同样的可见上下文可能对应完全不同的路径。尤其在局部比例坐标下，遮掉下一根跳幅后，后面一段的相对变化本身无法确定缺口终价。建议保留同一解码主干，遮挡位置增加轻量条件输出。将每个隐藏片段的实体、上下影、受影响跳幅和相邻涨跌拼成一个标准化向量，每个目标归到一个片段，去重边界，首根无跳幅。片段内共享噪声，输出四次独立抽样。先联合生成局部对数实体、跳幅与非负双影，再从同一组样本导出相邻涨跌，避免为同一时间点生成互相矛盾的答案。完整视图只给一个确定解。训练用能量评分：

$$
 M=\frac1K\sum_k\|Y_k-y\|_2-\frac1{2K(K-1)}\sum_{k\ne l}\|Y_k-Y_l\|_2,\quad K=4.
$$

每段除以有效标量数的平方根再取均值。只在隐藏及受影响字段评分。不能事后挑最像真实行情的那条。与按训练期同周期无条件抽样比较，检查不同遮挡长度的误差、分布宽度与覆盖，四次采样不能精确估尾部。完整输入的主评价不使用这个随机输出。[时间序列遮挡研究](https://arxiv.org/abs/2302.00861)与[能量评分定义](https://scoringrules.readthedocs.io/en/latest/weighted_scores.html)支持问题与工具选择，具体效果待测。

**如何看联合更新。** 同一反转会同时影响多项，预算公开但信号有重叠。每 256 步保存分项对 F/M/G、共享编码器和解码器的梯度范数、夹角、与实际 AdamW 更新的内积。固定批次另测更新前后 R 及每项的真实变化，区分一阶近似与实际结果。任何一项无有效样本、无共享梯度或非有限，按工程异常保留现场。不能自动把某任务权重改为零，不能依据单次负夹角改训练算法。


<a name="rep-check"></a>

### 6. 按用途给结论，防止在同一张图上反复争论

**本轮仍以原完整 K 线判据为准。** 先按[原决策卡](../../experiments/20261212_four_task_embedding_v2/DECISION.md)判价位、双影和峰谷。价格误差和转折多数分别达标时，还需说明是不是同一批位置达标。现有开发包能复核完整图、前后窗口、投影和梯度。没有中间层输出时，不根据原解码失败推断在哪层丢失。下面是新增判据的设计提议，不追溯改变本轮通过线。

| 用途 | 输入和问题 | 什么证据能改变判断 |
|---|---|---|
| 单状态完整历史 | 只给一个 $z$，不提供前一状态。外部锚只用于最后换算 | 原 1 分钟 65–256 根为主要区域。原五档逐项报，首尾不作三根峰谷中心。新增同位联合命中、长影与零影、转折幅度、真实跳幅、单边误报、分品种尾部与共同历史稳定性 |
| 当前描述 | 冻结编码器，输入同一个完整 $z$，另以 G 单独读取。简易读取器只允许训练线性或岭回归 | 以下游未作训练标签的三个问题检验顺序、回撤与所处阶段。固定样本、正则选择次数和训练标签量。价位达标不能代替此项 |
| 相似行情检索 | 截至查询时刻已存在的历史库，排除同源、邻接和跨周期重叠。相同候选库、相同前 10 名预算 | 先看下面的未教用途在近邻上的一致性，再抽盲例看像在哪里。控制同品种、同波动与同涨幅，单列异品种异年份。不得只比较训练时的距离参照 |
| 技术形态 | 头肩顶、缠论等必须先指定可执行定义和版本 | 在当时能确认的时刻给出关键 K 线、价位、反例、失效条件。不把后来确认的形态提前标注。规则一致性只支持规则解释 |
| 实际交付 | 新合约滚动、行情中断、进程重启、只读取序列化向量 | 逐窗重算对照，记录 P50/P95 延迟、吞吐、推理显存、模型与索引空间。最终留出、整包干净恢复与离机哈希各自留证 |

**同一根联合命中。** 对每个真实峰谷，要求中心位置与峰谷类型相同，中心 OHLC 各在 5 基点内，较弱一腿的预测幅度在真值的 0.5–2 倍内。分母为全部真实峰或全部真实谷。另报以全部报出事件为分母的精确率。分别列出 0.5–1、1–3、3 基点以上的较弱一腿，不让小抖动掩盖大波段。上下影各自比较长度 ≥3 基点而恢复 <1.5 基点的漏报，以及真实零影却画出 ≥1 基点的误报。高低影不能互相抵消。真实非零跳幅另报，剔除首根。共同历史看时间对齐后同一字段的差，以及两窗同位都对的比例。

**建议新增的价格记忆交付线**仅面向新候选，须在发布前以训练/校准支持数复查并冻结。主档两个种子在原价位、双影和转折均过线的基础上，峰、谷各自联合召回 ≥40%，上下长影各漏报 ≤15%，零影误报各 ≤15%。40% 是原 50% 召回底线的八成，直接按全部真值计分，影线两侧分别限错。条件样本各须 ≥64 且至少 8 个有支持的时间块。与原 DCT、平线、错配状态、只存收盘和固定编码同表呈现。固定编码是存储参照，价格项目只按明示门槛判断；若用途仅为存档，按误差与总成本直接选择更合适的方案。

**冻结后读什么。** 三个例子都从过去的原始收盘计算。① 过去 37 根首次最高与首次最低谁在前，常值不可判；② 最近 128 根最大对数回撤；③ 最近 96 根最后价格距该段高点的回落，占该段高低振幅的多少，零振幅单列。名称和跨度先固定，训练相似度不得使用这些标签。它们与价格相关，验证的是内容能否方便地迁移读取，无法证明模型发现了独立市场规律。同步给出从还原行情直接按规则算的结果，区分“保存了”和“容易读出”。

同批比较简单统计量、DCT、同结构随机冻结编码器、原始价格比例的同规格读取、$z$、G。简单统计量固定为 16/64/256 根的涨幅、波动、振幅、平均实体与两侧平均影长。直接从原行情按公式计算是真值上界。随机卷积是值得重视的对照，见 [ROCKET](https://arxiv.org/abs/1910.13051)。历史库还要对照同长度的归一化路径距离。若原始路径更准且成本相当，直说该用途暂时没有使用 embedding 的理由。

**候选读出标准。** 时间隔离，训练期按同一组原始支持不重叠的窗口固定 1,024 与 8,192 个标签预算，主看 8,192，缺支持时报证据不足。线性分类/岭回归各用同一 3 档正则，训练期内按时间选，封存后不变。第一题报平衡准确率，后两题报绝对误差。顺序题要求比训练期预选的最强简单对照高 ≥5 个百分点，两项连续题分别降误差 ≥10%，按用途逐项结论。检索用前 10 名等权投票或连续值中位数，比较相同题目与各自最强检索基线，不能靠另训复杂解码器。每个查询与入库样本按可用时间排序，训练与验证间隔离整窗支持，主评排除同合约且同一市场时间块的邻居。用相同元信息采样，缺足够邻居报覆盖。跨种子同向，配对市场块重采样下界需大于零；多用途正式声称需预定主次并校正多重比较。这些是对实用增益的建议，尚无用户确认的业务容差。用途验证不参与本轮或新候选的价格选模。

**把失败定位到可改变决定的环节。** 预先保存同窗同位置的局部层、写入前、瓶颈、落盘回读、两路价格与最终输出的小型抽样证据。中间特征只允许诊断，线上解码严禁访问。用同样的训练地址和受限读取预算审查同一个三根转折。

| 观测 | 合理判断与停止动作 |
|---|---|
| 原输入按锚逆变换或遮挡反事实失败 | 先修数据与坐标，当前结果失效，不能归咎模型 |
| 局部可读，写入后相同预算明显变差 | 优先检查压缩和写入。受限读取失败不能证明信息绝对不存在 |
| 写入可读，落盘精度回读后才失败 | 检查量化、溢出和缩放，暂停扩层 |
| 浅层读得到正确涨跌，最终解码才抹平 | 对照价位、涨跌修正和求解前后，定位解码器或目标冲突 |
| 完整重建很好，G 与冻结读取不优于简单对照 | 认可通过范围内的历史能力，暂停通用表征声明，检验内容是否被局部通道包办 |
| 冻结描述有效，逐根还原不足 | 单记描述证据；不以此放宽历史门槛 |
| 训练窗好、开发窗差，或仅一个种子改善 | 检查泛化、覆盖和不稳定性。不自动续训或改口径 |

<a name="rep-stop"></a>

### 7. 怎样用有限的一批证据结束争论

1. **既定开发结果已核对。** 已审查原门槛、同位联合还原、前后窗一致性和梯度。开发辅助窗口每周期最多 16 对，不能外推到全部行情。已经满足使用需要的部分先交付。若原模型仅在解码器上暴露明确问题，优先固定现有编码器核对读出，避免直接重训整网。
2. **只有证据指向写入或仍然无法定位时才考虑新实现。** 新目录独立封存，先验算价格逆变换、首根、休市与换月、遮挡反事实、A/B 单独裁剪、局部移位、合并梯度、零状态与错配、三对角求解与反传、保存恢复。合成序列包含同起止异顺序、单个尖峰、时间反向、等比放大与孤立长影。固定真实小样本拟合及真实权重仅由用户在 AutoDL CUDA 执行。
3. **如果进入整批比较，先回答一个问题。** 相同字节预算下，多给局部记忆坐标是否能改善联合保真？主候选为上面的 1,536×FP16。对照使用相同主干和 $512×1+64×2+8×16=768$ 个 FP32 数，读取时空余通道固定补零，训练和导出都只计可用部分。两边用同一宽度的写入与读取模块，公布有效参数数和实际成本。对照包含坐标数和精度同时变化，只作同字节整体选择。对各自末步在不再训练的条件下补报 FP32→FP16 回读误差。目前运行的模型只作历史参照，不能作新结构单因素对照。
4. **建议计算上限。** 两种设置各 42、43 两种子，同种子共享可比参数初值、训练地址、遮挡、采样噪声、每步 16 个母窗。各自从零最多 24,576 步，四路合计 98,304 步。每个种子每种设置看 393,216 个母窗，A/B 与遮挡版不作为新增独立行情。AdamW 初始提案为峰值 $10^{-4}$，预热 1,024 步，余弦至峰值一成，梯度全局裁剪 1，BF16 主干、FP32 残差/求解/损失，报价评价 FP64。单卡串行，预检按完整更新 P90、峰值、备份和干净恢复实测总时长与磁盘，不能沿用旧模型耗时。若预算不成立，开训前重新审议，不中途少跑困难分支。用户已取消当前续跑时限，新候选没有自动执行授权。
5. **选择与停止。** 只看共同末步，原门槛与新增价格保护逐格判断。都合格时，以主档峰谷联合召回宏平均为主比较。仅在双种子各提升 ≥3 个百分点，且按配对市场块重采样差值 95% 下界均大于零、全窗远端与影线无实质退步时主张更宽方案胜出；无清晰增益优先保留已合格的 768 维接口。保护建议为远端联合召回下降不超 2 个百分点、任一侧长影漏报增加不超 2 个百分点。仅一方合格只认可其实际覆盖；都不合格就结案，最多一次有新辨别力的冻结诊断。不得靠调整门槛、增加随机种子或延长训练寻找胜者。
6. **确认资格。** 查清当前运行是否已经打开最终留出及其覆盖原始分钟。任何已被用来决策的区域不得再次宣称独立。若缺少足够未见时间块，保持研究级结果等待真正新数据。按周期与市场时间块配对，种子不计作额外市场样本。开发用于诊断，最终只确认事前选定范围一次。参照[模型选择偏差研究](https://www.jmlr.org/papers/v11/cawley10a.html)。
7. **交付。** 一份向量的序列化约定、逐根刷新接口、同版本解码与检索投影、时间与报价元数据、适用范围与拒绝条件、真实/还原叠图和局部失败图、两种子全包、优化器与采样状态、空目录恢复及离机 SHA 回执。每项能力单列研究证据与独立确认，不合成总分。未封存训练地址、算力、校准、面板与业务容差前，整套设计保持候选状态。

**研究边界。** [Kronos](https://arxiv.org/abs/2508.02739)研究行情离散化与自回归建模，可参考它的表示思路，但生成与预测成绩无法证明一个独立末状态的历史记忆。[非线性变换编码](https://arxiv.org/abs/2007.03034)提供以真实存储量和失真比较的视角。上述组合是面向本项目的假设，尚未证明首创、领先或能达到业务要求。

<a name="current-technical"></a>

## 历史方案｜2026 年 12 月 7 日候选检索的数学定义与行情算例

以下是上一轮已结案的设计。其参数、预算与取舍见[发布决策卡](../../experiments/20261207_single_period_memory_v3/DECISION.md)。

<details>
<summary>展开末状态的查询矩阵、六字段与转折的权重推导、几何约束及真实行情核算</summary>

<a name="rolling-end-state"></a>

#### 实际使用只取满窗最后一个状态

在第 $t$ 根收盘时，交付 $Z_t=E_\theta(x_{t-511:t})_{\rm last}$。第 512 根取第 1～512 根，第 513 根取第 2～513 根，各算一份。模型内部仍可处理 512 个位置。即使训练时从同一段 513 根切出两窗，后窗也须与从第 2 根独立编码一致，包括窗首屏蔽的前收及休市间隔。单状态评价只交对应末状态和查询地址。

<a name="all-address-joint-loss"></a>

**主任务从同一个末状态并行问完 512 根。** 旧提案每个距离档随机问一根，用五道题估计五档的平均误差。这次改为每个训练窗查询 $k=0,\ldots,511$ 全部地址。主窗只编码一次，此外还有地址查询、独立候选编码和相似度计算。所有位置共用函数 $Q(Z,k)$，它只看末状态与地址，地址须能调制状态内容。可按地址分块打分，再用完整的档内分母汇总，仍在同一步更新。这一读法的设备吞吐与显存尚未实测。

**连续 513 根的一步。** 把第 1～512 根独立编码为 $Z_A$，把第 2～513 根独立编码为 $Z_B$，两者都为 768 维。第 312 根分别是 A 的回看 200 与 B 的回看 201。每个末状态并行回答全部有效字段，两个状态分别计分后取平均。字段全、时间边界均合法时，两窗共有 6,142 道字段题，另有 1,020 个可判定收盘转折的中心。源行情共 513 根，相同市场观察不会因此成为两份独立证据。

<a name="within-window-retrieval"></a>

**同一份末状态怎样问出 512 个位置。** 主任务保留 512 个候选位置，每行在其合法列中打分。此前每题挑三个干扰项是节省计算的提案。以下按一种固定题型说明，查询端的行情信息全部来自 $Z$，回看距离为 $k$。一种具体读法是先算一次 $u=UZ$，再并行算 $q_k=\operatorname{norm}(V(g_k\odot u))$。$U,V$ 是所有位置共用的可学习矩阵。$g_k$ 是该距离的一组可学习权重，$\odot$ 表示逐项相乘，$\operatorname{norm}$ 把向量缩放至单位长度。这样同一份行情在不同地址有不同的读取方式，同一地址也会随实际行情而改变回答。表中以查询与候选都用 768 维为例。对一个上下文按步距变换再和目标表示比较，可参见 CPC 的公式 3。本项目的步距指向已经发生的行情。[CPC 原论文](https://arxiv.org/html/1807.03748)

**矩阵的两边各算什么。** 第 $k$ 行来自一个末状态和回看地址，第 $j$ 列来自真实行情中该题允许的字段。行列均从最新排到最早。两边的单位向量若均取 768 维，$S=QK^\top/\tau$ 给出 $512\times512$ 个分数，$\tau>0$。正确配对在同名地址的对角格。训练可将列打乱并同步移动标签，展示时再排回时间顺序。候选没有时间戳、地址或注意力隐藏态。按行分块时保留各行全部合法列。全配对打分也见 CLIP 图 3。[CLIP 原论文](https://proceedings.mlr.press/v139/radford21a/radford21a.pdf#page=3)

**一行怎样计分。** 对该行的合法列 $V_k$ 取 softmax。正确集合 $P_k$ 包含在该题所问字段上等价的所有合法列，用原始报价精度换算出的比值、或实际量仓单位和有效性判断。单行损失是 $\ell_k=-\log(\sum_{j\in P_k}e^{S_{kj}}/\sum_{j\in V_k}e^{S_{kj}})$。只问上影时，下影、实体和持仓都不能把正确列拆开。各行独立取最高分，报告内容唯一时的精确命中和含重复时的等价命中、各自覆盖率及均匀随机基线 $|P_k|/|V_k|$。最高分并列按正确列占并列列的比例计分。

<a name="price-activity-and-returns"></a>

<a name="all-fields-and-turns"></a>

**同一个末状态把六个字段各问一遍。** 早先轮换题型是为少做相似度比较。设计改为每次在所有合格地址分别查询带符号的实体涨幅、上影幅度、下影幅度、收盘对前收的带符号涨跌幅、本根成交量和本根持仓增减。每一张表的查询来自同一个 $Z$、地址和字段名，所有候选仅带该字段。持仓增减取 $OI_{\rm close}-OI_{\rm open}$。主干仍可见持仓水平，量仓两项分别验收。IC1906 示例窗中，精确实体涨幅能唯一辨认 497 根，收盘持仓量能唯一辨认 498 根。单独问影线和成交量使这些易识别字段无法直接在候选中代答。[关于对比学习视图选择的研究](https://papers.nips.cc/paper/2020/hash/4c2e5eaae9152079b9e95845750bb9ab-Abstract.html)

字段齐全的合法满窗内，实体、上影、下影、成交量、持仓增减各有 512 行及 512 个候选。收盘涨跌幅有 511 行及 511 个候选，窗首没有合法窗内前收。故每窗有 $5\times512+511=3,071$ 道字段题。每张表中按该字段的真值合并等价列，原始价量精度决定等价关系。资格掩码在行、列和分母中保持一致。六张表可以分块计算，保留完整合法列和同一份参数，完成整步后只更新一次。设备开销待实测。

**三根收盘直接训练一个中心。** 按时间顺序编号，$r_i=C_i/C_{i-1}-1$，$2\le i\le512$。第 $i$ 根为峰的条件是 $r_i>0$ 且 $r_{i+1}<0$，谷相反。相邻收盘持平或同向延续均归入非转折。方向按合法报价比较，两腿均要有效，严格按跳数评测时还须核实跳值。只用窗内已闭合的三根，首末不作中心，共 510 个中心。把第 $i$ 行的涨跌幅检索概率按候选的正负、零求和，得到从状态读出的上涨概率 $u_i$ 和下跌概率 $d_i$，余项为持平概率。两条腿都来自预测行，真实中心类别只在打分时使用。将两行的候选分数按乘积组合，形成三个可微的类别概率，依次为峰 $u_i d_{i+1}$，谷 $d_i u_{i+1}$，非转折 $1-u_i d_{i+1}-d_i u_{i+1}$。这种乘积是模型所选的组合规则。市场相邻收益可以相关。峰谷、非转折的分数来自同一张涨跌幅表，梯度直接回到两行和共享状态。

**把转折和精确涨跌放进同一份损失。** 设 $a_i$ 为涨跌幅第 $i$ 行分给所有正确数值列的概率和，$\ell_i=-\log a_i$。某三根中心的正确类别概率为 $T_i$，两条腿同时命中准确涨跌幅的概率为 $a_i a_{i+1}$。所有数值正确的组合都属于正确转折类别，所以 $a_i a_{i+1}\le T_i$。将这份损失拆为 $t_i=-\log T_i$（形态）和 $h_i=-\log(a_i a_{i+1}/T_i)$（给定形态后的数值细节）。两者相加恰为 $\ell_i+\ell_{i+1}$。例如形态正确概率 0.5、两条数值同时正确概率 0.1 时，形态正确后的数值概率是 0.2。按 0.5 和 0.2 分开计分，完整的 0.1 已经计过。

同一条涨跌可出现在前后两个中心。先给各条涨跌固定的档内权重 $w_i$（合计 1）。每个中心从两条腿各取 $c_i=\min(w_i,w_{i+1})/2$。缺少合法中心或候选方向只容许一种类别时取 $c_i=0$，剩余额度用于精确涨跌。这样第 $i$ 条腿的剩余权重 $b_i'=w_i-c_{i-1}-c_i\ge0$，边界外的 $c$ 为零。每窗最终的涨跌与转折项为 $\sum_i b_i'\ell_i+\sum_i 2c_i[\alpha t_i+(1-\alpha)h_i]$。各系数之和为 1。$\alpha=0.5$ 时，此式与逐根涨跌损失 $\sum_i w_i\ell_i$ 完全相同，包含梯度。建议以 $\alpha=0.6$ 作为明确向转折倾斜的设计示例。两条腿共同拨出的份额中 60% 给形态、40% 给条件数值细节。各自的剩余份额仍完整考数值。所有合格中心仍参加评测，另列候选自身已决定类别的中心数量。

**用百分比保留 K 线与跳空。** 对有效正价，定义实体 $b=(C-O)/O$、上影 $u=(H-\max(O,C))/O$、下影 $d=(\min(O,C)-L)/O$。三项均以本根开盘为分母。另记合法相邻两根间的开盘跳幅 $g_i=O_i/C_{i-1}-1$，则收盘涨幅 $r_i=(1+g_i)(1+b_i)-1$。乘 100 即百分数，数据计算保留原始精度。$r_i$ 单独描述收盘变化，$b,u,d$ 描述单根形状，$g_i$ 衔接上一根收盘与本根开盘。聚合周期先从本周期实际分钟按首开、最高、最低、末收合成四价，再算这四个比值。正常休市重开保留真实价跳，换月、来源缺失及无效边界切段。窗首屏蔽 $g_1$，训练及使用均无窗外前收。

将整段价格乘同一正数，上述比值全部相同。仅凭这些输入无法唯一确定绝对价位。若使用时要画原价，每段随状态另存一笔窗内已知报价，例如窗首开盘 $O_1$。从它出发，$O_i=C_{i-1}(1+g_i)$，$C_i=O_i(1+b_i)$，$H_i=\max(O_i,C_i)+O_i u_i$，$L_i=\min(O_i,C_i)-O_i d_i$。同一组 IC1906 的两个相邻 512 窗，用各自一个窗首开盘与真实比值逐价算回全部四价。实际读出的比值有误差，核验时只给一个锚，不逐根补真前收。仅凭 $Z$ 的相对形态和 $Z$ 加锚的原价分别报告。若交付必须由单个 $Z$ 给出绝对报价，编码器输入还需可辨别价位尺度的信息。

**怎样检验影线和转折。** 冻结编码器，在独立校准时段拟合统一的小读出网络，留出时只给末状态与地址，画相对四价。换算实际报价时显式给上述一个锚。不给真实候选或逐根真价。按周期和距离档，分别报上下影长度误差（用基点计，已核实跳值时再报跳数）、真实长影漏报和真实零影误报，检验实体接近但影线不同的实际样本，并报覆盖。与零影及训练期同条件的典型影长比较。转折直接从整条还原收盘线取。三根都已收盘且相邻，两腿各超过 0.5 个对数基点时，先升后降为峰，先降后升为谷。严格收盘顺序另报。中心位置和方向均对才命中。峰、谷分别报召回、精确率，平收与单边段报假转折。窗首和窗末不作三根的中心，正常休市与未知缺数按前述边界。在量仓替换对照中保留真实价格与地址，改配同合约同周期、相近活跃度的不重叠量仓段并重算状态，观察价格结果对量仓的敏感度。另以仅见量仓与地址的读法作参照，异常组合引起的变化不能单独定位原因。量仓得分不补偿影线或转折的失败。

IC1906 在 2019-05-17 10:41 的开收均为 4943.0，高 4947.0、低 4941.2，前收也为 4943.0。实体和收盘涨幅均为零，上影约 0.08092%，下影约 0.03642%。10:42 至 10:44 的收盘依次为 4944.2、4947.4、4941.6，正确峰在 10:43。该满窗 510 个中心分为 123 个峰、127 个谷和 260 个非转折，持平归在最后一类。上述数字是原始行情真值。

**全问时保留已有的五档等权口径。** 各字段在回看距离 $0$、$1\ldots16$、$17\ldots64$、$65\ldots256$、$257\ldots511$ 各档内取有效行均值，再对有资格的档取均值。干净满窗的五个同根字段在各档有 1、16、48、192、255 行，收盘涨跌幅有 1、16、48、192、254 行，这给出上文的 $w_i$。转折按其中心年龄报告，五档有 0、16、48、192、254 个合格中心。训练时先按上述规则汇总每窗，再平均两窗。相邻窗口从两个不同末状态回答同一根是两道读出题。缺失量仓不当作零活动，报告有效行、候选和距离支持。

相邻窗恰好都在同一批时，同一根在旧窗往回 $k$、在新窗往回 $k+1$（$0\le k\le510$）。用相同题型读取同一根，可核对两份状态的一致性。涉及前收的题要求两窗均有合法的窗内前收。

在真实月份合约 IC1906 上，第 1 根成交 602 手，第 513 根成交 371 手，窗口总量从 154,479 手变为 154,248 手。窗口变化是少 231 手。第 312 根（2019-05-17 10:41）在两个满窗里分别距末端 200、201 根。这些是原行情算术结果。样本间重叠的 511 根不额外计作独立市场证据。

**原始差分损失。** 用全部 768 维逐坐标计算 $D=Z_B-Z_A$。查询端只给 $D$。可沿用第 513 根及三个易混栏的规模，把同根价格形态与活动候选分开打分，各取可接受列概率和的负对数，再求平均得到 $L_\Delta$。这样能单独读出纯差的价格成绩。差值受到进入、退出和上下文变化的影响，能力由留出行情判断。

**几何损失。** $g(Z_A)$ 与 $g(Z_B)$ 是从两个各自编码的末状态取出的二阶几何坐标。把第 1 根、第 513 根分别独立编码成几何量 $a,b$。令 $M=a^{-1}\star g(Z_A)$，表示从旧窗左端去掉第 1 根后对共同部分的估计。下面给出一次四选一的具体组法。正确组合为 $M\star b$，一个顺序干扰项为 $b\star M$，另两项为在 $M$ 后接错误进入栏。顺序干扰的第一阶总量与真项完全相同；由实际步量识别几何等价的候选并合并为正例。所有合法候选都等价的题贡献零损失。以直接由新窗得到的 $g(Z_B)$ 对每个候选组合 $h_j$ 打分。各自取群残差 $h_j^{-1}\star g(Z_B)$ 的一阶与面积坐标，本实现把每根三项步量先除以 $\sqrt{512}$，再对群残差的六个坐标直接求平方和，越小分越高。对负平方和做温度 softmax，得到真组合概率 $p_G$，$L_G=-\ln p_G$。当前记录几何题总损失和加权梯度。旧窗去头、右接新栏与左接新栏的区别只用于几何题；纯差分题仍只见完整的 $D$。

**同一步怎样合并。** 一个沿用原组权重的例子是 $0.40(H_{\rm 实体}+H_{\rm 上影}+H_{\rm 下影}+H_{\rm 涨跌与转折})/4+0.40(H_{\rm 成交量}+H_{\rm 持仓增减})/2+0.10L_\Delta+0.10L_G$。前六项按各自有效字段和地址计分。相邻末状态差与几何各对两窗算一次。开盘等于前收时，实体与收盘涨跌幅数值相同，两项共用预定的 20% 价变份额。单个市场事实可以支持多个问题，资格和系数明确，分项证据分别报告。共享编码器只更新一次。权重是设计示例，各项实际梯度大小和方向需实测。比较梯度强度已有多任务学习研究。[GradNorm 原论文](https://proceedings.mlr.press/v80/chen18a.html)

<details>
<summary>外积、滑窗恒等式与能否还原的边界</summary>

对只使用同根观测、采用同一训练期尺度的各步向量 $u_i$，令 $s=\sum_i u_i$，$A=\tfrac12\sum_{i<j}u_i\wedge u_j$。外积满足 $u\wedge v=-v\wedge u$，让不同方向的变化有先后。二阶对数签名的拼接是 $(s,A)\star(t,B)=(s+t,A+B+\tfrac12s\wedge t)$，逆为 $(-s,-A)$。$\star$ 表示按时间先后拼接。对这些精确定义的量，$G_{2:513}=G_1^{-1}\star G_{1:512}\star G_{513}$。这是路径签名的拼接律在二阶的形式。对分别由网络输出的投影取软约束。真市场四价不进入编码器损失，同一算式两侧也不从同一组预计算签名生成。[Chen 的路径拼接原论文](https://doi.org/10.2307/1969671) · [二阶有向面积的图解](https://proceedings.mlr.press/v139/morrill21b/morrill21b.pdf#page=3) · [学习路径坐标的研究](https://proceedings.neurips.cc/paper/2019/hash/d2cdf047a6674cef251d56544a3cf029-Abstract.html)

在只有同根实体和成交量的两维原始例子上，对 IC1906 的两窗分别直接计算并逐项核对了去头接尾的等式。价格用十分之一报价点、成交量用手，以双倍面积的整数运算核算。神经几何坐标由独立编码学习，这个算术核对没有给出网络成绩。若把跨两根的开盘跳空或休市也计入几何量，要把旧边 $1\to2$ 与第 1 根一起移除，把新边 $512\to513$ 与第 513 根一起加入。可先只用同根量价定义这项辅助题，并对其学习视图统一屏蔽外部边，完整末状态的历史主任务仍按正常日历看窗内可见的间隔。跨合约、未核实缺数及源端补齐的边界保持阻断。小时或分钟 OHLC 都没有给出单根内部最高、最低的发生顺序，顺序约束只比较实际可见的跨 bar 事件。

两步的（价格变化，成交量）分别为 $(+1,1)$、$(-1,3)$，互换后总变化都为 0，总量均为 4，二阶面积从 $+2$ 变成 $-2$。反过来，每根成交量均为 1 时，四步价变 $(+1,-1,-1,+1)$ 与 $(0,0,0,0)$ 的总量、净变化及二阶面积全部相同，实际峰谷不同。二阶算术不能单独保证原价和转折。是否有助于表示学习，取决于隔离行情上单状态的辨认与冻结后的还原。

</details>

<a name="latent-only-relations"></a>

#### 训练只比较表示，价格用于冻结后的独立核验

**1. 交易序号与休市时间。** 因果 RoPE 的位置按本周期已闭合的 bar 递增，回看 200 始终表示 200 根。建议另给每根一个已知休市时长特征。从前栏结束算到本栏开始，仅计交易日历与时段核实过的停市分钟，普通连续栏取零，可用 $\log(1+\text{休市分钟})$ 缩放。该输入无需提供周期编号，各周期正常相邻的值均为零。当前段首的外部间隔屏蔽。上条真实窗口中，IC1906 的 2019-05-17 11:29 与 13:00 两栏相邻，其间休市 90 分钟。周五 14:59 与周一 09:30 也相邻，其间休市 3,990 分钟。分钟栏时间戳为栏首。正常午休、隔夜、周末可以连，重开后的真实价跳保留。在官方换月切换真实合约处重新起段。未知缺数、无效栏、源端补齐或未完整聚合的交易分钟按资格阻断相应区间题，杜绝把缺数据解释成正常休市。[RoFormer 原论文](https://arxiv.org/abs/2104.09864)

**2. 768 维学什么。** 候选为单个全宽 768 维的内容状态，各坐标由共享因果编码器从量价学习，时间与地址只作输入或查询条件。此前的 33 个计数、游标与专用报价方向属于明确分槽的历史提案。在新口径下，余弦、距离、片段匹配等损失都只比较表示。真实行情用于产生观察、正例和可核实的干扰项。相邻满窗重合 511/512 根，单凭远近能用位置或重叠程度得高分。相隔多日可能重现同一形态，相邻跨收市也可能有跳空。邻近性仅作分层观察。

<details>
<summary>较早的短前缀算例，说明如何避免恒等式</summary>

本算例的 $z_t$ 只指同一起点增长到第 $t$ 根的短前缀。把第 2～5 根记作 $A$，第 6～10 根记作 $B$。把 $B$ 定义成 $z_{10}-z_5$ 后，$(z_{10}-z_1)-(z_{10}-z_5)=z_5-z_1$ 对任何向量都成立，包括所有状态都相同。独立核对时分别从原栏编码 $e_A=E(A)$、$e_B=E(B)$，各片段共用网络和训练期价格坐标，片内位置从零起。该推导限定在同一合法段且总长不超过 512 根的共同起点前缀。跨片接缝如果有依赖前收或休市时间的字段，两条路径统一屏蔽该外部依赖，候选共用相同边界条件。

一种保留先后的软约束是把独立片段对齐到整段中的起点。令 $R_j$ 为预定的向量旋转，$R_0=I$、$R_iR_j=R_{i+j}$。这次旋转用于比较片段表示，与注意力内部的 RoPE 各有用途。第 2 根相对窗口起点偏移 1，第 6 根偏移 5。分别用 $z_5-z_1$ 和 $(z_{10}-z_1)-R_5 e_B$ 去检索 $R_1 e_A$。前缀状态从各自可见的完整行情直接计算，独立裁出的片段单独编码。例题中用打乱选项的四选一，错误项同合约、同周期、同长度，控制价位、净变化、休市模式，考中间顺序、影线或量仓的差别。候选只带片内位置。普通向量和会交换前后两段；按起点对齐可让两个顺序产生不同结果。若对所有切分硬性要求精确可加，将压缩上下文的作用。因此把正确段的相似度排在干扰项之前即可。长度或某个单一坐标也可能形成捷径，保留只看位置/长度的对照和表示跨样本散布检查。同一批可混合片段识别、同首尾不同顺序辨认、遮挡后匹配被盖片段的独立编码；遮挡视图重算所有依赖字段。这些都是研究候选，尚无训练结果。[TS2Vec 的上下文对比学习](https://arxiv.org/abs/2106.10466) · [VICReg 的防坍缩约束](https://arxiv.org/abs/2105.04906)

</details>

**评价的证据范围。** 相邻窗的一致性检验几何关系。实际历史记忆只交冻结的 $Z_t$ 和查询地址，按原始市场时间隔离，分周期、远近和题型报告。512 个合法列、唯一真列的题均匀随机命中率为 $1/512$，约 0.195%。有重复幅度或缺失列时按本行的合法列与真列数计算。差分或几何题若采用四个可区分的选项，对应随机命中率为 25%。原价按已披露的锚与统一轻量读法在留出窗口逐价及按同位峰谷评分。训练编码器只用表示空间损失。

**3. 每根量价怎样首次进入注意力。** 当前建议把上文的实体、上下影和合法开盘跳幅输入主干，量仓取同根成交量、起末持仓，带各自的有效位。价格尺度另存一笔已知报价供原价用途。各变换若需标准化只用训练部分拟合。可把数值和有效位直接拼入每根输入向量，其余通道作线性或两层可学习映射。相对价格坐标能否被最后的 768 维读回须独立核验。两层网络对最终留出检索有多少增益尚无项目证据。[数值特征嵌入原始研究](https://papers.nips.cc/paper_files/paper/2022/hash/9e9f0ffc3d836836ca96cbf8fe14b105-Abstract-Conference.html)

</details>

## 早期方案与实验原记录

<details>
<summary>展开曾讨论的固定槽位、短前缀及直接价格监督方案</summary>

<a name="fixed-address-prefix"></a>

#### 此前用价格监督的候选怎样固定旧 bar 的位置，并从完整状态差读出新 bar

同一合约、同一周期、一次最多看 512 根。建议沿合格连续段给 bar 编号，从 1 开始，每 16 根组成固定的一组。分组起点跟随整段数据，重叠取窗沿用同一编号。32 个满组正好装下 512 根，滑动到组内时，窗头和窗尾可以各占一个不满的组，因此给 **33 个物理槽**。这是一个有固定地址的连续向量模型。每个槽存该组的压缩摘要，每根 bar 的组和组内位置从写入到退出始终相同。RoPE 仍按窗内 bar 的先后提供注意力相对距离。神经网络按地址读写记忆已有研究，本候选的进出分离由下方的地址算式给出。[Neural Turing Machines](https://arxiv.org/abs/1410.5401)

| 最终 768 维中的内容 | 生成方式及用途 |
|---|---|
| 206 维全局表示 $g_t$ | 因果 RoPE 主干及局部卷积只看当时窗内有效量价，学习走势、量价关系和各组共用的细节。 |
| 33 组，每组 17 维 | 逐 bar 的小网络把当根量价映射成 8 维 $u_i$。设 $r=(i-1)\bmod16$，组内记录根数 $n_b$、8 维和 $S_b=\sum u_i$、8 维有序和 $T_b=\sum W_r u_i$。16 个位置各有一个 $8\times8$ 的有符号变换 $W_r$，各组共用。只对当时窗内的成员求和。 |
| 1 维游标 $p_t$ | 保存最新 bar 的地址 $(t-1)\bmod528$，取值 0～527。有效根数等于各组根数之和。整体按固定顺序拼接，FP32 共 3,072 字节。各通道可在写入前作固定变换，拼接后逐坐标保留，不再作整向量归一化。 |

**第 513 根收盘时。** 第 1 根从槽 0 的位置 0 退出，第 513 根写入槽 32 的位置 0。第 2 至 512 根的贡献原地保留。一般地，新根 $t$ 与退出根 $t-512$ 的固定组号差 32，模 33 后必定是两个物理槽。写入槽的计数差为 $+1$，退出槽为 $-1$，其余为 0。暖窗阶段只有写入。两端的价形完全相同也满足这个性质。

**两种读法。** 差分头的唯一输入是完整 768 维 $\Delta z=z_t-z_{t-1}$。它在差向量里找计数变化为 $+1$ 的槽，该槽的 $\Delta S_b=u_t$。新内容与退出内容因此可分。读头可用 $u_t$、该槽的 $\Delta T_b$ 及全局差 $\Delta g_t$ 估计新根四价。这里的等式在实数算术下成立，浮点求和与相减有舍入误差。历史头只收 $z_t$ 和回看距离 $k$，要求 $0\le k<\sum_b n_b$。算 $a=(p_t-k)\bmod528$，以 $\lfloor a/16\rfloor$ 取槽、以 $a\bmod16$ 指定组内位置，将该槽摘要、组内位置和全局表示送去解码。第 513 根时查询 $k=511$ 恰是第 2 根。两头都预测固定报价坐标中的收盘、带符号实体和非负上下影，再合成开高低收。

**价格也要用稳定坐标。** 当根写入用原报价单位下的对数收盘、实体、上下影及当根量仓和有效位。中心和尺度只用训练部分拟合，此后固定。前收跳空只在全局主干用窗内相邻两根计算。这样旧 bar 写入时不依赖当时的窗首、相邻前收或后续出现的 bar，最旧一根也不会带入窗外价格。读头按固定逆变换换回本合约原始报价。窗首四价全部计分。跨度、跳数和形态分周期评，所有对照共享相同报价信息。遮挡视图先盖原始字段再算所有依赖，包括受影响的跳空。

**能力与代价。** 同一参数版本下，每根的 $u_i$ 在两次状态里必须相同，训练时重叠部分复用同一干净写入值。编码器可以从当前原始窗口重算两端摘要。若要求逐根增量求和，需要源数据中将退出的那根或编码侧缓存的 $u_{t-512}$。两个解码头都无法访问这些数据，缓存和全局主干计算开销另计。可证明的是地址和新写入向量可分辨。每组 16 根的不同走势可能有相近甚至相同的摘要，远端四价、微小峰谷与误报要靠末端单状态的行情还原评分。滚动跨过第 512 根的成对状态也要在同一稳定坐标上学习，两个读法仍按原规则分摊当根的四价权重。在 1,056 根合成整数向量上逐项核过 544 次进出、409,856 个合法历史地址及新写入向量的分离。该核对只涉及地址和加减算术。

跨越首次满窗时，两次输入分别是第 1～512 根和第 2～513 根，联合涉及 513 根，各状态只看自己的最多 512 根。同一段内异位切窗保留地址相位。对不同窗比较形态相似度时，可用全局表示 $g_t$ 的投影，避免直接比较游标和装有不同历史位置的物理槽。还原则按各状态自己的游标读取，峰谷的评分也覆盖跨固定组边界的三根。

<a name="one-state-lag-200"></a>

**用真实行情说明一个状态如何回答“往回第 200 根”。** 取官方主力映射切换至 CFFEX.IC1906 后的首 512 根真实月份合约分钟线。北京时间 2019-05-16 09:30 至 2019-05-20 10:01，时间均为 bar 起始时刻。已对照交易日映射及逐分钟时段，512 根均有成交，四价有效。最新一根的回看距离为 0。回看 200 对应窗内第 312 根，即 2019-05-17 10:41。原始报价为开 4943.0、高 4947.0、低 4941.2、收 4943.0。这是真值。该新架构还没有可用于这段行情的权重或模型报价。

一个具体的候选读法是输入和读回共用四组价格权重。令 $y_i$ 为固定坐标下经训练期尺度标准化的对数收盘、带符号实体和两条影线。价格输入分支用可学习矩阵 $E$ 将 4 项投影到 222 维，再融合其余同根信息。逐 bar 写入网络、组内各位置的 $W_r$、全局主干和 $E$ 都通过同一批次的误差学习。全状态中只给游标和 33 个组内根数指定记账含义，余下 734 个数由编码器从行情生成。物理分组及按组求和约束编码器能使用的空间。

在这个例子中，游标 511 减 200 得 311，取槽 19、组内位置 7，按日常计数为第 20 组的第 8 根。取该槽的两组 8 维和，除以有效根数，得到 16 个数。组内位置 $r$ 使用 16 阶 Walsh–Hadamard 矩阵的第 $r$ 行作固定正负号，将这 16 个数逐项保留或变号。全局 206 维按回看距离 $k$ 做固定的两两旋转，可用角度 $k\,10000^{-2j/206}$，$j=0,\dots,102$。拼成 222 维 $v$ 后，$\hat y=E^\top v$，即用输入端同一套已学习权重做四次乘加。反标准化后，约束两条对数影线非负并按实体、影线合成原价四价。相邻状态的任务也可使用同一矩阵，将完整差向量内计数加一槽的两组 8 维差和全局 206 维差直接拼为 222 维。两个任务分别取自己的公开输入。这个候选复用了学过的参数，独立报价网络的参数数为零。读者需要同版本的共享权重、固定尺度与回看距离。本窗专有的行情信息只能来自导出的状态。[输入输出权重共享的原始工作](https://aclanthology.org/E17-2025/)

若本例最高被读作 4945.0，则最高一项少 2.0 点。该误差经过四价合成和乘加传到共享权重，以及产生该槽与全局表示的网络。新窗口使用同一套训练后的权重，重新生成它自己的状态。固定读法仍有容量上限。手工压缩与学习压缩的实际差距须从相同字节、相同报价条件下的留出行情判断，本例仅核对真值、地址和读写维数。

下文保留此前的窗口首开锚、16 组相对距离摘要和对应损失推导，便于追溯问题。讨论固定地址候选时，组布局、输入价格参照、读回公式及窗首四价计分以本节为准。两个版本的性能均待验证。

#### 较早设计中的数据与价格坐标

- 价格和量仓均取自指定数据集的真实月份合约。在原始分钟时间轴划分训练、开发和独立留出，再各自聚合、切窗。每个粗栏按官方 mapping 的交易日及历史交易时段的固定边界取首开、最高、最低、末收，成交量求和，持仓取区间首末。只取完整闭合的周期栏，尾段不足单列。正常午休、隔夜的相邻关系按日历核实，开盘跳空保留。源端补齐平栏和未知缺失保留为质量记录，阻断跨界连续标签。换合约重新起段。登记窗口实际依赖的原分钟范围，同一段行情的多个聚合版本一起归入同一分区。
- 每个位置都有价格和当根对齐的量仓。价格用相对窗口首开的收盘位置、相对可靠前收的开盘跳幅、带符号实体、上下影。量仓用成交量、起末持仓及其变化。共同字段变换只在训练集拟合，首根前收项屏蔽。样本格式、两路投影、门控及查询均省去周期 ID、墙钟时间和按周期选取的参数。量价本身可以带有统计上的周期线索。
- 建议以本窗首根已知开盘价 $A=O_1$ 为一个公开报价锚。价格通道 $a_i=\log(C_i/A)$ 在每根收盘时已知。这个坐标允许直接读取某根的位置，无须累计此前几百次预测价差。已观测两端的价位可比，中间未观察的路径仍无真值。交付一个状态和一个公开锚，解码后用锚换回原报价。所有比较同享这个标量。
- **满窗资格有现实上限。** 已读 2,382 份月份 Parquet 的文件头，行数及文件大小逐一与封存清单相符。按 2,379 个完整交割月身份汇总，满足“512 × 周期分钟数”行的合约上限依次为 2,376、2,370、1,952、535 个，涉及 44、44、44、33 个品种。这个算术尚未扣除休市尾段、重复覆盖、无效栏或分区边界。小时线满窗至少需要 30,720 根原始分钟线。[逐文件清单](../../experiments/20261127_history_qualification_v1/reports/completed_months_20261127/source_index.json.gz)

<a name="single-period-architecture"></a>

#### 较早设计中每根 bar 怎样写入一个状态

```mermaid
flowchart TD
    X["每条样本 · 同合约同周期的 512 根 K 线"] --> T["一根一个位置 · 价格与同根量仓融合"]
    T --> H["RoPE 因果主干 · 全局注意力与局部有序卷积"]
    H --> G["256 维全局状态"]
    H --> M["16 组有时间顺序的细节 · 每组 32 维"]
    G --> Z["每次收盘的一个 768 维 embedding"]
    M --> Z
    Z --> D["查询往回第几根 · 解码价位、实体和影线"]
    Z -.-> U["训练时取相邻两个完整状态之差"]
    U -.-> N["差分读头还原新一根的四价"]
    D --> P["乘窗口首开锚 · 得到原价 OHLC"]
```

<a name="continuous-bar-input"></a>

**第一层注意力收到的内容。** 一根有效 bar 对应一个连续向量。以下两路在每个位置独立计算，在所有合约、位置和周期共用权重。$A$ 是本窗首根开盘，$C_{i-1}$ 是经日历核实的上一根收盘。

| 同根字段 | 连续数值 | 进入第一层前的建议尺寸 |
|---|---|---|
| 价格 | 收盘位置 $\log(C_i/A)$、跳空 $\log(O_i/C_{i-1})$、实体 $\log(C_i/O_i)$、上影 $\log(H_i/\max(O_i,C_i))$、下影 $\log(\min(O_i,C_i)/L_i)$ | 5 个数和 5 个有效位，共 10 维。留这 10 维，将同一输入送入两层全连接网络（10→128→246，中间用 SiLU），拼成 256 维。 |
| 量仓 | 对成交量、起持仓、末持仓分别取 $\log(1+x)$，净持仓变化取 $\operatorname{asinh}((OI_{\rm end}-OI_{\rm start})/s)$，$s>0$ 用训练部分确定 | 4 个数和 4 个有效位，共 8 维。同样留这 8 维，其余 120 维由小网络学习（8→64→120，中间用 SiLU），拼成 128 维。 |

数值各用训练集拟合的共同中心和正尺度做仿射变换，缺失填变换后的零并将对应有效位置零。真实零值保留有效位 1。首根缺少前收，仅屏蔽跳空。两路沿特征轴拼起来，得到 `[B,512,384]`。保留数值坐标使学习投影之前、之后的输入精度可以直接核查。第一层把这个序列投影成 6 个头的 Q、K、V，每头 64 维。RoPE 按位置 0～511 旋转各层的 Q、K，V 携带内容。两层小网络逐位置运算，因果注意力在这些 token 之间读取内容。解码历史时只开放最终状态。

| 环节 | 一份批次的张量与实际作用 |
|---|---|
| 一根 K 线对应一个位置 | 价格、量仓各自投影，把同一根的价格表示与成交、持仓表示融合为一个向量，得到 `[B,T,384]`，$T\le512$。 |
| 按先后读取行情 | 一种具体尺寸为 8 层、6 头、每头 64 维。因果注意力只读 $j\le i$。在查询和键上按 bar 序号旋转，点积为 $q_i^\top R_{j-i}k_j$。距离 10 在所有样本里都指相隔 10 根 bar。 |
| 全局与局部内容分工 | 共享的因果注意力读取可见前缀。门控混合两个残差分支，一个处理注意力汇集的上下文，另一个从最近 5 根原始量价投影做因果卷积，给急涨急跌和影线一条短路径。门只读当时可见的量价表示，两种分支的实际贡献待测。 |
| 压成一个可导出的向量 | 以 768 维为建议容量。全局部分 $g_t$ 占 256 维，另有 16 组、每组 32 维。各组分别对应距端点 0–31、32–63、…、480–511 根。将各位置隐藏状态投影成 32 维 $v_i$，写入 $m_s=\sum_{r=0}^{31}W_r v_{s-r}$，各 $W_r$ 为可学习的 $32\times32$ 矩阵。把 $g_t,m_t,m_{t-32},\ldots,m_{t-480}$ 拼成 $z_t$。同一有序卷积在所有组共享，正负权重随组内位置变化，允许区分先涨后跌和先跌后涨。 |

一遍因果前向产出 `[B,T,768]`。窗内第 20 根的状态只见前 20 根，完整窗末端才见 512 根。写入时屏蔽窗前位置，查询只落在已见有效地址。滚动使用时，每个满窗状态以当时最近 512 根重新编码为准。若用缓存，需验证移出旧数据并更换首开锚后与该定义一致。[RoFormer 位置编码原理](https://arxiv.org/html/2104.09864v5)

因果性有两个直接核验。推理模式下任意改写后缀，较早状态应保持一致。仅替换训练遮挡区域的真实值，遮挡视图与其状态也应保持一致。

#### 解码时只交出一个状态

要还原距端点 $k$ 根的 K 线，读头只拿 $z_t$ 和整数 $k$。以 $k=100$ 为例，读全局部分及第 4 组（从 1 数），查询组内第 5 个位置。历史隐藏向量、四价、上一根真收盘和真实块均值都留在读头外，各根可以并行生成。

价位头预测组内平均对数收盘 $\hat\mu$，细节头预测 32 个有符号残差 $w_r$，得到 $\hat a_r=\hat\mu+w_r-\bar w$。完整组才有均值监督。在完整组上，平均平方误差恰等于均价误差平方加上去均值形状的平均平方误差，因为交叉项为零。这使“整段价位对了多少”和“这个位置的起伏对了多少”可以分别核查。两项都由状态预测。

形态头预测带符号的实体 $b=\log(C/O)$ 及可取零的非负上下影 $u,l$。合成报价为 $\hat C=Ae^{\hat a}$，$\hat O=\hat C e^{-\hat b}$，$\hat H=\max(\hat O,\hat C)e^{\hat u}$，$\hat L=\min(\hat O,\hat C)e^{-\hat l}$。最高和最低自然包住开收，零影线、平收都能表达。末根的收盘也由模型给出。外给的首根开盘从可学习报价的命中分母剔除，首根其余三价另报。

#### 同一次权重更新怎样出题

| 任务 | 哪个状态回答什么 |
|---|---|
| 同一还原任务，查询当根 | 对干净序列中的每个合格位置 $t$，用 $D(z_t,0)$ 解码自己的 K 线。外给的首根开盘在所有查询里都排除于价格损失。 |
| 同一还原任务，查询过去 | 从同一干净前向取多个前缀端点，含满窗末端。用相同的 $D(z_t,k)$ 在 $1\le k<t$ 查询更早的 K 线，按距离分层抽块及跨块三根。在同一个状态实际画出的价格上监督价差、真平收与峰谷。 |
| 从相邻两个完整 embedding 的差还原新 bar | 同一次干净因果前向得到同窗、同锚的 $z_{t-1},z_t$。差分读头只取完整 768 维的 $z_t-z_{t-1}$，预测第 $t$ 根的开高低收。单状态读头同时从 $z_t$ 回读当根及历史。两头使用同一价格坐标，两个状态都接收差分损失的梯度。 |
| 历史遮挡 | 在另一份视图盖住中间的一段完整 bar，端点位于遮挡右侧，首开锚可见。先遮原字段，再重算全部派生量和有效位，包括下一根引用被遮收盘的开盘跳幅。用遮挡视图的端点状态补全，辅助头可用分位数损失表达多种可能路径。干净视图与遮挡视图各自编码。 |
| 当前描述和形态相似 | 有合格真值时，读最近 16、64、256 **根该周期 bar** 的涨跌、波动、回撤和量仓。在全局部分的一个小投影上另学形态相似度，依据同长度收盘路径去起点、按幅度归一后的距离给不重叠片段排序，平坦段单列。完整状态仍受原始价位和振幅监督。 |

<a name="prefix-reconstruction-loss"></a>

**前缀长度决定可出哪些题。** 第一个状态只画第 1 根，第二个状态分别画第 2、1 根。后者首次可以用自己画出的两根计算收盘差。第 3 个状态可查询第 3、2、1 根。每次查询都有一个状态、一个往回距离、一个真实目标。长度 512 的完整三角形有 131,328 个合法地址，距离 0 有 512 个，距离 511 只有 1 个。直接对所有地址求平均会让常见距离拿大部分权重。

同一份干净还原损失分别取“当根”的有效均值和四个历史距离档的有效均值，再以预定权重合成。抽块或三根出差分题时，每个 $(t,k)$ 的四价主损失只计一次。价差从同一 $z_t$ 的两笔报价算。设 $\hat a_{j|t}$ 是该状态还原的第 $j$ 根相对对数收盘，在 $2\le j\le t$ 的合格相邻对上监督 $\hat a_{j|t}-\hat a_{j-1|t}$ 与 $\log(C_j/C_{j-1})$ 的误差。这项单独按合格相邻对的数量归一。首根没有相邻对，首根收盘、高、低仍有真实标签。单独监督末端画出的相邻变化，可避免模型即使当场读得准，几百根后画出的路径却过平。

<a name="adjacent-and-history-joint-loss"></a>

**同一步里怎样分配第 2 根的四价权重。** 设 $H_1,H_2$ 是只给 $z_2$，分别还原第 1、2 根的误差。$D_2$ 是只给 $z_2-z_1$ 还原第 2 根的误差。各头都先合成四价，按同一个首开锚 $A=O_1$ 计算相对对数报价。每根误差是可学字段的平均 Huber 损失，误差按训练期固定的字段尺度换算。第 1 根计高、低、收，第 2 根计全部四价。两个头均不取真实前收作额外输入。

若此例两根各占一半，第 2 根的额度中分给差分头的比例为 $\alpha$，则这一项为 $L=\tfrac12 H_1+\tfrac12[(1-\alpha)H_2+\alpha D_2]$。例如 $\alpha=1/2$ 时，三项系数为 $1/2,1/4,1/4$。两次监督都生效，第 2 根合计仍为 $1/2$。直接把三笔误差各取 $1/3$ 会使第 2 根占 $2/3$。若先算两项任务的均值再各占一半，第 2 根会占 $1/4+1/2=3/4$。这里的等额分配用来说明记账规则，实际分配比例尚未锁定。两条误差来自不同输入，系数之和并不规定实际梯度的大小。

推广到任意前缀时，先按各周期与回看距离分配原有查询权重 $w_{t,k}$。对有合法相邻对的当根查询 $(t,0)$，单状态头取 $(1-\alpha)w_{t,0}$，差分头取 $\alpha w_{t,0}$。其他查询仍由单状态头取得整份 $w_{t,k}$。首根和跨无效边界的查询沿用各自单状态资格。一个真实 bar 若被多个较晚端点回读，新增差分头前后，它在所有已选查询中的四价系数之和相同。各任务损失汇合后反传一次、更新一次。差分头单报当根四价，历史记忆仍用一个末端状态评分。

单独监督相邻收盘的价差会漏掉整段平移，也无法确定盘中高低。保留直接四价和差值两种约束。若将来需要直接用差值作为读头的输出坐标，完整的 32 个对数收盘可等价地写成一个预测均值和 31 个相邻差。两根时，预测均值 $m$ 和变化 $d$，两根的位置就是 $m-d/2$、$m+d/2$。这说明差值要配价位，无须为历史读头提供真实前收。重参数化本身没有增加可表示的信息，本设计仍用同一组解码报价计算价位和价差损失。

完整 embedding 中的 16 组局部记忆会随端点移动。逐坐标相减同时包含新行情与旧内容移动的影响，差分头能从中读回多少由实际报价误差检验。以往四组 P2/P3 的局部题给了真实前收，收盘误差相对对照降低 11.1%～30.0%，四组单状态远端转折均未达到当时门槛。当前两头共同使用首开锚，旧成绩仅供解释任务差异。[原实验的输入条件与结果](../../experiments/20261203_adjacent_state_supervision_v1/reports/20261203_decision_fe91b012/review.md)

峰谷损失可以直接作用在画出来的价格上。取确定跳值的合约，以一跳为单位计算预测收盘的前一腿 $d_-$ 和后一腿 $d_+$。对两腿至少各一跳的真实峰取 $s=1$，谷取 $s=-1$，损失为 $[0.5-sd_-]_+ + [0.5+sd_+]_+$，其中 $[x]_+=\max(x,0)$。峰顶需要先上后下，谷底相反。上文的相邻价差项约束幅度，真实平收的目标为零。这样两腿方向、平收和幅度都约束同一条输出曲线。三根须在端点前全部闭合。

这些题都由已发生行情自动给标签。每次更新汇合干净与遮挡视图、各周期有资格的样本和各任务梯度，只做一次优化器更新。先在任务内部按有效字段、周期和回看距离归一，再加权，干净状态的逐根及历史报价是主目标。训练抽历史地址，完整评测再展开 512 个位置，以控制 24 GiB 设备上的开销。损失权重、峰值显存及吞吐仍待核实。逐时间点表征和遮挡后逐点重建各有原始研究可借鉴。本设计对单向可见范围和单状态解码另作了约束。[TS2Vec](https://arxiv.org/abs/2106.10466) · [Ti-MAE](https://arxiv.org/abs/2301.08871)

#### 只用 K 线判定历史保留

1. **两份成绩单。** 第一份用各自的 $z_i$ 当场画各自的 bar，检验逐根写入。第二份只交完整窗的 $z_{512}$，让它画出已发生的整段。回看距离按 0、1–16、17–64、65–256、257–511 根分开，各周期只评本周期四价。另将同一根合格的真实 bar 分别放在多个回看距离，比较误差和同锚基线。小时线内部的分钟顺序没有作为输入。
2. **价位、起伏与误报一起看。** 逐价报跳数误差和尾部、四价同时在一跳内的比例。严格收盘峰谷须三根有效相邻 bar，在原位置、同方向命中。联合指标以真实峰谷为分母，还要求中心四价全准至一跳。另报转折精确率、真实平收被画成波动的比例及块边界结果。评分从最终合成价格取得。一跳内按未取整报价与真价的绝对误差判断。逐根方向、峰谷和平收先把各收盘舍入最近合法报价，正好半跳统一向高价取整。逐跳指标限可核实最小变动价位的样本，其他合格价格可列基点误差，分别公开分母。
3. **同题对照。** 平线基准、同字节线性压缩、普通因果 RoPE 编码器共享窗口、价格锚及查询条件。比较模型时配平任务、样本、训练和读出机会，报告实际算力。再做一个容易解释的容量参照，把 512 个数直接留给收盘，余下 256 个编码实体和影线。这说明为什么只看收盘峰谷容易高估四价能力。另保留原锚和查询，把状态换成同品种、同周期、不重叠且波动相近的另一段状态，检验原状态对本段行情的实际贡献。
4. **结论的单位是“哪个周期的哪段历史”。** 按原始市场时间分块做配对区间。跨周期衍生行情和两个种子都不重复计作独立市场。独立留出只确认已锁定的口径。近端准、远端未过，就只报告已验证的距离。远端通过须同时改善同条件下的四价和同位峰谷联合结果，控制假峰谷、平收假波动及近端退化。实用改善幅度和容差须结合独立块支持预先锁定。

上一轮诊断中，在相同行情上给对位置的分钟隐藏向量，比将其错位多找到 2,645～4,668 个真实峰谷，也观察到原模型与新读头间的平收误报上升。这为保留地址、同时盯住误报提供了项目依据。金融 K 线的序列预训练已有 Kronos 等工作。本设计要证明的研究增量，是相同状态字节和读出条件下，能在多远处同时保存四价、形态与发生位置。[本项目的分钟诊断](../../experiments/20261206_minute_turn_localization_v1/reports/20261206_development_30ba455e/review.md) · [Kronos 原论文](https://arxiv.org/abs/2508.02739)

</details>

<details>
<summary>展开 P2、P3、MoE 各轮数据、架构、预算和实测回执</summary>

<a name="current-review"></a>

## 既有实验、证据和当时的路线

下方关于四个输入视图、只还原最近 64 根分钟线、P2/P3 及旧 MoE 预算的文字和图，均属于相应实验。新的输入、训练和评价以[同周期序列设计](#single-period-sequence)为准。

<a name="moe-minute-memory"></a>

**上一轮 MoE 的最后运行回执。** 双种子、四组的预检通过，种子 42 原配方最近已报告到 16,580 步。随后用户提出停止这条训练线，远端是否已退出、是否产出末步结果尚无回执。原冻结判据仍归属该实验。[八路实验记录](../../experiments/20261206_moe_minute_memory_v1/README.md) · [门槛与停止条件](../../experiments/20261206_moe_minute_memory_v1/DECISION.md)

**逐行复审核对了什么。** 两个种子各自的父包身份已对上，四组共用按全局步号取题的代码。用 91 份原始合约文件复核了 512 个锚和全部历史四价。远端按第 33～64 根交易分钟栏计数，其中 2,609 个真峰谷距当前超过 64 个自然分钟。随后 AutoDL 已通过这项开训前回放。[开训前配对审查](../../experiments/20261206_moe_minute_memory_v1/reports/20261206_pairing_audit_742a334/review.md)

**上一轮评分的边界。** 该轮末步判据只检验最近 64 根一分钟线。另从原行情复核，512 个开发端点中分别有 445、352、271 个能在所有更细周期显式输入之前找到至少 8 根有效的 5、15、60 分钟栏，可供冻结状态后检查较早历史。[出题资格与判读方法](../../experiments/20261206_moe_minute_memory_v1/reports/20261206_multiscale_support/review.md)

**此前讨论过的分钟主输入设想。** 12 月 7 日已明确任一支持周期都可独立训练和使用。同一批 512 个开发端点，显式多周期历史按分钟栏展开的跨度中位数为 3,166 根。比较时需同时配平来源时段、训练预算与评测输入。[数据复算与比较设计](../../experiments/20261206_moe_minute_memory_v1/reports/20261206_minute_sequence_scope/review.md)

<a name="moe-continuation"></a>

**已结案 · 两份 MoE 各自续训到 16,384 步。** 相对自己的 8,192 步，种子 42、43 分别多画准 547、853 根四价。单根振幅误差均下降，有幅度的块内转折分别多命中 38、35 个；块内峰谷总命中分别减少 2、52 个。11 个合格周中两项同时改善分别为 6、2 周。按原判据记录为部分改善，保留新末步作为研究参照，同配方追加到此停止。独立留出继续封存。[续训结果与误差分解](../../experiments/20261206_moe_continuation_v1/reports/20261206_development_146b96d1/review.md) · [预定判据](../../experiments/20261206_moe_continuation_v1/README.md)

| 已验证的能力 | 成立的条件 | 对下一步设计的意义 |
|---|---|---|
| 相邻状态的变化有助于还原刚发生的一根。 | 有前后两个状态和真实前收，四份模型的高、低、收误差都下降。换成从末端单一状态回读几十分钟前的转折，收益很小。 | 保留局部变化监督的依据，同时检验这次变化经过后续分钟后还能否读出。[差分对照](../../experiments/20261203_adjacent_state_supervision_v1/reports/20261203_decision_fe91b012/review.md) |
| 新一代编码器在单根振幅上已有实测进步。 | 普通编码器和 MoE 两个种子都把最高与最低的价差估得更准。MoE 在 12 个开发周里逐周优于对应 P3。这是开发集上的分项发现。 | 单根形状与整段价位可分别积累证据；这次比较无法单独归功于专家路由。[逐根误差](../../experiments/20261205_kline_embedding_v2/reports/20261206_development_4c2781a3/review.md) |
| 对应分钟的隐藏向量能帮助定位真实峰谷。 | 用同一个诊断读头，分钟向量对齐相对错位时，P3 和 MoE 的四份权重均多中且少误报。额外开放了 64 个向量，相对原模型仍画出过多假波动。 | 逐分钟表示可以作为检验压缩过程的参照。当前只从 768 维状态读的模型与这个参照仍有差距。[冻结权重对照](../../experiments/20261206_minute_turn_localization_v1/reports/20261206_development_30ba455e/review.md) |

原有 16 个局部槽保留了四分钟组的先后。新设计要检验的是同一组内每根各自写入固定坐标后，能否在半小时前的准确分钟读出峰谷。用相同解码器结构和相同训练地址衡量该改变。

<a name="minute-turn-localization"></a>

### 已结案 · 分钟转折在汇总还是读出时变弱

固定 P3 和 MoE 两个种子的八个诊断读头已跑完。读头获得对应分钟的内部表示后，比同一表示错位时多命中 2,645～4,668 个块内真峰谷，四份均少误报。只读 768 维状态时，使用正确行情比换入同品种另一段行情仅多命中 154～316 个。对齐分钟的读头相对原模型仍多报 2,794～4,099 个块内假峰谷，也频繁把平收画成波动。按事前保护线，两种架构均以归因证据不足结案，保留固定 P3 作价位参照。此轮冻结诊断结束，独立留出继续封存。[配对结果与停止依据](../../experiments/20261206_minute_turn_localization_v1/reports/20261206_development_30ba455e/review.md) · [冻结判据](../../experiments/20261206_minute_turn_localization_v1/README.md) · [原输出的时间位置对照](../../experiments/20261206_minute_turn_localization_v1/reports/output_timing/review.md)

<a name="kline-embedding-design"></a>

### 已结案 · 一个 768 维状态能否把每根 K 线与峰谷画准

同一份状态概括多周期价量，用 16 个局部槽保留过去 64 分钟，再从状态、当前收盘锚和公开时间地址读出四价。每次更新同时学习历史还原、相邻变化、同端点相似、遮挡补全与当前描述。[设计与张量维度](kline_embedding/README.md) · [架构图](kline_embedding/architecture.svg)

**上一版未开训，四路均使用修复版从零训练。** 峰谷画反时，转折损失已能把中间收盘往正确方向推。每道题先核实地址资格，再按品种、合约、月份均衡取样。预检使用正式种子 42 的前两步题目。开发报告另外列出同刻峰谷且中心四价准确的根数；远近分档覆盖全部 11,904 个真转折。固定 P3 的两次联合命中为 52、57 个。[原复审](../../experiments/20261205_kline_embedding_v1/reports/20261205_postrelease_audit/review.md) · [修复证据](../../experiments/20261205_kline_embedding_v2/reports/prescore/review.md)

**四路末步评测完成，保留固定 P3。** 普通编码器和 MoE 各完成两个种子、每路 8,192 步。MoE 比固定 P3 分别多画准 136 根、少画准 736 根，两个新模型均未达替换门槛。新配方对单根最高与最低的价差估计更准，但对相邻分钟真实涨跌的还原偏弱。本轮结案，独立留出仍封存。[开发复盘与口径](../../experiments/20261205_kline_embedding_v2/reports/20261206_development_4c2781a3/review.md) · [预定验收条件](../../experiments/20261205_kline_embedding_v2/DECISION.md)

<a name="block-experts"></a>

### 已完成的参照 · 保留 P3 固定各半方案，独立确认历史价位

双种子、固定各半与动态门控四路已完成，每路 2,048 步。每次只从一个 P3 状态读回最近 64 根历史分钟线。在 512 段相同行情上，固定方案把每 16 根的平均价位误差由 9.50、9.61 bp 降到 8.31、8.26 bp。相对原 P3，块内峰谷净增 34、51 个，误报也净增 170、307 个。按预定用途保留这套价位重建方案。逐分钟转折仍只能命中约 11%～12%。[开发结案与实盘图](../../experiments/20261203_block_detail_experts_v1/reports/20261205_decision_1770d9ef/review.md)

动态门控相对固定各半只净增 −21、+4 个块内命中，双种子门槛各为 +540。把同一门控模型的权重按块龄取常数后，动态读取的净优势为 0、−1，门槛为 +108。停止这份门控配方。下一步用独立留出行情确认冻结的固定方案；四份整包已有机内恢复回执，离机验 SHA 待完成。没有续训排队。[预先锁定的决定](../../experiments/20261203_block_detail_experts_v1/DECISION.md) · [逐根复算](../../experiments/20261203_block_detail_experts_v1/reports/20261205_decision_1770d9ef/verification.json)

逐根还原的瓶颈已定位到神经编码和读取这一段。在同一面板上，从编码器可见输入和当前收盘锚直接算回全部 32,768 根；只给固定模型补足真实逐分钟收盘，四价均在一跳以内的分钟仍只有约 18%。建议另以同一读头交叉比较“只读末端状态或可读分钟表示”和“原目标或逐根目标”，尚未开训。保留既定价位独立确认。[误差拆解与下一轮判别方法](../../experiments/20261203_block_detail_experts_v1/reports/20261205_minute_bottleneck/review.md)

<a name="adjacent-state"></a>

### 已结案 · 逐分钟写入的变化，过了几十分钟还能否读回

四份父模型分别完成有、无差分梯度的两路继续训练。对 512 对相邻验证分钟，实验路还原刚发生的 bar 时，四组的最高、最低和收盘误差均下降，其中收盘误差相对同预算对照下降 11.1%～30.0%。开盘直接由前收给定。

实际只给最后一个状态时，完整历史比对照多命中的同刻峰谷，P2 两次为 2、7 个，P3 两次为 1、4 个，事前门槛为 596 个。距当前 33～64 根的部分，四组最多多命中 16 个，门槛为 174 个。P2 种子 43 的当前实体误差还越过保护线。本配方按预算结束，局部回读作为独立发现留存；暂无新训练排队。[结案与证据](../../experiments/20261203_adjacent_state_supervision_v1/reports/20261203_decision_fe91b012/review.md) · [封存判据](../../experiments/20261203_adjacent_state_supervision_v1/DECISION.md)

<a name="frozen-readout"></a>

### 已结案 · 固定 P2、P3 状态，比较两种分钟读法

四份冻结状态各配两个新读头，八个读头均完成 2,048 步。同一组 11,904 个真实峰谷上，整段读相对逐根读在 P2 两次多画对 5 个、少画对 24 个，在 P3 两次少画对 13 个、多画对 47 个。四组均低于预设的 596 个增益。本轮按约定结束。[逐组命中、误报与归档回执](../../experiments/20261203_frozen_readout_v1/reports/20261203_decision_ce7888b7/review.md)

P3 两个种子用原头、逐根头、整段头都过了本批 512 段的四道基础门槛；P2 的波幅和分钟方向仍未过。终期与预留品种继续保留。此后获准开展上面的相邻状态差分监督对照。[开训前的判据](../../experiments/20261203_frozen_readout_v1/DECISION.md)

### 截至 2026 年 12 月 3 日，已经做完什么

**近期重建实验已完成，按事前约定止于 5,000 步。** 八组从零训练到 3,000 步；加强逐根监督的四组继续到上限，总计 32,000 次更新。在 119 段完整验证行情中，P2 两个种子均过价位和走势相关，波幅仍偏小。P3 两个种子额外通过波幅门槛，分钟涨跌平均召回为 59.92%、59.22%，均低于 60%。两种架构均保留为研究结果。现已复算全量分钟转折和完整五分钟查询，独立验收仍待启动。[本轮复核与两组实价对照图](../../experiments/20261202_reconstruction_fidelity_v1/reports/20261203_validation_607e010f/review.md)

**时间尺度已复查。** 输入有 1、5、15、60 分钟四档，基础训练也回读四档；本轮加强监督与四道门槛聚焦最近 64 根一分钟线。119 段的 7,616 根原始四价都能用编码前的一分钟特征加当前收盘重算。P3 固定校正能改善波幅，但在 76.2% 的已评分钟涨跌上保持初步读出的方向。全量复算已量出分钟转折失误与同段五分钟的两种读法之差。[时间尺度审计与优化顺序](../../experiments/20261202_reconstruction_fidelity_v1/reports/20261203_multiscale_audit/review.md)

**全量转折与五分钟一致性已核完。** 119 段历史有 2,712 个真实峰谷，要求在同一分钟画对两边方向时，P2 两次命中 67、115 个，P3 命中 338、326 个。对 1,428 个完整五分钟查询，四个运行的分钟聚合在开高低收各项平均都比直接查询准确。完整近端五分钟宜由分钟重建聚合。据此开展的冻结状态读头对照现已结案。[全量结果与同段图](../../experiments/20261202_reconstruction_fidelity_v1/reports/20261203_full_turns_8a8bb933/review.md)

<a name="reconstruction-first"></a>

**按价格成分分工有离线证据。** 在 5,000 步的同一批 119 段中，每 16 根采用 P2 的预测均值和 P3 的段内起伏，收盘均方根误差比 P3 降低 7.8%、12.6%，但两个种子分别净增 73、72 个假峰谷。整段硬选一套既有模型即使事后看真值，也至多多命中 12、11 个真实峰谷。两份状态共 1,536 维，当前以页首的单状态实验检验该分工。[组合证据与可用范围](../../experiments/20261202_reconstruction_fidelity_v1/reports/20261203_level_shape_mix_8a8bb933/review.md)

**P2、P3 的误差分解。** 对上述 119 段逐块复算，P3 显式保存的两项粗走势占块内真实对数收盘起伏平方和的比例，中位数为 51.7%。两次训练均是 P3 的段内走势更准、P2 的 16 根平均对数价位更准。固定校正只消除两个方向的误差，逐分钟反转需另看同刻峰谷。[分解方法与四份模型的实测误差](../../experiments/20261202_reconstruction_fidelity_v1/reports/20261203_shape_error_8a8bb933/review.md)

**上一轮优先解决的问题是让 P2 和 P3 各自还原同一段真实行情。** 先用两种状态各自重建过去 64 根一分钟 K 线，分别检验价位、波幅和转折。两种模型都达标后再推进表示选型和下游用途。上一轮的相对选型保留作历史记录，当时暂缓融合。

1. **已有起点。** 对 121 段完整的开发行情，两个种子的 P2 重建收盘跨度占真实跨度的中位数为 7.8%、12.0%，P3 为 58.2%、59.3%。收盘曲线相关系数中位数分别为 0.052、0.063 和 0.695、0.681。P3 已能还原部分走势，两者都需要改善分钟细节。[同图对照](../../experiments/20261202_state_allocation_v6/reports/20261202_paired_price_baseline/same-paths.png) · [同口径基线](../../experiments/20261202_state_allocation_v6/reports/20261202_paired_price_baseline/review.md)。P3 原读头已画出真实收盘跨度的 38%～44%，固定摘要校正后为 58%～59%；两个阶段均使用完整 P3 状态。[同段校正前后复算](../../experiments/20261202_state_allocation_v6/reports/20261202_paired_price_baseline/before_and_after_shape.json)
2. **P2、P3 各自从零训练，比较训练时间与训练信号。** 每种架构使用种子 42、43，各从随机初始化建立原损失和加强走势监督两个运行，同架构同种子的两套配方初始参数 SHA 必须相同。两臂都从第 1 步混训回读、填空、描述。第 0 步出图，两套配方均训练至第 3,000 步；原损失与新增监督用相同训练地址及学习率曲线。旧权重只作历史成绩出处，本轮初始模型、解码器、优化器及随机状态从零建立。[独立实验与 AutoDL 命令](../../experiments/20261202_reconstruction_fidelity_v1/README.md)
3. **增加的训练项。** 每道回读题同时查询前 64 个一分钟槽的合格位置。额外损失由四价相对锚点的对数误差占一半，1 分钟、4 分钟收盘变化误差各占四分之一；三个分项均使用训练区固定尺度后的 Smooth L1。差分从同一解码器还原的两个收盘计算，跨度中每一分钟都须钟表连续、报价合格且同段。当前收盘不进入新项。各分项先在每个端点内平均，无支持的分项记零，按原 32 道回读题平均，再以系数 1 加到原三任务总损失。这样能分别检验模型是否画对价位、转折位置与连续涨落。新增计算的设备成本在预检中量出。
4. **两种子、两架构，共用一把尺。** 近期走势的首道研究门槛由本轮提出。每份模型单独满足全部条件：开、高、低、收四项的平均绝对相对误差各比恒填当前价低至少 30%；至少 70% 的非平窗口重建收盘跨度达到真值的 70%～130%；逐窗收盘相关系数中位数至少 0.80；相邻真实上涨、下跌的两类平均召回至少 60%。另守住原能力，同臂同种子在同一验证分区的历史综合误差、遮挡误差、描述平均误差、当前实体和上下影线误差各最多比本轮同臂同种子原配方的第 1,000 步恶化 10%。按同一批题报告 1/5/15/60 分钟全窗口和困难样本；最近 64 根的通过仅支持这一个范围。
5. **看图、选择、停止。** 已固定 2022 年第四季度的 128 道验证题，119 段合格，最先四个合格地址固定画图。随机初始化第 0 步先出图，之后每 500 步在同一面板出图和计分。第 3,000 步若任一配方让四份模型全部达线并守住原能力，就冻结该配方，双双通过时优先原损失。否则在守住原能力的配方中，先选最弱一份模型通过门槛条数更多者，再比最差四价误差与恒价误差的比值，仍相同取原配方，四份统一延至总第 5,000 步。若两套均越过原能力保护线，当场停止。到上限仍有任一份未过，记录哪一项失效并结束这轮。选定检查点后再用后期和预留品种分别作一次独立确认，按市场时间块报区间与覆盖。独立确认合格前保留研究结论。[验证地址清单](../../experiments/20261202_state_allocation_v6/reports/20261202_paired_price_baseline/validation-addresses.json)

四价误差先在端点内取平均，再跨端点等权；零分母保持不可判。跨度及相关只对真实收盘有跨度的窗口定义，真值有起伏而输出恒平的相关记零。上涨、下跌分别汇总钟表连续且真值有变动的相邻分钟；重建恒平在两类均记错。输出无效、合法四价关系破坏、真值分母减少或任一保护项无法核实，均不签发通过。独立确认按后期与预留品种分别列出这四条门槛，覆盖不足时仅报告已验证范围。

从第 1 步开始抽样。前 250 步线性预热至 0.0002，之后沿同一余弦曲线在总第 5,000 步降到 0.00002。第 3,000 步先比较八个从零运行的模型，必要时入选配方四份继续至第 5,000 步，总更新最多 32,000 次。为定位平线机制，每次验证另在 26 对同品种异合约行情上交换学习坐标，P3 保留本段固定摘要，报告与正确配对的差距。首轮 128 道开发题复算中，近 64 根一分钟收盘与相邻变化的回读系数占比平均 11.5%。用户已在 AutoDL 完成本轮；以下链接保留发布前的审计依据。[原损失的权重核对](../../experiments/20261202_reconstruction_fidelity_v1/reports/prescore/loss_audit.json) · [发布前复查](../../experiments/20261202_reconstruction_fidelity_v1/reports/prescore/review.md)

**首轮四次主训练的历史选型结果。** 当时按预定规则保留 P2 作开发参照。 P3 在两个种子上都降低了历史综合误差和当前描述平均误差，但最近 16 个分钟槽的收盘价误差分别上升 19.4% 和 14.7%，波动率与区间成交量也超过事前容许退化。历史主误差的两个市场分块区间均跨零。同规格新读头在 128 道历史题上的 P3 误差仍低 12.6% 和 14.2%。过去 64 分钟方向题中，四个模型的描述读头都将全部 384 例判作方向不明显。冻结评测包已离机校验；四份主模型末步权重与该包匹配，主模型整包仍待服务器回执对账。[离机复核与逐例结果](../../experiments/20261202_state_allocation_v6/reports/20261202_off_instance_e5cd957b5a23/review.md) · [冻结阶段回执](../../experiments/20261202_state_allocation_v6/reports/20261202_frozen_6f43dcd22a1ba68e/review.md) · [开发集结果复核](../../experiments/20261202_state_allocation_v6/reports/20261202_paired_070a01deef5b/review.md)

**误差发生在哪一层。** 两个种子各 5,333 道 64 分钟描述题，实际强涨跌分别只有 3、6 道。冻结读头的 341 道拟合题全部为方向不明显。相同的编码前可见输入能算对两张方向表的全部真值。P3 固定校正改善近期收盘，但无法移动块均值，并在四根一段的交界处增加相邻价差误差。波动率差距对读头和少数高波动窗口敏感。开发参照继续保留 P2，若推进判向，先隔离拟合样本覆盖的作用。[根因复核及停止条件](../../experiments/20261202_state_allocation_v6/reports/20261202_mechanism_review/review.md)

**训练预算的边界。** 四次主训练均在第 1,000 步达到各自在十次监测中的最低历史误差。最后 200 步历史误差再降 0.51%～1.22%，当前描述误差再降 2.22%～5.05%。十次验证中 P3 的近期收盘误差始终高于同种子的 P2。当前选型只对已测预算成立。[训练后段及可验证的结论](../../experiments/20261202_state_allocation_v6/reports/20261202_training_budget_review/review.md)

**此前单独检查过 P2 画回的历史。** 已用两次 P2 训练保存的报价与 128 段真实行情逐根对照。最近 64 根一分钟收盘全部有真值的 121 段中，两次训练的重建跨度都逐段偏小，每段重建跨度占真实跨度的比例中位数分别为 7.8%、12.0%。相邻分钟真实上涨或下跌时，重建方向一致率分别为 49.9%、50.7%。当时提出过固定 P2 换历史读头。这项定位手段留备查，当前先按两种模型各自的重建质量推进。[交互查看 128 段](../../experiments/20261202_state_allocation_v6/reports/20261202_p2_price_gallery/p2-kline.html) · [图例、口径与后续判断](../../experiments/20261202_state_allocation_v6/reports/20261202_p2_price_gallery/review.md)

**首轮曾暂缓双模型融合。** 同一段最近 16 根一分钟收盘，取 P2 的平均价位和 P3 的逐根起伏，125 个完整端点上比 P2 的收盘绝对误差分别低 8.5%、6.8%。放回整条路径后，综合误差仍略高于 P3。这项双模型输出的事后复算保留作研究记录。[组合诊断与单状态建议](../../experiments/20261202_state_allocation_v6/reports/20261202_combining_level_and_shape/review.md)

**此前首轮选型实验的训练设计。** 研究仍比较相同 768 维预算下的历史回读和当前描述。P2 全部由网络学习，P3 用 160 维存已知行情、608 维学习其余内容。两臂从头各跑两个种子，混训题、配额和预算一致。已上传的原始行情和 Python 环境可继续用，v6 在独立目录生成缓存并实测 GPU 吞吐。[一键启动](../../experiments/20261202_state_allocation_v6/README.md) · [本次审计](../../experiments/20261202_state_allocation_v6/reports/prescore/review.md)

**开训期间的代码审计，针对固定提交 `9d5d5ae`。** 本次从原始文件重建后，19,056 个数组、全部训练尺度和封存的开发题逐项一致。15 和 60 分钟输入的滚动波动尺度在本库始终使用固定后备值。P3 的 160 个固定位置中，一分钟最远组的五个坐标恒为零。开发选型可继续，逐根报价、填空和涨跌识别分别用自己的明细判断。配对成绩已收到，逐次设备回执及离机备份仍待核。[运行期间的全面审计](../../experiments/20261202_state_allocation_v6/reports/20261202_route_code_audit/review.md)

**四次跑完怎样决定。** 旧评测按 18 周成块只有 6 段含题，原定最低覆盖为 8 段。现在从 2023 年初起保留行情用于选型。事前锁定的 512 份题按 9 周、18 周分组，分别有 20、10 个完整时段能计算全部指标。两个种子共同支持 P3 历史改善、描述和受保护细节都过线，就换用 P3。完整比较未达替换条件，就保留 P2 作为下一阶段参照。数据身份或数值失效则复核同一批权重。两张涨跌表各有真实的上行、下行和方向不明显样本。开发选型已完成，方向识别表现和最终用途仍须各自核验。[逐例与逐块覆盖](../../experiments/20261202_state_allocation_v6/configs/selection_design.json) · [判据](../../experiments/20261202_state_allocation_v6/reports/prescore/review.md)

**此前 v4 已于 12 月 2 日在 AutoDL 通过预检。** 44 个品种完成准备，P2、P3 在相同样本上各完成一次三任务联合更新，保存后恢复的状态和价格读数一致。预检包已下载到 Mac，整包 SHA-256 和空目录解包后的 40 个文件均通过校验。[离机回执](../../experiments/20261130_state_allocation_v4/reports/preflight-57fadd44498a/off_instance_verification.json)。当时尚待修订的问题已在 v5 处理。[用户提供的终端回执摘要](../../experiments/20261130_state_allocation_v4/reports/preflight-57fadd44498a/console_summary.json)

**11 月 30 日逐行复审后的首跑决定。** 六层编码器、历史解码器和同一步三任务对上了方案。当时的 v4 代码把已核实的正常隔夜留作原价监督，却没有把该边界的前收至今开价比送入模型；已知价位的判定也遗漏了粗细栏共用开盘的路径。建议正式长训前一次修订跨段输入及两臂读头的配对初始化，同时补齐评测的共同分母、失败标记、逐例证据和事前统计规则。当时批准先做独立设备预检。下表为各次发布的历史记录。[源码逐行复审及数学反例](../../experiments/20261130_state_allocation_v4/reports/20261130_source_readthrough/review.md) · [上轮复审及实测证据](../../experiments/20261130_state_allocation_v4/reports/20261130_plan_conformance/review.md)

| 时间与状态 | 已经交付的工作 |
|---|---|
| **11 月 24 日 · 完成原始数据盘点** | 按文件登记月份合约的来源、行数、时间和哈希，得到后来逐批核对的基准。[逐文件盘点摘要](../../experiments/20261124_minute_audit_v1/reports/20261124/summary.json) |
| **11 月 25–27 日 · 写成首批模型与评测方案** | 把新实验与旧研究分开，写清两种 768 维状态的架构、同一步混训的三项任务，以及冻结后怎样验收。[模型总图](#model-architecture) · [同一步混训](#training-tasks) |
| **11 月 27 日 · 完成已下载月份合约的资格核对** | 核对 44 个品种、2,382 份文件。已给每个收盘时刻标出能回读的原价区间、能否验证方向和高低收盘先后，并用另一套程序从原价复算标签。[本批报告](../../experiments/20261127_history_qualification_v1/reports/completed_months_20261127/qualification.md) |
| **11 月 27 日 · 划出各用途的样本初表** | 已用封存的分钟索引分开核对价格、方向、自然顺序与完整 18 项描述。严格口径下，白银、黄金、原油有完整描述样本，五个预留品种均为零。这直接限制了首批能承诺的用途。[样本范围与缺口](#next-deliverable) |
| **11 月 27 日 · 首批训练代码发布** | P2/P3 的同一步三任务更新、原始月份数据准备、开发评测、冻结读头及恢复导出在同一版本。真实模型由用户在 AutoDL 运行。[首批训练实验与 AutoDL 命令](../../experiments/20261127_state_allocation_v1/README.md) |
| **11 月 27 日 · 发布版本跑通完整月份的数据准备** | 用正式入口从 2,382 份原始月份行情文件重建训练输入和尺度。完整描述与顺序两项资格逐文件、逐分区和原封存索引吻合。旧规则计入源端补齐平栏，拟合期曾计得 450,142 个完整描述端点。这一分母由 11 月 29 日的 v2 取代。[数据准备回执](../../experiments/20261127_state_allocation_v1/reports/20261127_cpu_preparation/verification.json) |
| **11 月 29 日 · 最终数据交接与 v2** | 从原始月份文件剔除补齐平栏的价量和跨界标签，夜盘按官方交易日落位，重算共同样本池。该次发布的 [运行说明](../../experiments/20261129_state_allocation_v2/README.md)。[分品种和分区复算](../../experiments/20261129_state_allocation_v2/reports/final_download_20261129/verification.json) |

**11 月 29 日已完成三个训练设计改动。** 16、64、256 分钟描述各用自己的真值，拟合期可用端点分别为 26,109,598、18,774,489、329,169。前两档覆盖 39 个拟合品种，长档限于 ag、au、sc。P3 已把小时线的 20 维用于四根已收盘小时栏。开发期已锁下行、上行和方向不明显各 128 个真值。[开训前核验](../../experiments/20261129_state_allocation_v3/reports/prescore/review.md) · [固定的 384 个开发样本](../../experiments/20261129_state_allocation_v3/configs/direction_panel.json) · [AutoDL 一条命令启动](../../experiments/20261202_state_allocation_v6/README.md)

**首批要作的选择是同样的 768 维怎样分配。** 比较 P2 的全学习状态和 P3 的固定事实加学习状态。当前实验在共同的月份原始单位上测相对表现。面向具体用途的报价和量仓精度承诺，需要按合约及历史日期核清单位、事前锁定容差，并在独立留出确认。[首批实验怎样结束](#first-batch-decision)

**11 月 30 日的数据复核。** 当次重新校验全部月份、主连时钟及映射的 SHA，并运行封存的独立 CPU 资格核对，得到与 v3 原回执逐字节相同的结果。在 39 个拟合品种各选一份训练期文件，另核对完整粗栏、屏蔽栏及小时短尾的聚合算术，抽查通过。该次复核的对象是首次支持分期限混训的代码。研究范围已可进入用户操作的 CUDA 预检；历史计量口径、当时可选合约、绝对用途误差和独立验收仍保留边界，不据此承诺实盘能力。[本轮复核回执](../../experiments/20261129_state_allocation_v3/reports/mainline_recheck_20261130/source_identity.json) · [聚合抽查](../../experiments/20261129_state_allocation_v3/reports/mainline_recheck_20261130/aggregation_check.json)

**11 月 30 日已发布的首批实现。** 联合描述头、冻结读头和对照各在同一组 16/64/256 分钟开发题上比较，每档 128 题。修正了训练期恒定变量在开发期的异常放大、部分历史误差跳过无效输出、线性对照从外部读取固定摘要，以及中断包可能被认成完成包的问题。实际行情的混训抽样、真值与截断回放通过；正式宽度的合成前反向和独立恢复的 32 项测试通过。P2/P3 的选择等真实配对成绩。[代码审计](../../experiments/20261130_state_allocation_v4/reports/code_audit/review.md) · [数据资格](../../experiments/20261130_state_allocation_v4/reports/code_audit/qualification.json) · [封存复验](../../experiments/20261130_state_allocation_v4/reports/code_audit/release_checks.json)

**此前首轮选型实验的运行顺序。** 当时先正常停止旧训练，保留原始数据、Python 环境和旧回执，再运行 `bash experiments/20261202_state_allocation_v6/scripts/first_batch.sh`，生成新版缓存、核开发题和真值、在两臂上实测微批 1/4/8/16 的速度与显存，再核梯度与独立进程恢复。入口接着按 P2/42、P3/42、P3/43、P2/43 各训 1,000 步，评开发集、拟合冻结读头和对照，并输出选择及原因。每阶段导出带 SHA 的完整包。[首轮选型运行手册](../../experiments/20261202_state_allocation_v6/README.md)

<a name="research-questions"></a>

### F 编号各在研究什么

F 编号跟踪固定的研究问题。同一个实验可以回答几个问题。P 编号标识具体模型方案，N 编号记录长期需求，V 编号记录复核事项，例如 V13 跟踪最终独立验收。

| 研究问题 | 在项目里怎样回答 | 安排 |
|---|---|---|
| **F02（一个状态看多远、看多细）** | 近期最多看 256 根分钟线，较远历史用已收盘的 5、15、60 分钟线。缺口前能否定价，要看有没有连到当前收盘的已知价比或段锚。 | 首批 · 第 1 步核历史范围 |
| **F04（同段行情在不同周期能否对齐）** | 从同一份分钟记录生成 5、15、60 分钟线，核对开高低收、成交总量和起末持仓。更细的分钟顺序单独检验。 | 首批 · 第 1 步核跨周期数据 |
| **F10（价格、成交量和持仓量保留多少）** | 分别对原始开高低收、成交量、起末持仓核验误差，检查影线、零成交和历史计数口径。 | 首批 · 第 1 步核单位，第 4 步测还原误差 |
| **F05（模型怎样分配有限的记忆容量）** | 比较 P2 的 768 个学习坐标与 P3 的 160 个固定摘要坐标加 608 个学习坐标，看谁记住更多价量细节。 | 首批 · 第 3 步实现，第 4 步比较 |
| **F01（每一步怎样混训三项任务）** | 从第一次更新起，同一批里就有完整历史回读、遮挡填空和当前行情描述。两套模型用同样的题目和配额。 | 首批 · 第 2 步锁配额，第 4 步混训 |
| **F11（冻结后的状态能做什么、何时交付）** | 在留出行情上测历史四价和当前描述，再问训练没教过的高低收盘顺序。按可用精度、独立证据和成本决定交付范围。 | 首批 · 第 1 步核标签，第 4、5 步验证 |
| **F03（新来一根 K 线后怎样保留共同历史）** | 比较前后两个收盘时刻，对重叠历史能否读出一致的报价，以及新来的一根改变了什么。 | 条件后续 |
| **F06（真实新 K 线到来后怎样更新预测）** | 每收到一根真实新线，用当时已知的行情及可用外部信息刷新状态，再预测下一步。 | 条件后续 |
| **F07（没有新行情时怎样逐步推演未来）** | 从当前状态出发，用此前可见的上下文和每一步生成的结果，连续推演多步未来路径。 | 条件后续 |
| **F08（预测误差要不要参与训练编码器）** | 比较冻结行情编码器和让未来预测目标参与更新编码器的效果。 | 条件后续 |
| **F09（怎样区分趋势与噪声、估计未来分布）** | 研究哪些变化可由趋势或市场背景解释，以及不同未来路径各有多大可能。 | 条件后续 |
| **F12（技术指标与辅助监督能否改善表征）** | 候选包括 EMA 等额外输入、PCA 教师、分阶段监督以及对影线的专门监督。首批用 PCA 作比较参照。 | 条件后续 |

上表的步数对应实际工作顺序。后续问题在有明确用途和对应证据时再立项。[五个工作阶段](#work-sequence) · [保留方向的启动条件](#conditional-directions)

<a name="requirement-fit"></a>

| 你要从 embedding 得到什么 | 首批怎么判断 |
|---|---|
| 还原已发生的行情 | 用 embedding、端点收盘价和日历还原报价，按已观察的周期逐项核对开、高、低、收。要给缺口前那段定价，须核实价格联系或提供段锚。[原价验收](#ohlc-delivery) · [缺口与锚点](#historical-price-anchors) |
| 说清当前行情 | 用冻结状态直接读涨跌、波动、回撤和量仓。另用同一批输出区分上行主导、下行主导和方向不明显，逐类检查判断是否准确。[行情分类](#direction-classification) |
| 判断状态还记住了什么 | 给两段行情相同的已教描述和分块摘要，检查模型还能否读出高低发生的先后。[顺序检验](#order-beyond-descriptors) |
| 解释具体形态、以后结合外部信息预测 | 头肩顶和缠论已有规则回放方案，个人策略另需本人当时的标注。这些用途分别验收，预测留到后续。[技术形态](#technical-patterns) · [未来用途](#future-uses) |

<a name="model-recipes"></a>

### P0、P1、P2、P3 分别是什么

P 编号标识比较中的模型方案，训练配方以对应的路线图版本为准。两次比较各有一套参照和一套候选。

| 方案 | 角色与进度 | 设计 |
|---|---|---|
| P0 | 上一版参照，未训练 | 用普通因果 Transformer 读取已收盘行情，训练它读回完整可见的历史。 |
| P1 | 上一版候选，未训练 | 让注意力考虑不同周期 K 线的时间区间怎样重叠或互相包含，让深层也能直接读取第一层提取的行情信息。训练时既读完整历史，也练习把遮住的历史片段补回来。 |
| **P2** | **现行参照，待训练** | 768 个数全部由网络学习。给定某根已观察 K 线的时间和周期，解码器直接读出它的价量。 |
| **P3** | **现行候选，待训练** | 160 个数按历史分块保存价格轮廓、成交总量、起末持仓差及有效标记，608 个数由网络学习。解码器用已存摘要校正相应的历史读数。 |

P0 与 P1 在开训前已归档。上一版准备检验改造注意力、增加填空训练的整体效果。这一版关注的是，同样大小的状态给价量摘要预留一部分空间后，还能否更好地记住其余细节。P2、P3 都继承 P1 的两项注意力设计，也用相同的三种任务从头混训。11 月 27 日较早的 P2/P3 草案只练完整历史回读，已在开训前修订。[上一版 P0/P1 方案原表](https://github.com/BardanYu2025/obson/blob/76b6ad2f758346caa5d2437f3b269106badf6713/docs/babel/BABEL_ROADMAP.md#L34-L43)

**第一次阅读**可以沿着一份行情样本看四件事。[模型能看到哪些 K 线](#input-views) → [怎样变成一个状态](#model-architecture) → [用哪些问题训练它](#training-tasks) → [怎样判断可以交付](#delivery-criteria)

<a name="model-architecture"></a>

### 0.1 模型架构图

从一次收盘到历史报价与当前描述的完整前向、各模块张量、参数核算及代码验收样例，见独立的[首批模型架构与代码核验](BABEL_MODEL_ARCHITECTURE.md)。

![单合约的多周期行情经六层编码器得到端点状态。P2 使用全部学习坐标，P3 拼入由相同历史计算的摘要。同一个历史解码器负责回读和填空，行情描述读头也在预训练中更新编码器。](figures/babel_state_architecture.png)

例如在 10:07 收盘，输入只用当时已闭合的 K 线。每套方案有一个编码器 E、一个历史解码器 D 和一个行情描述读头 A。给 D 一个区间地址，它用同一个状态 z 依次通过四个 FiLM 块，最后一次输出七个数，分别是相对收盘、实体、上影、下影、成交、起持仓、末持仓。给 A 完整输入的 z，它直接输出 18 项当前行情描述。图中实线是预训练路径，虚线是冻结后的独立测量。B 表示一批任务样本数，K 表示每个状态要查询的区间数。[区间注意力](#interval-attention) · [历史解码器](#film-history-decoder) · [结构核验](#architecture-checks) · [总图图源](figures/babel_state_architecture.mmd)

<a name="training-tasks"></a>

### 0.2 同一轮怎样混着训

以 10:07 为例，可以给模型完整历史，问“10:02 那根线的开高低收和成交是多少？”也可以问“截至现在，最近 64 个交易分钟的最大回撤是多少？”还可以先遮住过去两个片段，让模型根据剩下的行情估计那里的价量。一个有效批次就包含这三种题。P2 和 P3 各自训练，每套模型里的三种题共用同一个编码器。

| 每次更新里的题目 | 拟定样本数 | 读哪里、更新谁 |
|---|---:|---|
| 完整历史回读 | 32 | E 读截至 t 的完整输入，用 D 按区间还原价量。更新 E、D |
| 遮挡历史填空 | 16 | E 读遮挡后的输入，同一个 D 估计藏起来的分钟线。更新 E、D |
| 当前行情描述 | 16 | E 读完整输入，A 直接从 z 读出 16、64、256 分钟的涨跌、路径效率、波动、回撤、成交及持仓变化。更新 E、A |

三项损失各自在本任务内取平均，再按拟定的 **1、0.25、0.10** 相加，合起来更新一次。从第一次到最后一次更新都如此。部署时用完整的已知历史生成 z。预算与系数在看到候选成绩前锁定。[一次更新的算式](#joint-update) · [怎样遮挡和防止泄题](#masked-multitask)

训练后另拟合同规格的小读头，用留出的新行情检验这 18 项已学描述是否容易读出。另外留一道预训练从未给标签的题，问最近 37 个分钟收盘中，最高收盘与最低收盘谁先出现。这道题衡量新用途的复用。未来预测属于后续独立用途。[重建能推出哪些用途](#reconstruction-implies) · [冻结后的检验](#frozen-uses)

<a name="qualification-results"></a>

### 0.3 已核对的行情与证据边界

**能验证哪些用途，取决于要读多长的历史。** 在 46,224,030 根原始月份分钟记录中，715,590 根是源端补齐平栏。按 v2 切断受影响的标签后，拟合期仍有 329,169 个收盘时刻能同时算出全部 18 项描述，集中在白银、黄金、原油。64 分钟方向和 37 个收盘的先后只需要较短的价格链，44 个品种均有合格样本。[v2 全量复算](../../experiments/20261129_state_allocation_v2/reports/final_download_20261129/verification.json)

**分类已有真值，额外顺序信息仍缺联合对照。** 全期方向真值中，“方向不明显”占 99.93%，须分别看上行、下行和方向不明显三类召回率。11 月 27 日的 196 对构造候选逐个回查后，没有一对的原始端点满足 v2 全部 18 项描述资格，不能作为“相同描述下还能区分顺序”的证据。自然顺序仍有单独可验的价格真值。[原候选逐项核对](../../experiments/20261129_state_allocation_v2/reports/final_download_20261129/previous_pair_screen.json)

**较早的小样本检验了分块摘要。** 在三个 2022 年合约的日盘分钟样例中，两项价格摘要保留了约六成的块内对数收盘波动（按去均值后的平方和计）。将段内涨跌随机重排，按期望平方和计算的比例也约为六成。另有两条合成历史，全部固定摘要相同，一条最高收盘先出现，另一条最低收盘先出现。因此会单独检验冻结后的状态能否分清这种顺序。[真实样例和重排结果](#summary-evidence) · [冻结状态的顺序检验](#frozen-uses)

给价格联系已断开的历史段保存一个价位，是另行登记的候选做法。11 月 27 日按当时规则曾记 367 处未连接的边界，其中 67 处主连有中间交易分钟，300 处旁证不足。这个计数保留待核断处，尚不足以决定模型所需段锚数量。[边界清单](../../experiments/20261127_history_qualification_v1/reports/completed_months_20261127/unproven_boundaries.csv.gz) · [历史价格锚点](#historical-price-anchors)

## 1. 我们要做什么，为什么要重新设计

我们要让每根**已收盘**K线拥有一个状态向量，也就是embedding。它应当压缩截至这一刻的一段行情：价格怎样走到这里，近期形态如何，成交和持仓怎样变化。同一个状态以后可以交给不同任务使用，例如描述当前趋势与波动，或者逐步生成未来价格的可能路径。

成功不等于100%复制所有影线，也不等于只学会几条均线规则。**当前阶段以历史重要内容保留、当前行情描述和冻结后的复用为主线。** 概率未来是后续用途，纯K线预测改善不是编码器晋升或交付条件；历史重建成功也不能代替未来或交易检验。

原有研究已经证明某些状态能够回读有限历史，也暴露了近远内容失衡、读头兼容性、训练预算混杂和模型资产丢失等问题。现在有更细、更长、更多品种的数据，应该重新定义模型真正看见的世界，而不是先恢复旧训练链，再逐个改旧超参数。

本版在同一多周期主干上比较两种等字数状态，两组每一步都混合完整历史回读、遮挡填空和当前描述，见第 0.2 节。学到的内容能否超出人工预存的摘要，是本轮重点。

| 保持不变的目标 | 可以重新选择的实现 |
|---|---|
| 每根已收盘bar只使用当时可得信息 | 窗口长度、分辨率、层数、头数、状态维数 |
| 保存有用价格形态和成交/持仓信息 | 特征表达、归一化、编码与解码结构 |
| 同一状态支持多种后续用途 | 历史损失、概率监督、读头与优化方法 |
| 结果可靠、实验能够结束、模型能够恢复 | 同批对照的具体组织和资源配置 |

旧Macro权重已经丢失，旧报告仍在。新训练将建立新模型身份，不称找回原权重；旧13阶段恢复和旧输入四臂均不是当前前置任务。

### 1.1 用户澄清后的优先级与两层职责

相同127根K线不唯一决定下一根；这与有限观察、尚未提供的市场背景以及新到信息相容，不足以证明行情完全不可预测或差异全是不可约随机。相同OHLC也未必代表量仓、长历史与元信息相同。若冻结的确定性编码器收到的**全部声明输入**都相同，它应产生同一个z；不要求它凭空区分未输入的新闻或环境。

第一层`z_t=E(H_t)`负责忠实整理当时可见的行情内容。当前描述头可读方向、路径效率、波动、回撤和量仓变化，使用截至 t 已收盘数据的定义；它们是行情描述，不是对“真实市场隐状态”的唯一识别，更不等于下一根方向或开仓结论。

第二层以后可估计`p(Y_future | z_t, M_t, F_t)`，F_t是当时可得的舆情、跨市场或其他因子，M_t是声明的价格/尺度元信息。先冻结基础状态，在独立用途版本中验证融合；是否回传编码器另立假设，不覆盖已交付表示。外部数据必须记录实际发布时间、到达延迟和版本，不能按事件发生日期回填后来才知道的内容；缺失因子也不能当真实零值。

**这有信息论理由。** 单独预测Y所需的信息，不一定等于未来与外部F共同使用时所需的信息。理想压缩代价变为`E KL(p(Y|H,M,F)||p(Y|Z,M,F)) = I(Y;H|Z,M,F)`。只优化不带F的预测，无法保证这个条件信息也保住。独立等概率二元H和F、Y=H异或F就是反例：单看H对Y没有信息，两者结合却能决定Y。常量Z单独预测并未变差，丢掉H后却失去组合能力。这是数学示例，不是市场规律或当前数据证据。[多来源信息与协同](https://arxiv.org/abs/1004.2515)

因此，首批先尽量保留多种可观察内容，不按纯K线未来分数筛掉信息。近似重建仍不能保证所有尚未知晓的外部组合都可用；未知用途没有万能充分状态。以后融合要比较`z单独`、`F单独`、`z+F`及同信息`原历史+F`，判断增益来自哪里。外部因子采集、融合训练和未来预测留给后续研究。[各项预测问题](#research-questions)

## 2. 数据：这次究竟多了什么，怎样使用才成立

### 2.1 已经确认的事实与仍未确认的范围

数据目录是 `/Users/bardan/private/tqdata_2015`，报价取自 `month_contracts/bars` 的真实单合约。11 月 27 日对已下载完整的月份交付逐一读取并验 SHA。44 个品种、2,382 份文件、2,379 个完整交割年月身份、46,224,030 根分钟线。与 11 月 24 日封存清单按文件比对，路径、字节、SHA、行数、首尾时间全部一致。最早和最晚分钟起点为 2016-01-04 09:00 和 2026-11-19 14:59（上海时间），各合约仅覆盖各自窗口。源端另登记 150 个空窗口。指数交付已于 11 月 29 日确认为 33/44。主连仅用于核对某品种的分钟时钟。[本次来源与回执](../../experiments/20261127_history_qualification_v1/reports/completed_months_20261127/receipt.json) · [前批盘点](../../experiments/20261124_minute_audit_v1/reports/20261124/summary.json)

主连 44 份、37,602,456 行，指数 33 份、27,920,281 行，两族最后一根均为 2026-11-18 14:59。指数永久缺 ag、fu、i、jm、pp、v、SM、SR、CF、OI、IH。三族分开读取。月份合约只覆盖主力窗口及换月前后各五个交易日。AP、CF、FG 的月份末根为 11 月 18 日 14:59，IF、IC 为 11 月 19 日 11:29，其余品种见逐项回执。没有 2015 年分钟、tick 或预制粗周期。各品种最早日盘以实际文件为准。[最终交付清单](../../experiments/20261129_state_allocation_v2/reports/final_download_20261129/verification.json)

官方映射 44 份，末日均为 2026-11-19。因子表登记 2,333 笔，其中 2,284 笔正常、40 笔带标记、9 笔缺价（fu 8、SF 1）。按 2016 年起官方映射实际变化逐笔对照，表外另有 4 笔，即 SF 的 2016-01-05，jd、zn 的 2026-11-17，cu 的 2026-11-19。首批按映射切换标签边界，只用当时月份原价，缺失的因子保留空值。合约静态快照 5,605 条，仅供核对快照当时的字段。

根目录没有交接所称的加载脚本和盘点表，找到的副本位于 `_incoming_p2_from_i/_docs_stage/docs/`，其中盘点表仍把指数标为未下载。现行训练入口自带经封存的读取器，指数交付以实际文件和 SHA 回执为准。

| 数据条件 | 为什么影响模型设计 | 当前处理 |
|---|---|---|
| 有同源1分钟数据 | 可以看到粗K线内部的先后变化，也能准确核对多周期汇总关系 | 近期保留分钟粒度，较远历史用同源粗视图 |
| 年份、品种增多 | 可以减少反复曝光少量旧窗口，检查不同市场阶段 | 按品种、合约、时间组抽样与评价，不把每分钟当独立样本 |
| 文件是单合约 | 能区分真实交易变化和换月拼接跳空 | 按能唯一辨认交割年月的合约身份分段，避免同名短码跨年串接 |
| 月份文件只覆盖主力窗口及换月附近 | 数据选择可能借用了事后主力身份，不等于完整交易宇宙 | 核查选择规则和当时可得性；结论限定于合格合约窗口 |
| 715,590 根分钟同时符合零成交、最高等于最低、起末持仓相同 | 交接确认为源端补齐分钟 | 保留原始文件和时间槽，在训练视图屏蔽价量、聚合、跨界标签和摘要。其余零成交分钟照字段资格处理 |
| 11 月 24 日盘点的主连有拼接，3 行触发成交量、起持仓、末持仓任一为负的联合检查，最终交付含 33 个指数品种 | 直接混用会改变价格与成交含义 | 本轮价格和标签用月份合约，主连只作时钟旁证，指数独立交付 |

基础审计没有发现月份文件的OHLC几何、重复时间、倒序或负量仓问题，但**基础数值合法不等于可训练资格已经全部通过**。夜盘交易日按官方映射核对。历史时段、量仓计量变化和无旁证的缺段仍限制正式用途。[质量问题与限制](../../experiments/20261124_minute_audit_v1/reports/20261124/quality_notes.json)

<a name="input-views"></a>

### 2.2 为什么采用同源多周期，而不是各周期各看128根

128根1分钟与128根60分钟描述的是不同时间范围。新方案先问“需要看多近、多远”，再为不同范围分配观察精度。它类似看地图：当前位置看街道，远处看区域轮廓；远处被省略的街道不能宣称仍完整记住。

初始提案是：

| 已闭合视图 | 最多bar数 | 设计目的 |
|---|---:|---|
| 1分钟 | 256 | 保留最近逐根变化，不提前压成固定4根片段 |
| 5分钟 | 128 | 观察中短区间的形态与成交持仓变化 |
| 15分钟 | 64 | 观察更长的结构 |
| 60分钟 | 64 | 提供较远背景 |

四个视图合计最多 512 根已收盘 K 线，其时间范围彼此重叠。最长视图最多含 64 根已收盘的 60 分钟栏，实际覆盖时间和所需预热由交易日历与缺段决定。F04（同段行情的跨周期对齐）在首批使用 1、5、15、60 分钟四个视图。30 分钟线也可以从相同的分钟记录聚合。

同一物理区间的粗细视图共享内容，粗视图却丢掉内部顺序。例如“先涨后跌”和“先跌后涨”可能得到相似的粗K线。因此应对齐共同内容，允许细视图保留额外信息，**不要求两个完整embedding逐维相等**。首批通过同源数据、共享编码器和物理区间目标联系尺度，先显式检查共同内容聚合关系；额外一致性损失仍为条件候选，见[同源区间的聚合检验](#aggregate-geometry)和[保留的协调方案](#architecture-decisions)。

### 2.3 聚合、时间与数据边界

每个观察都记录合约、区间起止、实际覆盖和最早可用时刻。源时间戳表示bar开始；该bar结束以后才能进入状态。高周期bar尚未收完时不能提前读取其最终高低收和成交。

聚合规则为：开盘取首值，最高取最大，最低取最小，收盘取末值，成交量求和，持仓取区间起点和终点，持仓不能求和。按历史交易时段定义嵌套格子，时段起点与尾段规则共同冻结；只有原分钟集合恰为不重叠完整并集才比较父子聚合，不是每5/15/60行机械切块；休市与缺失分别判断，不能用填平线补满。区间完整性的判据要随快照冻结，各方案使用相同的合格范围。 正常跳空、缺失分钟和历史价位的处理见[历史价格锚点](#historical-price-anchors)。

同一条行情按交易所、品种、含完整交割年月的合约身份、周期和区间起止（统一时区）识别。来源路径、文件 SHA、版本和可用时刻另记。这样，即使同一根 K 线在另一个文件里被修订，仍能按行情主键发现冲突。合约存续身份可用于去重，事后才知道的末次成交或文件截止日期不得参与当时选样。所有预热、滚动统计和以后缓存的真实依赖都进入数据分区检查。没有逐笔方向、盘口和可靠开平仓标识时，不把某个潜在维度命名为“主动买入”或“多头开仓”。

### 2.4 价格和量仓怎样标准化，为什么这样做

绝对价格、成交量在不同品种间跨度很大，直接比较会让模型把数值大小当成形态。另一方面，把每个窗口都强行缩成相同波动，又会丢掉“平静还是剧烈”的信息。建议把**相对变化和它的尺度一起保留**。

基础数值输入共9个通道，另有时间、分辨率和质量mask：

| 输入 | 建议表达 | 保留的意义 |
|---|---|---|
| 开盘相对上一收盘 | `log(O / C_prev)` | 真实跳空，不用连续主力去伪造平滑 |
| 实体 | `log(C / O)` | 当前bar内部方向与幅度 |
| 上影、下影 | `log(H / max(O,C))`、`log(min(O,C) / L)` | 非负形态量；已发生的信息，不要求未来可准确预测 |
| 成交量 | `log(1 + V)` | 缩小数值跨度而保留活跃变化 |
| 起末持仓 | `log(1 + OI_start)`、`log(1 + OI_end)` | 区分存量与变化，未知值不能当真实零 |
| 持仓净变化 | `asinh((OI_end − OI_start) / s_ΔOI)` | 保留增减方向，尺度仅由训练部分拟合 |
| 历史波动尺度 | `log σ_past` | 让模型知道被标准化前变化有多大 |

价格变化先除以因果波动尺度，再使用训练集固定的字段/周期尺度。波动尺度的初始提案是**当前bar之前、同周期64个连续合格收盘收益的RMS（需65个边界收盘）**，正常休市可按冻结日历衔接，未知缺口不跳过来凑64；带训练集确定的下限，不足时使用训练集fallback和冷启动标记，不向未来借数据。这个预热实际可能超出表里的512个观察，必须计入输入支持和成本。

历史目标不使用每个待重建窗口重新拟合的未来统计；相对价格以当前已知收盘为参考，损失字段尺度固定于训练部分。预测则把收益尺度固定在预测起点，不沿真实未来路径重新估计。

**旧经验的借鉴：** 保留单合约、尺度可追溯、预热显式、缺失不当零。**新数据下的重想：** 同源分钟视图、物理区间、原始价量核心通道成为主体；不默认继承旧28维、EMA组合或PCA教师。指标以后可以成为有明确信息理由的对照，不能先把模型目标缩成复刻指标。

### 2.5 数据怎样组织成每根bar的训练样本

月份原始快照和逐端点资格索引已封存。下面四层规定模型实验将怎样追溯输入。模型使用的多周期输入、训练期尺度、遮挡视图与最终抽样清单仍待生成和验证。

| 层次 | 保存什么 | 解决什么问题 |
|---|---|---|
| 原始快照 | 原分钟文件、说明、文件SHA与大小、合约和来源清单 | 同步中新文件不能悄悄改变正在训练的数据；新快照另给身份 |
| 合格分钟事实表 | 按完整合约身份及其实际已下载窗口排序的OHLCV、起末持仓、区间时间、交易日/时段与质量标记 | 区分真实零成交、休市、缺失和来源冲突；不把换月拼接当涨跌 |
| 同源多尺度表 | 由合格分钟生成的1/5/15/60分钟观察、原分钟索引、覆盖与可用时刻 | 粗细观察描述同一份市场记录；可追查每个值从哪些分钟而来 |
| 端点样本索引 | 合约+t、各尺度切片、预热依赖、分区与合法历史查询；未来用途另登记标签范围 | 每个t有自己的完整输入；首批不因缺少后续60分钟而丢弃合格历史样本 |

样本身份绑定数据快照和处理协议。大数据可以按哈希只读引用，实验自己的处理代码、尺度文件、抽样清单和依赖必须归本实验版本；不能调用外部数据目录里会变化的加载脚本。同主键且物理字段、单位、质量语义相同的记录只计一次，保留全部来源。即使重打包使文件 SHA 改变，也按同一条行情核对。同主键异值保留两个版本并核查生效时点，无法判明时隔离相关字段或区间。不混入旧`tqdata`、主连或指数来填补单合约缺口。

**一个样本围绕一个已收盘时刻t。** 例如截至10:07的状态，只能读截至10:07已经完成的分钟bar；若5分钟格子是10:05～10:10，就不能读取它10:10才确定的最终值。10:05之后已完成的分钟仍可由1分钟视图进入。所有多周期格子由同一份历史时段规则生成，跨休市、缺分钟和时段末不足整格的处理必须锁定，不能把不足60分钟的尾段假装完整60分钟。

源`datetime`是bar开始时刻；官方字段定义也区分区间成交量和起末持仓。[TqSdk字段说明](https://doc.shinnytech.com/tqsdk/latest/usage/mddatas.html)。离线可用时刻以闭合时刻建模，若没有真实到达时间，须注明这是理想闭合假设，不声称已验证实盘延迟与历史修订影响。

回读和行情描述从完整的 H_t 生成状态。填空先在原分钟上遮挡，再重建全部可见字段和 P3 摘要。三种题各自按所需的历史字段取合格端点，未来标签不进入筛样、尺度或训练。

训练在合格端点中按品种、合约与时间组抽样，让单个长寿、活跃合约不凭样本多主导更新；具体配额和有效曝光在运行卡固定，不按未来涨幅或“形态好看”筛样本。P2/P3 的三个任务分别共用端点序列，也共用历史查询及人工遮挡位置。评价使用固定端点和近中远/尺度/字段清单，同时报告组间及尾部差异，不把大量重叠窗口当独立证据。

先按第5.1节分区，再仅用训练部分拟合尺度、下限、fallback及任何PCA/统计基线；完整输入、预热和标签范围都计入边界清除。训练区内打乱批次可以，重叠窗口随机分到训练和验证不可以。保留零成交与缺失的不同标记；无法确认口径的范围先标为未合格，不能靠标准化掩盖。

### 2.6 技术指标放在哪里：原始内容是主体，指标是可检验的帮助

**首批从 OHLC、成交与起末持仓构造输入，同时学习历史回读、填空和 18 项当前描述。** 这 18 项只作答案，不送入编码器。EMA、MACD、RSI 可以提供简单对照。11 月 24 日封存清单中的 2,382 份月份文件，逐份记录的源列均为两种时间戳、OHLC、成交量和起末持仓。输入中的历史波动尺度是按原行情计算的特征。交付批次若另含技术指标，资格清单逐列登记它是源端提供还是同源计算、用了哪些字段和多久预热、最早何时可见，以及当前用途。EMA、MACD、RSI 作为编码器额外输入属于 F12（技术指标与辅助监督）。[已审计批次的逐文件字段清单](../../experiments/20261124_minute_audit_v1/reports/20261124/inventory.json.gz)

| 类别 | 首轮职责 | 理由与边界 |
|---|---|---|
| 相对价格、历史波动尺度、log量仓等基础变换 | 必需的数据坐标与数值处理；波动大小另保留 | 缩小品种量级差异，同时保留形态、幅度和活跃信息；它们也有人工选择，不能称完全无人工特征 |
| EMA/RSI等技术指标 | 可作为直接计算的简单比较方法；首轮不增加指标输入支线 | 若模型只是复刻指标，直接算指标就能完成相应用途，不能算通用状态成功 |
| 指标输入、辅助监督或教师 | F12（技术指标与辅助监督），有明确缺口时再比较 | 仅在现有诊断能指出具体缺口时，做同原始信息、同预算的配对比较；不能凭常用就不断堆指标 |

若一个指标完全由相同历史H计算，`I=f(H)`，它不增加H以外的新观察，但可能让有限模型更容易学到某类关系。因此“不作为首轮依赖”不等于“指标无用”。若EMA的预热来自H以外，或指标借用了其他合约/市场，它确实扩大了信息范围，必须给对照相同可得历史并计入支持边界；不能把更多历史带来的收益全归因于公式。

历史波动标准化同样是人工统计，本方案明确保留其用途与依赖。固定字段尺度只从训练部分拟合；不能对每个完整合约寿命使用包含后来行情的均值/方差。跨品种留出的尺度规则要有训练来源的通用fallback，不在留出品种上重拟合。若以后加入任何指标，遮挡任务必须同步清理其依赖，否则容易从指标泄露被遮挡答案。

当前不先用均线平滑后删除原始起伏，也不把每次上下影变化自动认作噪声。哪些内容值得保留由历史分项误差和后续用途检验；损失里的合理取舍不等于在数据源头抹掉信息。已知时间与时段只是观察条件，不要求模型预测休市间隔。

以 EMA 为例，可以先在同一份合格收盘记录上直接计算收盘相对均线的偏离，作为冻结状态的一个候选读出问题。记录周期、初值、预热跨度和缺口处理。如果某个尺度的偏离确实难读，再在 F12（技术指标与辅助监督）中比较两组相同历史、相同预算的输入，一组额外给出该指标，同时看近端价量和形态读出是否得益。衡量当前行情与技术形态的办法见[第 5.3.1 节](#technical-patterns)。

<a name="sample-qualification"></a>

### 2.7 进入实施前还差什么

交付说明提示，部分 2020 年前的成交量可能有单双边口径差异。成交量和持仓量的计数口径分别按品种、合约与生效日期核实，转换时登记来源和系数。缺乏依据的区间保留待核标记。金、银、原油在 9 个日期的逐合约核对表明，2020 年前抽查的本地成交与收盘持仓已等于当时交易所双边数字的一半，2020 年起抽查值与单边日报一致。其余历史范围按生效日及合约分别核对。[交易所抽查回执](../../experiments/20261129_state_allocation_v2/reports/20261129_pre_gpu_research/exchange_spot_check.json)

完整月份交付的文件与源端空窗已对账，逐端点索引已固定。后续新批次仍分别登记新增、修订、未到及源端有据为空。现有月份按主力日与换月邻近日期取窗，优先用当时可得的记录重放选样。缺少依据的窗口只支持对这批已选历史的描述。[本批逐文件和索引 SHA](../../experiments/20261127_history_qualification_v1/reports/completed_months_20261127/source_index.json.gz)

本批已统计看得见的各周期报价、能选两段填空的端点、按来源单位 18 项数值全齐的端点、分类和顺序的分区覆盖。下一步再签分字段物理口径、完整跨周期价格连接、训练独占尺度、遮挡后的信息泄漏与可交付误差。补齐平栏按交接定义排除，其他零成交按实有字段核定。[首批资格与证据边界](../../experiments/20261127_history_qualification_v1/reports/completed_months_20261127/qualification.md)

<a name="summary-evidence"></a>

### 2.8 每个摘要能从哪些观察算出

比较时两组将使用同一份已签发的合约分钟快照和端点清单。按数据源的 bar 起始时间确定闭合时间，先分区、清除跨界依赖，再拟合尺度和基线。历史波动预热、前收、读头标签和主力窗口选取都有真实依赖。原始分钟仅用于聚合、资格与真值核验，候选的固定摘要只能从两组都看得见的数值、可见标记和已知日历得出。

1、5、15 分钟视图从最近的严格历史位置起每 16 栏成块，各预留 16、8、4 组。块内从早到晚编号 0～15。60 分钟视图另取严格早于 t 的第 1、4、16、32 个小时日历位置，每个占五维。缺失保留原位，日间短尾保留实际时长，每个周期同时在 t 闭合的栏均从固定摘要中排除。

前 28 组的块有效要求同合约、同量仓单位、16 个槽全在原声明输入中，相关字段可逆回物理值，内部 15 个同周期的前收连接都能核验。允许有凭据的真实零成交，未知缺失、单位冲突和跨换月不能拼接。无效块的四个摘要置零，有效标记为零，其余合资格的单根和端点照常训练、评价。全零行情的有效标记可以为一。资格按数据来源与支持决定，禁用未来标签和模型误差筛选。报告所有端点的有效块数、按既定查询权重的有效比例及无效原因。覆盖过薄时只报告对应适用范围，预先锁定各层支持量与可分辨误差。

前 28 组中每周期完整块的上界为 floor((C−I)/16)，其中 I 表示该周期在 t 恰好闭合。小时视图独立使用四个单栏位置，各保存有符号实体、上影、下影的对数价比、log1p 成交量和有效位。从共同可见输入计算，依赖缺失或人工遮挡时整组写零。命中小时位置时只校正该根的这四项，收盘与持仓由历史读头给出。16 栏的投影、总量约束、持仓边界和 R⊥ 专用于前 28 组。

**实行情算术抽查。** 固定取 2022 年玉米 c2209、螺纹钢 rb2210、铜 cu2209 三份源文件，每个自然日从 09:00、13:30 起按偏移 0、16、32 分钟各取一个不重叠的 16 分钟段。保留时间完整、有限正价且量仓非负的段，不按振幅、成交活跃或结果挑段。这个算例只衡量三个合约的日盘分钟块。完整月份的逐端点和多周期资格另见[月份核对结果](#qualification-results)。

| 合约 | 完整分钟段 | 两项价格对比量占该文件块内去均值平方和 |
|---|---:|---:|
| c2209 | 588 | 57.2% |
| rb2210 | 690 | 60.6% |
| cu2209 | 198 | 65.6% |

令每块的 `y=log C−mean(log C)`，按 3.3 的固定矩阵 U 复算。总体比值 `Σ‖Uᵀy‖² / Σ‖y‖²` 为 0.606063，在 1,476 段上按各块去均值平方和加权。分母消去了块均价，单靠这两个数无法恢复绝对价位、影线或逐根路径。文件 SHA 与旧审计逐一吻合，分文件平方和与取样规则在 JSON 的 `bounded_checks`。

**打乱每段的涨跌次序。** 对同一批块，将 15 次相邻对数涨跌在块内等概率重排，保留每一次涨跌和首末净位移。各块投影平方和的期望加总，再除以去均值平方和的期望总和，得 **61.9%**。另取零均值、独立同方差增量的理想随机游走，该比值为 **63.5%**。这些计算说明即使丢掉原有先后顺序，这组坐标也容易保住大轮廓。原样本与重排比值的差距只作描述，三个日盘合约不足以判定总体差异。

计算可直接复核。若 `i,j=0,…,15`，`x_i` 是从块首累计 i 次涨跌，`μ,v` 是 15 次涨跌的均值及分母取 15 的方差，则 `E[x_i x_j]=ij μ² + v(15 min(i,j)−ij)/14`。设 `J=I−11ᵀ/16`，以 `tr(UUᵀ E[xxᵀ])` 和 `tr(J E[xxᵀ])` 求分子分母。独立零均值增量情形取 `E[x_i x_j]=σ² min(i,j)`。另用五个不同增量的全部排列核过同一公式。

## 3. 状态架构、张量和数学边界

### 3.1 端点与共同主干

状态 `z_t=E(H_t)` 在每个合格收盘时刻单独产生。公开元信息只含同等提供的当前收盘、合约、端点、日历版本及声明的覆盖/尺度信息，用于寻址、资格和绝对价格还原。训练前计其字节和成本。任何逐块数值、有效位和解码所需的持久缓存都不能免费附在状态外。描述小网络和顺序测试只读 z。没有资格的数据不作为已观察历史交付。

#### 3.1.1 多周期 K 线怎样进入同一个序列

设 B 是批内端点数，L 是排入的市场位置数（最多 512），T=L+1。先按第 2 节从同一合约产生 1/5/15/60 分钟的已闭合区间，再把各区间作为独立位置送入同一主干。近期逐分钟的形态和同时闭合的粗周期背景从第一层就可交互。进入网络前，每个区间保留自己的时间、周期和可见标记。

| 送入每个市场位置的内容 | 映射与输出形状 | 用意 |
|---|---|---|
| 9 个价量数值、9 个字段可见位、9 个人工遮挡依赖位、1 个波动尺度后备标记 | `[B,L,28] → Linear(28,768)` | 零成交、未知成交和人工遮住的成交有各自的表示。完整输入的人工遮挡位均为零，填空输入按原分钟依赖标记 |
| 距端点的交易及自然分钟、区间交易及自然时长、覆盖率、预热覆盖率、时段时刻的正弦和余弦 | 前四项取 log1p，`[B,L,8] → 64 → 768` | 同样相距几个交易分钟，在午休、隔夜和连续交易中具有不同的自然时间跨度 |
| 1、5、15、60 分钟的周期身份 | `Embedding(4,768)`，按位置取行 | 同一周期跨合约共用参数。合约身份用于样本索引 |

三路相加得到 `[B,L,768]`，末尾追加一个可学习的状态位置。六层都保留 `[B,T,768]`，直到最后才对端点位置做最终 LayerNorm，取出 `h[B,768]`。层内使用 Pre-LN、12 头、每头 64 维，前馈层为 `768→3072→768` 和 GELU，dropout 为 0，主干 LayerNorm 的 ε 为 10⁻⁵。时间由记录自身提供，未引入按拼接行号学习的绝对位置。把四个视图先拼在一起只决定存放位置，可用时刻决定读取顺序。[原有行序约定](https://github.com/BardanYu2025/obson/blob/724ab66dd1726fdf76dfc4dca7cd7769d5a7bc14/docs/babel/BABEL_ROADMAP.md#L52-L56)

<a name="interval-attention"></a>

#### 3.1.2 改造的 Attention 怎样选择区间、带回内容

![一个注意力块内，区间偏置和合法键掩码决定读取权重，当前层与首层市场 Value 混合后被加权读回，随后经过输出投影和两次隐藏值残差。](figures/babel_interval_attention.png)

以 10:05 为例，一分钟栏 10:04～10:05 和五分钟栏 10:00～10:05 此时都已闭合，可以互读。两者结束时刻之差为零，交易分钟的交并比为 1/5，而且五分钟栏包含一分钟栏。10:04 的市场位置只能读当时已可用的键。这就是为什么注意力既需要描述**区间关系**，也需要一张独立的**可用性掩码**。[注意力图源](figures/babel_interval_attention.mmd)

**选择区间。** 在第 ℓ 层，对 `X[B,T,768]` 逐位置做 LayerNorm，分别投影 Q、K、V 并拆成 `[B,12,T,64]`。每对查询位置 i、键位置 j 有一个关系向量 φ，展开为 `[B,T,T,12]`。下面 12 项的方向均从 i 看 j。分钟数、覆盖及区间关系按冻结日历计算。

| φ 的内容 | 项数 | 实际计算 |
|---|---:|---|
| 结束时刻的交易时间差、自然时间差 | 2 | i 的结束时刻减 j 的结束时刻。当前理想闭合假设下合法边用 log1p。若先算整个矩阵，使用 `sign(Δ)×log1p(abs(Δ))`，避免对负时间差取非法对数 |
| 双方交易时长、时长比 | 3 | `log1p(dᵢ)`、`log1p(dⱼ)`、`log((1+dᵢ)/(1+dⱼ))`，d 以交易分钟计 |
| 区间交并比、两个方向的包含标记 | 3 | 在交易时间支持上算交集时长除以并集时长，再登记 i 包含 j、j 包含 i |
| 双方的覆盖率、双方是否为状态位置 | 4 | 区分观测不全和虚拟端点。状态查询的时间锚是 t，保留真实市场键的时长及覆盖 |

每层有一个独立的 `12→32→12` 小网络，末层的 12 个输出各给一个头。关系偏置 `b=2 tanh(MLP(φ))`，末次线性投影的权重和偏置从零起步。市场查询只能读可用时刻不晚于自己的有效市场键，同一可用时刻可双向读。市场查询无法读末端状态。状态查询读截至 t 的全部合格市场键和自身，状态作为键时 b 固定为零，自身的内容分数照算。填充键被屏蔽，填充查询跳过或置零。预热、源字段和选样的依赖也必须满足各自的时间边界。

```text
Aᵢⱼ = softmaxⱼ(Qᵢ·Kⱼ / 8 + bᵢⱼ + Mᵢⱼ)
Mᵢⱼ = 0（允许读）或 −∞（禁止读）       A 的形状为 [B,12,T,T]
```

**带回内容。** 第一层从尚未跨 K 线混合的输入投影出 `V₁=Linearᵥ₁(LN(X₀))`。这是逐根学出的内容表示。第二至六层的每个头有自己的标量 `α = sigmoid(a)`，a 初值为 0，因此 α 从 0.5 起步。对**市场键 j** 使用 `Ṽⱼ=(1−α)Vℓ,ⱼ+αV₁,ⱼ`，对**状态自身的键**使用本层 V。第一个注意力块直接用自己的 V₁。这样，深层可以依据已经形成的上下文选中一根 K 线，同时沿较短路径读回这根线的底层价量特征。同一张合法键掩码管两条内容路径。训练时这条支路的梯度可到达首层 Value 投影，遮挡训练时首层也必须从遮挡后输入产生。[Value Residual Learning 原文](https://aclanthology.org/2025.acl-long.1375/)

```text
每头读出 = A × Ṽ                              [B,12,T,64]
Y = X + 输出投影(合并各头读出)                  [B,T,768]
本层输出 = Y + Linear₂(GELU(Linear₁(LN(Y))))   [B,T,768]
```

两次残差相加保留前一子层的隐藏值。对固定的 Q、K，两个合法键的权重比被区间偏置乘以 exp(bⱼ−bₖ)，该因子介于 exp(−4) 与 exp(4) 之间。初始化时因子为 1。由于关系网络的末层权重为零，第一次反传可以更新末层，它前面的隐藏层要等该权重发生变化才收到这一路梯度。Value 混合从第一步就参与读出，能否把底层细节一直带到最终的 z，取决于后续投影和端点汇聚。

粗细周期仍会重复覆盖同一行情。例如两个等分数键原各占一半，把其中一个复制为三份，三份合计权重变成四分之三。因此还要对照各周期的合法键数、分配到的权重总和及真实回读误差。P2、P3 都采用这两项改造，首批比较只归因到记忆分配与读出方案整体。

**本次补明的纸面约定。** 原稿给了时间映射和关系映射的层宽，本版给两处隐藏层都指定 GELU。虚拟状态的自身时长与覆盖填 0，涉及它的时长比、交并比与包含量填 0，由状态标记辨别。真实市场键本身的字段仍取真实值。两组共同采用这些约定。按两层线性映射均带偏置计，每层关系网络有 812 个参数，六层加 60 个混合标量共 4,932 个。完整端点每层各头共有 `12×513²=3,158,028` 个逻辑分数，运行时要计入关系计算、首层 V 的临时缓存和真实显存，稠密中间张量能否省去取决于实现。

### 3.2 同一状态与共同查询

| 接口 | P2 | P3 |
|---|---|---|
| 数值状态 | `z=h`，768 个学习坐标 | `z=[32×(四个数+一个有效位), h[:608]]`，共 768 个 FP32 数 |
| 读取指定区间 | 四块 FiLM 历史解码器，各查询共享头参数 | 另训同结构的头。块有效时再做 3.3 的确定性校正 |
| 当前描述 | 预训练读头 A 从完整 z 读出 18 项，`768→128→18`、隐藏层 GELU。冻结后重新拟合同规格读头 A′ 作共同测量 | 相同 |
| 部署实例 | 事前指定编码器种子 42，43 检查稳定性 | 相同 |

P3 从同样的最终主干 h 取前 608 维，固定事实只取自声明的可见输入。状态内直接存第 3.3 节定义的变换值和有效位。FiLM 的输入副本按训练期各周期有效块的均值和标准差缩放这四项（标准差下限 10⁻⁶，训练期无有效块的周期关闭显式校正，保留合格单根），无效项复置零，有效位保留。确定性校正读取状态内的原坐标。打包后的整个 z 不再做破坏事实坐标的逐样本 LayerNorm。两组的公开向量本体都是 3,072 字节。训练拟合的固定尺度可以还原，逐目标的真尺度、数值真值、原 bar、市场 KV 和预先保存的整条解码路径都不得传给独立读头。按需生成的临时查询块只计计算与临时内存。[等容量状态与十维地址的原始约定](https://github.com/BardanYu2025/obson/blob/c204de744dbcec79fdbd1e980e7800b5aacb050e/docs/babel/BABEL_ROADMAP.md#L192-L203)

<a name="film-history-decoder"></a>

#### 3.2.1 历史解码器怎样按问题读取同一个状态

![区间查询经线性映射进入四个残差块，各块独立从同一状态生成缩放与偏移以调制查询，输出七项后按所属方案恢复物理量。](figures/babel_film_decoder.png)

区间查询 q 只给出“问哪根”。前四维是结束时刻距 t 的交易及自然分钟、区间交易及自然时长，各取 log1p。接着四维指明周期。末两维为日历块内槽位 j 的 `sin(2πj/16), cos(2πj/16)`，块内 j 从早到晚取 0～15，恰好结束于 t 的查询专用 (0,0)。远处相邻区间的 log 年龄越来越接近，而相邻槽位的相位距离恒为 `2 sin(π/16)≈0.390`。相隔整块的位置仍由时间坐标区别。正常休市、缺失和重排行均按同一份日历寻址。[解码器图源](figures/babel_film_decoder.mmd)

例如 t=10:10，询问连续交易中的 10:00～10:05 五分钟栏。它刚好是严格早于 t 的最近一根五分钟栏。四个时间坐标均为 log(6)，周期标记为 (0,1,0,0)，在最近块内 j=15。查询明确给出了位置，价格和成交量由状态读出。

**四次读取同一个 z。** 对 B 个端点、每端点 K 个查询，先做 `u₀ = Linear(10,256)(q)`，得到 `[B,K,256]`。每个块 r 有独立的参数，但同一块在所有查询与四个周期上共享。每组独立训练一套头。令 z′ 为送入学习头的状态（P2 的 h 或 P3 上述固定缩放后的输入副本），每一块的前向如下。[FiLM 原文](https://arxiv.org/abs/1709.07871)

```text
(γᵣ, βᵣ) = split(Linearᵣ(768,512)(z′))           各 [B,1,256]
sᵣ = (1 + γᵣ) ⊙ LNᵣ(uᵣ) + βᵣ                     [B,K,256]
uᵣ₊₁ = uᵣ + W₂ᵣ(GELU(W₁ᵣ(sᵣ)))                    [B,K,256]
暂定输出 = Linear(256,7)(u₄)                        [B,K,7]
```

两个 W 都是带偏置的 `256→256` 仿射层。每个端点的每层 FiLM 只需计算一对 γ、β，沿 K 个查询广播。LayerNorm 沿每个查询的最后 256 维，保留 u 的直接残差。状态条件投影采用非零随机权重，使损失从第一步起便有路径到学习状态。P3 的 608 个学习坐标能从未受校正保护的内容收到多少梯度，须按项检查。问题地址在每个块内被 z 重新调节，所以同一个 z 可以回答不同时间的问题。若改成只对单个 z 键做交叉注意力，softmax 权重恒为 1，聚合出的 Value 单项不会随问题变化，整个网络仍可能通过查询残差响应问题。

**按当前尺寸核算。** 输入投影有 2,816 个参数，每个块有 525,824 个（状态投影 393,728，两个内容仿射层合计 131,584，仿射 LayerNorm 512），七项输出层有 1,799 个。每组的历史头共 `2,816 + 4×525,824 + 1,799 = 2,107,911` 个可学习参数。旧稿的 2,107,399 对应八维查询，新加的两项槽位相位使第一层增加 512 个权重。这个数字说明读头的实际规模，其能读回多少行情仍由留出比较回答。[旧查询及算术](https://github.com/BardanYu2025/obson/blob/eb0eeb1f88f78db0ef9e37b5222080e18e7ff80c/docs/babel/BABEL_ROADMAP.md#L129-L138)

#### 3.2.2 七个输出如何还原为 K 线

| 学习的坐标 | 从暂定值到物理量 |
|---|---|
| 相对收盘 a 与实体 b | `a=log(C/C_t)`、`b=log(C/O)`。用已知锚点还原 `C=C_t exp(a)`、`O=C exp(−b)`。恰在 t 闭合时令 a=0，当前收盘从评分中剔除 |
| 上影 u 与下影 d | 反变换后两者非负。`H=max(O,C) exp(u)`，`L=min(O,C) exp(−d)`，在正价格、有限数值下满足 OHLC 大小关系 |
| 成交量、起持仓、末持仓 | 在非负的 log1p 坐标读出，expm1 回到手数。持仓净变化由预测的两个持仓相减，相邻收盘变化也由两份预测相减 |

P2 对每个合法查询直接出结果。P3 在有效过去块上，以 t 和日历重建所属块的固定 16 个查询，同一 D 给出 `[有效块数,16,7]` 的暂定值，再从 z 本体取该块事实作第 3.3 节的校正。先校正对数收盘，再用校正后的收盘与预测实体、影线恢复 OHLC。成交和持仓在物理单位中校正。最后只取回原请求的位置。无效块和当前闭合查询走直接读出。由此，同一根线单查、乱序查、重复查，答案都有同一组依据。块内临时多算的查询计入时延，训练分母仍只计原先抽取的标签。

真实的目标波动尺度、相邻收盘、整段市场 token 和历史 K/V 都不作为解码输入。正价格和合法影线可由几何公式保证，最小跳价、零影线/零成交的数值行为、指数溢出和 FP32 量化误差需在实现预检中核对。直接头的非负数值变换与溢出界仍待运行卡锁定。例如普通 softplus 在有限输入上严格为正，而历史里可以出现真正的零成交和零影线。运行卡应给出零的编码、还原及其误差。

<a name="block-price-correction"></a>

### 3.3 明示保存的四项事实和读出保证

每个有效块含 16 个同周期 bar。设 `a_j=log(C_j/C_t)`。矩阵 `U=[u₁,u₂]`，`u₁=(−1×8,+1×8)/4`，`u₂=(−1×4,+1×8,−1×4)/4`，其中“×n”表示重复 n 项。两列正交、单位范数且和为零。第一项比较后半和前半的平均对数价格，第二项比较中间和两端的平均对数价格。它们对统一报价单位和共同价格锚点平移不敏感，不能表示块内所有涨跌顺序。

四个数为 `c=Uᵀa` 的两个坐标、`log1p(S)` 和 `asinh(ΔI/s)`，其中 `S=ΣV_j`，`ΔI=OI_end,15−OI_start,0`，s 取训练期同周期有效块的非零 |ΔI| 中位数与 1 手的较大值，若全为零则取 1 手。计算 c 时把第一根收盘的对数取为局部零，累加后 15 根已观察的“开盘对前收＋实体”对数收益即可。因为 `Uᵀ1=0`，结果与直接使用 a 相同。反变换只能用模型已得的字段、可见波动尺度和训练常数。资格阶段用原始物理值独立验算，从而防止给 P3 多一段原始历史。数值有效位、变换顺序和量化误差均计入状态协议。

1. **价格。** 同一块的 16 个暂定相对收盘为 p，读出 `â=p+U(c−Uᵀp)`。于是 `Uᵀâ=c`。在精确系数和相同暂定 p 下，`‖p−a‖²−‖â−a‖²=‖Uᵀ(p−a)‖²`。其中 `I−UUᵀ` 保留其余 14 个独立方向，在下游专门计分。这只覆盖本块等权对数收盘的平方误差。两个独立训练的模型、加权主分、影线和用途误差还要实测。
2. **成交。** 先把网络的成交输出还原成手数 v，再投影到 `x≥0, Σx=S` 的单纯形。`x_j=max(v_j−τ,0)`，由总量唯一确定投影，S=0 时直接给全零。输出允许部分分钟真实零成交。损失需要 log 量时再变回去。在真实总量已准确存入的条件下，物理单位平方误差的投影性质成立。
3. **持仓。** 令 p₀、p₁ 为网络给出的首根起持仓及末根末持仓。投影后的起值 `x=max(0,−ΔI,(p₀+p₁−ΔI)/2)`，末值 `x+ΔI`。这是该非负边界直线上的最小二乘解。块内其余开、末持仓按原头输出，两根 bar 的持仓边界只在数据依据充分时视作连续。

价格投影对相邻涨跌的影响可以反向。取同一块真值全部为零，暂定误差按任意相同的小单位依次为 `0,1,…,15`。两项价格系数都精确时，校正把逐根误差平方和从 1,240 降到 984，15 个相邻差分的误差平方和却从 15 增到 63（均以该单位的平方计）。因此主分把两项分开算，不能用投影恒等式预报主分。若实际存入 `c=Uᵀa+ε`，其余运算取精确值，校正后平方误差为 `‖(I−UUᵀ)(p−a)‖²+‖ε‖²`。运行时还需实测后续运算的舍入误差。

上述保证针对本周期有效块与编码进状态的值。影线极值、真实逐根成交和跨周期父子 OHLCV/OI 仍需与真值比较。只在分钟集合确为有序完整并集的区间检验父子关系，成交在物理单位相加，高低取极值，开收和起末持仓取边界。平盘全零也可以自洽。每项同时报告直接粗读误差、细读后聚合误差与两条读法的差异。所有分块以端点固定，单个查询、乱序和批量查询应得到同一答案。

<a name="aggregate-geometry"></a>

已观察到的父子区间还有一项可核对的代数。对于同口径、时间相邻且分钟支持完整的两段，按顺序合并为 `B₁⊕B₂=(O₁,max(H₁,H₂),min(L₁,L₂),C₂,V₁+V₂,OI起₁,OI末₂)`。它满足结合律，交换先后通常改变结果。实际评测把子区间先还原到同一物理单位再合并，和直接粗读一起对真实父栏评分。

### 3.4 反例与已做算术

设块内大部分相对对数收盘为零，仅同一五分钟格内相邻的第 5、6 号槽分别为 +0.01 和 −0.01，再交换其顺序。前后留有相同的零边界，成交和持仓相同，开盘取前收，高低取开收极值。两条路有相同的两项价格系数、整块 OHLC 和量仓摘要，一条先高后低、另一条先低后高，最大对数回撤分别是 0.02 和 0.01。把反例放回四个视图还可以核对整份摘要。在连续时段的合成日历里，设当前分钟 t=4802，其他收盘均为 10000 跳，t−11 与 t−10 的收盘为 10001 跳和 9999 跳，然后交换。两处属于相同五分钟栏和价格系数等权区，开盘取前收、逐分钟量仓保持相同。三种粗周期的全部 OHLCV 和起末持仓逐项相等，完整的 160 个 FP32 坐标（含有效位）逐字节一致，最近 37 分钟的最高、最低收盘顺序却翻转。因而任何只读这些摘要的函数，哪怕任意非线性，都无法同时分辨这对路径。

本地只做数据算术。在 2,048 组 FP64 合成块中，`UᵀU=I`、列和为零；价格校正最大系数残差约 5.7×10⁻¹⁷，平方误差恒等式残差约 2.3×10⁻¹⁷，成交总量与持仓差残差分别不超过 3.7×10⁻¹² 和 9.1×10⁻¹³。真实状态序列化为 FP32，必须重测写入、读出、零量、稀疏边界、极值、溢出和物理容差。精度阈值在看候选分数前锁定。

### 3.5 新资料怎样改变这个设计

| 原始资料 | 本路线采用的具体判断 |
|---|---|
| 分段近似可以用很少的系数描述时间序列的部分形状。 | 保留块内平均对比作为可检查的事实，也设置相同坐标的简单压缩对照。原研究讨论相似检索，本方案的四项选择和期货效果仍是独立假设。[Keogh 等，分段近似](https://www.cs.ucr.edu/~eamonn/kais_2000.pdf) |
| 固定码率的科学压缩中，保护某个可观测量与整体失真存在取舍。 | 分开报告被写入的量、正交剩余误差与新用途。该文研究熵模型与科学数据，这里的约束是相同 FP32 字数。[Ugalde 与 Armour，ICML 2026](https://proceedings.mlr.press/v306/ugalde26a.html) |
| 单纯形欧氏投影可产生精确零坐标，在分段光滑区可求导。 | 将单位单纯形方法用于给定成交总量的投影，保留零成交，并在预检中覆盖活动集合切换。[Martins 与 Astudillo，ICML 2016](https://proceedings.mlr.press/v48/martins16.pdf) |
| 周期坐标映射可以改变低维坐标网络读取高频内容的能力。 | 两边共用物理槽位相位，排除读取地址机会差异。这里选用的节距尚待本数据验证。[Tancik 等，NeurIPS 2020](https://proceedings.neurips.cc/paper/2020/hash/55053683268957697aa39fba6f231c68-Abstract.html) |
| Kronos 对金融 K 线使用层级离散表示，KiT 研究带几何结构的连续表示和扩散预测。 | 借鉴把行情几何落实到接口；本轮对象是单个冻结历史状态，用已发生事实验收。预测成绩不能代替本轮对照。[Kronos，AAAI 2026 作者全文](https://arxiv.org/abs/2508.02739) · [KiT，2026 年 9 月预印本](https://arxiv.org/abs/2609.34507) |

可检验的新组合是同容量的价格轮廓、非负成交与持仓边界校正，加上独立的剩余内容/顺序测量。单个数学算子均有既有来源，没有据此主张领域首创。更一般的投影记忆、路径签名、时间递归与解码替代有[上一版的适用条件和来源](https://github.com/BardanYu2025/obson/blob/76b6ad2f758346caa5d2437f3b269106badf6713/docs/babel/BABEL_ROADMAP.md)，仅在出现能区分原因的新证据时进入后续。

<a name="architecture-checks"></a>

### 3.6 怎样验证这些结构真的按设计工作

| 要验证的机制 | 可以区分对错的检查 |
|---|---|
| 日历、行序和因果边 | 固定 t，将市场记录连同时间、覆盖、Value 和关系矩阵行列一起重排，市场输出应相应置换，端点状态及按日历打包的摘要在容差内相同。改变 t 以后的行情和未闭合粗栏时，端点输出应保持一致。相同闭合时刻的合法边保留。填充行始终有限 |
| 注意力的两处改造 | 用已知嵌套区间查 φ、双向包含及状态键零偏置。分别核对零起步的 b、初始 α、只混合市场 Value 的边界。正常输入和遮挡输入各核对自己的 V₁ 来源。运行时记录各周期获得的权重总和、α 与真实近端/量仓误差 |
| 三种题的梯度 | 在同一组参数上分别记录三项损失对 E 的梯度范数、两两夹角和合并后的更新量。分别核对 D 的回读/填空路径与 A 的描述路径。记录任务样本与梯度抵消的情况，检验各项是否产生实际监督 |
| 学习状态是否进入历史头 | 在同一合法查询上检查初始条件投影与回传梯度。P3 单独检查受训的 608 维到未受固定事实保护的输出路径。固定摘要、变换学习坐标或错配同条件状态是敏感性诊断，实际复用仍由第 5.3 节的自然样本和等摘要配对裁定 |
| 地址、坐标与整块校正 | 完整输入和遮挡输入各做一次同信息检查。两份输入在共同数值精度下的可见字段、标记、允许的锚点、尺度和日历相同，就必须生成逐位相同的 160 个 FP32 坐标。原始高精度行情用于核对真值。固定 z、t 和日历，将同一查询单独、打乱和重复读出。对 P3 有效/无效块、当前锚点分别核对结果。以同一比例变换价格单位及锚点，检查相对价格和影线坐标；用物理量核零成交、净持仓和完整父子区间 |
| 读头能力与系统成绩 | 以各自正式头评价可交付系统。开发集两种子均达到价格改善线且交付种子 42 的当前描述整体或某类越过保护线时，才用第 4.2 节预定的共同直接头定位。改善说明同一状态存在更可读的部分，结论与模型首批成绩分开 |

**运行前先量区间注意力的成本。** 完整端点有 513 个位置。如果逐对展开每层关系网络宽 32 的 FP32 隐藏值，仅这一项便需 `513² × 32 × 4` 字节，每个实际同时计算的端点约 32.13 MiB。有效批次 64 可以用微批累积。若按查询行分块，每行仍须保留所有合法键参加同一次 softmax，并保持各层读取首层 Value 的通路。运行前以稠密小例核对输出与梯度，再实测前反向峰值并计入预算。训练反向若留住每块中间值，还需实测重算的时间与空间代价。

本次仅做算术。用同一组合成分数和 Value 核对较早一分钟、同刻闭合的一分钟和五分钟、填充、端点状态，合法键数依次为 1、3、3、0、4。固定状态位置后穷举其余四个位置的 24 种排列，按原位置对齐后的最大绝对差约为 2.2×10⁻¹⁶（FP64）。另核对逐查询调制广播、固定整块后单查与重复查的取值一致。以上记录为方案阶段的算术。首版代码随后通过缩小模型的前反向、遮挡及恢复测试，正式参数数已用 meta 设备核对，目标 CUDA 后端由同批预检实测。

<a name="architecture-decisions"></a>

### 3.7 之前讨论过的架构设计及其去向

这张表是架构的版本索引。后续调整某个机制时，同一行登记原用途、当前取舍和固定版本，使正文精简后仍能找回设计依据。

| 机制与出处 | 当前处置及理由 |
|---|---|
| 物理区间偏置、首层 Value 直达深层 | **现行，P2、P3 共用。** 原候选给读取位置和读取内容设了不同通路，现行逐层公式在 3.1.2。早期“前两层只看同尺度、后四层固定指数时间衰减”已被按可用时刻跨尺度、学习区间偏置的方案取代。[原设计取舍](https://github.com/BardanYu2025/obson/blob/76b6ad2f758346caa5d2437f3b269106badf6713/docs/babel/BABEL_ROADMAP.md#L248-L250) |
| 物理查询、逐层条件调制、保护固定摘要后学习剩余内容 | **现行。** 八维物理地址扩为十维，保留四块 FiLM。P3 把过去的“投影系数＋学习残差”具体化为 28 个区间摘要、4 个小时栏和对应的受约束读出。P2 保留全学习参照。[查询的来源](https://github.com/BardanYu2025/obson/blob/eb0eeb1f88f78db0ef9e37b5222080e18e7ff80c/docs/babel/BABEL_ROADMAP.md#L129-L138) · [投影记忆的来源](https://github.com/BardanYu2025/obson/blob/76b6ad2f758346caa5d2437f3b269106badf6713/docs/babel/BABEL_ROADMAP.md#L456-L470) |
| 旧版四槽历史解码器 | **已训练过的读法。** 先将已压缩的状态经全维线性映射展开为 4×192，由相对距离的正弦编码通过两层、每层四头的交叉注意力选择四个键。不同查询独立。旧联合训练改善了中途位置的回读，末端近期和跨窗口一致性有代价。现行 FiLM 继承独立寻址，改用逐层调制。两种读头尚无同数据的优劣结论。[四槽结构](https://github.com/BardanYu2025/obson/blob/e060ca98f660579f0784c9f72a2ead6f31f13502/docs/BABEL_HISTORY_QUERY768.md#L17-L25) · [当次结果](https://github.com/BardanYu2025/obson/blob/e060ca98f660579f0784c9f72a2ead6f31f13502/docs/BABEL_HISTORY_QUERY768_REVIEW.md#L5-L11) |
| 旧版按回看距离汇聚、分两次写入记忆 | **已做过的两个编码端实验。** 一项让四路分别直接读取最近 16、32、64、128 根隐藏值，和同参数的全范围读取比较，限定范围未取得稳定增益。另一项让四个内部槽先读第二层、再读第四层。相对于两次都读第四层，综合价格均方误差增大。相对于原结构同期续训，远端量仓改善而近端退化。这些结果保留为选择近远对照的依据。[按距离汇聚的对照与结果](https://github.com/BardanYu2025/obson/blob/e060ca98f660579f0784c9f72a2ead6f31f13502/docs/BABEL_CAUSAL_POOL768_REVIEW.md#L23-L37) · [两次写入的代码](https://github.com/BardanYu2025/obson/blob/e060ca98f660579f0784c9f72a2ead6f31f13502/src/obson/babel/state_organization.py#L29-L87) · [两次写入的结果](https://github.com/BardanYu2025/obson/blob/e060ca98f660579f0784c9f72a2ead6f31f13502/docs/BABEL_STATE_ORGANIZATION768_REVIEW.json#L1024-L1029) |
| 多内容状态、分周期汇聚 | **保留替代方案。** 多个状态在压缩前分别向历史取数，再展平成固定总容量，例如 8×96。对已有 z 改形状只改变坐标的排布。现行主干允许各周期先相互读。若实测单个端点位置组织不同内容有瓶颈，再比较相同字数、同一历史头与真实计算成本。[编码阶段多状态](https://github.com/BardanYu2025/obson/blob/1c442f0b63504cb706528e9ad495baa5b1d7e12d/docs/babel/BABEL_ROADMAP.md#L104-L114) |
| 价格区间关系 | **保留。** 除时间关系，曾考虑用截至当时的相对对数价格和价格区间重叠参与匹配。若用它解释增益，参照也要得到相同价格和尺度。当前 φ 的 12 项只用时间、覆盖及身份。[价格关系草案](https://github.com/BardanYu2025/obson/blob/76b6ad2f758346caa5d2437f3b269106badf6713/docs/babel/BABEL_ROADMAP.md#L353-L365) |
| 其他残差与门控 | **保留比较依据。** RealFormer 跨层累加注意力分数，查询相关输出门调节读回后的写入量。差分注意力对两张注意力图作差，mHC 混合多条残差流。旧的长短状态门融合发生在两个编码器的输出端。它们各改不同位置，本轮选择首层市场 Value 混合。[残差方法与既有融合记录](https://github.com/BardanYu2025/obson/blob/76b6ad2f758346caa5d2437f3b269106badf6713/docs/babel/BABEL_ROADMAP.md#L387-L400) |
| 粗细周期协调与组合式解码 | **当前先测，替代结构保留。** 在同一完整分钟分割上，同时衡量直接读父栏的误差、读子栏再聚合的误差及两条读法的差异。若出现有实际影响的矛盾，候选为增加一致性损失，或固定叶区间后按 OHLCV/持仓规则生成父栏。P3 现行校正仅作用于同周期完整块。[两种协调方式](https://github.com/BardanYu2025/obson/blob/76b6ad2f758346caa5d2437f3b269106badf6713/docs/babel/BABEL_ROADMAP.md#L431-L454) |
| 读头容量和查询之间的交互 | **保留诊断。** 旧稿比较过宽 256/512 的读头设计。现行只在第 4.2 节的触发条件下另拟合直接的宽 256 共同头。日后若试查询间自注意力，须给出固定查询集合并检查单独调用与批量调用的一致性。[读头设计记录](https://github.com/BardanYu2025/obson/blob/eb0eeb1f88f78db0ef9e37b5222080e18e7ff80c/docs/babel/BABEL_ROADMAP.md#L129-L143) |
| 状态几何、路径顺序与递归未来解码 | **按用途保留。** 第 5.6 节以同一批查询读出的内容定义距离。路径签名与在线递归记忆的条件在第 7.2 节。两层 GRU 的概率解码草案在第 5.4 节。完整回读和历史填空在现行第 4.3 节共用历史解码器，并与行情描述一起训练。[冻结状态的几何](https://github.com/BardanYu2025/obson/blob/76b6ad2f758346caa5d2437f3b269106badf6713/docs/babel/BABEL_ROADMAP.md#L218-L246) · [概率解码草案](https://github.com/BardanYu2025/obson/blob/76b6ad2f758346caa5d2437f3b269106badf6713/docs/babel/BABEL_ROADMAP.md#L324-L332) |

## 4. 训练方法与预算

<a name="joint-update"></a>

### 4.1 首批的一次联合更新

每个架构各自从头训练，共有张量按种子 42、43 成对初始化。每次更新固定 32 份回读、16 份填空、16 份描述，分别得到本任务的平均损失。设 A 是描述读头，D 是历史解码器。两组都用

`L = L_clean + 0.25 × L_mask + 0.10 × L_desc`。

E 接收三项梯度。D 接收回读和填空梯度。A 接收描述梯度。只经过一个模块的题，反传就更新这个模块及其上游。三项都只用截至 t 的事实。从第一步起三项权重均为正，未来预测权重为零。

以下是完整回读题内部的抽法。先按品种、再按合约、非空年月、组内合格端点抽样。过去有效视图等权，交易分钟年龄 1～16、17～64、更远按 0.40/0.35/0.25 分配，在每个视图中将权重按比例分给非空年龄组，同组内有至少一项合格标签的名义位置等概率。每端点以该权重抽 64 个过去查询，当前结束于 t 的合法区间全部读取。每项过去差分归到较晚的查询位置，追加窗内同周期的前一个日历槽。两者须有合法收盘且相邻关系可核实，不能越过未知缺口凑成一对。两组使用同一端点、目标、查询序列和合法项分母，将均衡总体与自然分钟总体分开汇报。

每份回读样本只编码一次完整历史，过去与当前两类查询共用这个 z 和同一份 D。`L_clean = 0.90 L_past + 0.10 L_current`。下表只展开 L_clean 内的名义份额，假定各组都有合法标签。

| 一起学习的内容 | 严格早于 t 的区间 | 恰好结束于 t 的区间 |
|---|---:|---:|
| 相对收盘路径、相邻收盘变化 | 54%，两项各半 | 当前收盘已知，只作锚点 |
| 实体、上影、下影 | 18%，三项均分 | 5%，三项均分 |
| 成交、起持仓、末持仓、持仓净变化 | 18%，四项均分 | 5%，四项均分 |

各字段在训练固定尺度上计算 SmoothL1（β=1）。成交和起末持仓用 log1p，净变化由预测的起末持仓派生后作 asinh 变换。价格差分也用相邻的两份预测相减。P3 在有效块先作物理校正，再取回原先登记的监督项。

**缺标签时怎样保持原来的训练目标。** 对同一端点，令 `wᵢ` 为第 i 个过去查询的抽样概率，`mᵢf` 表示字段或差分 f 是否有合格标签。抽样前从完整查询表计算 `Z_f=Σᵢ wᵢ mᵢf`。有支持时，稠密目标是 `Σᵢ wᵢ mᵢf ℓᵢf / Z_f`。两组共用从 w 有放回抽出的 64 个查询，每次命中有效项计 `ℓᵢf/Z_f`，无效项贡献零，最后除以 64。抽中的重复位置保留次数，解码计算可复用。这样期望正好等于稠密目标。例如两个等概率位置中只有一个有成交标签，误差为 4，按全体位置直接平均会得到期望 2，按有效支持归一则为 4。

`Z_f=0` 时摘除该端点的这一项。字段、内容组以及过去/当前两部分的名义权重，在各自同层有支持的项目间按比例归一，所有支持均为空的端点仅记覆盖。当前闭合查询按有效项逐类等权遍历。分母和支持只取决于共同的数据清单，不能按本批恰好抽到多少标签、P3 有多少有效块或模型成绩重算。资格表同时给出一次抽样完全错过该字段的概率 `(1−Z_f)^64`，两组均按字段记录覆盖和有效曝光。

该项对 32 份回读样本取平均。可以把有效批次拆成多个微批，在同一参数版本上累积梯度。每份回读、填空、描述样本在总损失中的系数依次为 1/32、0.25/16、0.10/(3 nₕ)，nₕ 为本步该描述期限的样本数。等三种题都算完，再对 E、D、A 各裁剪一次，执行一次 AdamW 更新和一次学习率调度。任务系数规定优化目标，实际梯度还受误差、尺度和解码路径影响。

摘要从可见输入确定，作为固定量，不向原始行情求训练梯度。价格路径梯度经过 `I−UUᵀ`，成交经过当前活动集合的单纯形投影，持仓经过非负约束。显式保存的方向在有效块上无需让网络再次拟合。每个涉及的有效块要读全 16 个暂定值，批内同块可合并。额外展开的兄弟位置只参加校正，只有原先抽中的项及登记差分计入损失。这样保持相同的监督曝光，也保留了真实的额外计算成本。无效块、当前查询走普通逐区间损失，均单独报告。

<a name="conditional-history-diagnostic"></a>

### 4.2 比较机会和退出

每步 64 份任务样本，32/16/16 的配额固定，同一端点可能被不同任务抽中。E、D、A 共用 AdamW 峰值 2e−4、β=(0.9,0.95)、权重衰减 0.01、5% 预热后余弦降至峰值 10%，三组梯度分别裁剪至范数 1。各组更新数 N 和样本曝光固定。主结果用 last-N，best 只作预登记的补充。记录投影前后各项误差、实际梯度、裁剪、有效块数、query 展开倍数、显存、吞吐、每分钟刷新时延。数值边界、真 CUDA 前反向、恢复和离机备份纳入同一次预检。这里的相同更新数并不保证相同算力。

计划 4 次联合主训练（两套模型各两个种子，每次包含自己的 A），冻结后重新拟合 7 个当前描述小网络，另有 6 次顺序任务闭式岭回归。两种 PCA 参照共用 1 次训练区拟合，另计 2 组按槽有效样本拟合的线性历史读出、特征提取和备份。上一版为 4+6，新增一个同摘要对照的小网络和轻量线性测量。只有在开发集种子 42、43 的 R 各自相对同种子 P2 降低至少 5%，且种子 42 的 U 整体退化超过 5% 或任一描述类别退化超过 10% 时（近零分母沿用事前绝对线），才给 4 个冻结状态各拟合一次相同的直接历史头（宽 256、无校正），定位共同读法能否保住价格优势。其他结果不触发此拟合。条件预算最多 4 次，单表解释，不回填主表。旧两档宽度网格退出。v6 研究协议固定主训练 1,000 步、冻结描述头 500 步。达到触发条件时直接历史头各 500 步。每个主训练最多 12 小时，冻结阶段总计最多 8 小时。研究预算由用户在 AutoDL 启动，部署时延另按用途验收。

<a name="masked-multitask"></a>

### 4.3 三类训练样本怎样产生

1. **三类样本各有合格条件。** 回读须有合法监督项，填空须存在一对合格片段。每份描述抽取一个期限 h，要求同合约 h+1 个连续合格收盘和 h 根量仓真值，从训练分区独立拟合六项目标尺度。每步 16 份描述按 6/5/5 轮换多出的一份。三档的评价也取各自有真值的端点。正式物理精度另按用途核历史单位。[样本资格](#next-deliverable)
2. **填空先遮原分钟。** 在最近 256 个一分钟槽里，均匀抽一对互不重叠的片段。每段为同一合格交易段内连续 8 个已观察分钟，严格早于 t。位置、是否合法和字段支持依赖日历与可用性，不能按被遮住的价量数值挑题。固定端点、片段与支持后，只在这 16 根上计算误差。沿用过去价格、形态、量仓的组内定义与 0.6/0.2/0.2 权重。各字段按有支持的目标分钟平均，差分需有合格的相邻前收目标，合法前一槽可追加作查询。空项按第 4.1 节同层归一。真实答案只用于算损失。
3. **堵住从粗周期或摘要看到答案的通路。** 先沿原分钟依赖处理所有周期的开高低收、量仓、前收与滚动波动。高低依赖所有可能决定极值的分钟。依赖隐藏收益的尺度改用训练期固定后备值并标记。保留当前收盘锚点，以及隐藏段之后截至 t 的合法观察。首层 Value 也从这份输入产生。P3 从本次可见数据重算全部固定摘要，不能完整算出的块四项与有效位都置零，走普通解码。固定可见记录及遮挡选择，单独改变藏起的价量，所得视图、字段标记、摘要、查询及解码元数据必须相同。相同可见行情可以对应不同缺失路径，填空误差衡量可推断程度，另报误差与成本。
4. **当前描述直接从完整 z 回答。** A 用一个宽 128 的 GELU 隐藏层同时给出 18 项。它只接收 z。18 个输出按 16、64、256 分钟三个期限依次排列，每个期限内依次是净涨跌、路径效率、已实现波动、最大对数回撤、成交总量和净持仓变化。P2 直接使用学习坐标，P3 的固定摘要采用与历史解码器相同的训练期缩放（第 3.2 节）。每份只对所抽期限六项计算标准化 SmoothL1（β=1），先在该期限的端点取均值，再将三个期限等权平均。它的梯度一直回到 E。历史解码器不参与这道题。

BERT 把遮词和句间关系两个目标合在预训练损失里，Gato 从多种来源抽取子序列组成同一个训练批次。这里借用的是共享参数在同一次更新里受到多种任务约束的做法。32/16/16 和 1/0.25/0.10 是本项目的初始设计。两组都用这套配方，本次比较能检验记忆分配与配套读出的差异。要测混训本身相对单任务的增益，需要另有同架构的单任务对照。[BERT 原文附录 A.2](https://aclanthology.org/N19-1423.pdf) · [Gato 原文第 2 节](https://arxiv.org/pdf/2205.06175)

## 5. 验证历史保留和冻结后的用途

### 5.1 数据先隔离，不能用shuffle掩盖泄漏

v6 按上海时间的分钟**起点**分区。2016 年至 2022 年 9 月末为拟合期，2022 年第四季度用来监测训练，2023 年初至 2026-09-12 03:00（含）用于比较两种架构，更晚的分钟归后期。比旧版少用 15 个月拟合数据，时间后期和 IF、SA、lh、sn、OI 五个预留品种留作独立确认。每个端点剔除完整输入、预热或标签跨区的样本。未来预测另按其标签跨度建表，原研究数据暴露仍按 V13 核验。[现行分区代码](../../experiments/20261202_state_allocation_v6/src/calendar_rules.py)

训练集合内部可以shuffle，shuffle本身不是泄漏；把相邻重叠窗口随机分进训练和测试才会破坏隔离。最终留出不能参与统计拟合、无监督预训练、模型选择或阈值调整。真实在线允许使用更早的已知历史，可另报该场景结果，但不能混称严格隔离成绩。

月份索引已单列预留品种 IF、SA、lh、sn、OI 的各个时期，训练和统计拟合均排除这五个品种。其覆盖数只用于界定问题和报告缺口，名单和验收标准在看候选成绩前固定。品种之间仍有共同市场冲击，不能把它们当完全独立世界。资格表将“已见品种的后来日期”“留出品种的开发日期”“留出品种的后来日期”分别列出日期、品种、合约和有效时间块覆盖。两种留出的交集只计一次，开发时不借用留出品种的成绩选模。原研究反复使用过的品种/时期只算开发证据。新增分钟多不代表独立样本多，区间估计需按时间块和合约组处理共同相关性。

<a name="reconstruction-evidence"></a>

### 5.2 历史、剩余内容与同容量参照

主分 `R` 使用各自正式读出，是真实历史相对收盘与相邻变化、按训练尺度标准化后各半的 MSE。遍历同一批端点的全部合法查询，按 4.1 的端点/视图/年龄权重汇总。分别报告两种价格误差的基点或经当时 tick 核定的跳数，当前实体和两条影线、成交和持仓的原单位误差，以及端点误差 P95、低波动、跳空和不活跃组。主表包含有效与无效块，披露两类覆盖与成绩。

填空在留出行情上预先固定片段，两组共用遮挡并按字段和交易段报告误差、覆盖与成本。隐藏收盘的简单参照只从截至 t 且遮挡后仍能按当前价定位的已见分钟收盘取值。隐藏片段前后均有合格收盘时按交易分钟距离做对数价格线性插值，只有一侧时沿用最近值，两侧均无时单报覆盖。用相同端点和片段比较。主分 R 用完整输入衡量已见历史的保留。

R 的收盘和相邻变化两项各自按原端点权重在有支持的端点上归一，报告各自覆盖后各占一半。若整份评测中某一项完全无支持，R 记为不可评。总分保留同一批原定合法目标。

<a name="price-gain-attribution"></a>

**历史误差降了多少，其中多少来自解码时的价格校正？** 对同一批端点保留 P2 的正式读数，以及同一次 P3 解码在校正前后的两份读数。P3 两份读数共用同一个已训练状态和同一组参数。用相同合法目标、锚点、尺度和权重，分别重算历史收盘误差与相邻涨跌误差，相邻涨跌用各版本自身的相邻收盘求差。已给的当前收盘照旧只作锚点。

`R(P2) − R(P3正式) = [R(P2) − R(P3校正前)] + [R(P3校正前) − R(P3正式)]`。

正数表示该项降低了误差，负数表示付出代价。右边第一项包含状态分配、已训练的解码器和训练中使用校正所产生的差异。第二项精确量出在这个固定 P3 上启用输出校正带来的分数变化。总分和两个组成指标都做这笔账，直接使用现有解码结果即可。要判断状态学到了多少额外细节，仍看下文的正交残差 R⊥ 和[未教过的顺序题](#order-beyond-descriptors)。[块校正的数学定义和算例](#block-price-correction)

**有历史真值，也要查输入能否确定过去的价位。** 首批输入保留价格比值，绝对价位只给当前收盘。对每个历史收盘，用共同可见的实体、对前收的跳空以及同源粗细栏可证明相同的价格边界，检查是否存在到当前收盘的已知价格比路径。粗周期可以补足细周期的断处，不能只按缺了几行判断。如果所有可见价比及预热都不跨断处，把较早整段开高低收同时乘二，输入可完全相同，旧收盘相对当前的对数价格却相差 `log 2`。那一段的实体、影线比和段内涨跌仍可保留。

资格表预先标记“到当前价的关系已核实／未能核实”。在与当前价同一合格段内，有来源真值的查询进入两组共同总分，另列两组覆盖、收盘基点或跳数误差。只有前一组可以直接检验已给价位信息的保留；后一组的好成绩还可能来自对断处的估计。一个块内部可算出两项价格摘要，也不能代替到当前价格的连接。

对“能重建到什么地步”，交付按观察精度回答。最近有细粒度输入时，可逐根查询分钟线的开高低收与量仓。较远位置若只观察到小时线，那里能核验的是小时线。一根线内的最高和最低谁先出现，需要更细的有序记录。每档回看距离分别报告价格差几跳、影线偏几跳以及较差样本的误差。已知当前收盘仅用于换回报价。P3 在有效块中可按存入精度保护两项收盘轮廓、总成交与首末持仓差，逐根价格精度仍待测量。[七项读出及块校正](#film-history-decoder)

<a name="ohlc-delivery"></a>

**直接对原始报价验收。** 给定同一状态、区间和允许的当前收盘锚，按第 3.2.2 节解出 O/H/L/C，逐字段与同合约同区间的原始真值对齐。报价最小变动单位已核实时，使用未取整的预测计算每个字段的平均绝对误差、绝对误差 P95 和一跳内比例。按周期、回看距离及价格联系是否已核实分列。沿用共同的端点、视图及年龄权重，在各自有支持的范围内归一，并附各字段覆盖。报价单位清楚而跳价待核时，只在同合约可比口径报报价误差。恰在 t 闭合的已知收盘单列“已提供”，其余三个报价照常评分。收盘及相邻涨跌全对时，历史真线 (100,110,90,100) 仍可能被读成 (103,105,95,100)。按一跳为 1 计，开、高、低分别差 3、5、5 跳。

若用途要求还原缺口前已观察的绝对报价，在看模型分数前把该类区间和所需覆盖写进交付范围。v2 在补齐分钟、无效报价、无旁证缺段或官方换月处切断绝对报价标签。只有在同一合格段内，才对到当前价的可见价比连通与否分组评分。该范围需要段锚时，按[锚点方案](#historical-price-anchors)另作同信息比较。确实未观察的分钟单列为缺失。

**单列 `R⊥`，检查没有写入的价格内容。** 对共同有效块，取各自最终预测与真值的对数收盘误差 e，计算 `‖(I−UUᵀ)e‖²/(14 s²)`，s 为训练固定的该周期价格路径尺度。先端点内各有效周期等权、周期内有效块等权，再用有有效块的原端点权重归一。无有效块的端点列入覆盖表与主分 R。另列去均值后的局部残差以区分整体偏移。P3 的校正本身不会降低同一暂定 p 的这个正交残差。把四项存入量回读正确列为接口验收，和剩余内容的能力分开记分。

| 参照 | 输入、容量与读取机会 |
|---|---|
| 零变化、同信息下采样插值 | 相同观察范围与锚点，缺失按相同协议 |
| 全学习 P2、分配记忆 P3 | 同一信息和状态字数，各两个种子 |
| PCA768 | 仅训练集拟合，768 个主成分。输入按同一日历槽排布，含数值、可见标记和时间，缺失只用训练统计处理 |
| 同摘要＋PCA608 | 相同的 160 个摘要坐标，另外 608 个主成分来自同一可见输入。固定特征、合计 768 维，和 P3 完全相同的块校正。其历史分比较整套状态和读出。对学习坐标的额外证据见相同读头协议的顺序任务 |

两种 PCA 各用训练样本拟合一组有截距的线性岭读出，以本身的状态预测固定槽位的七个历史目标，按每项有效样本和训练尺度处理，再按相同物理变换恢复合法 OHLC 与非负量仓。目标含当前槽并锁定已知收盘。标准化来源仅 train，各子问题的有效样本权重和归一到 1，截距免罚，统一 λ=0.01，无调参；报告实际求解次数/内存。匹配摘要对照再作与 P3 相同的校正。训练标签只用于这些读出，生成固定状态时只能接触共同输入。相同的作用域、侧信息和存储审计同样适用于原始输入对照。

<a name="historical-price-anchors"></a>

#### 5.2.1 午休、隔夜跳空与缺失行情的价格锚点

这里检查的是从过去某根线到当前收盘，输入中有没有一条已知的价格比路径。市场上说的“跳空”指价格发生了跳变。两件事可以分别核实。

| 截至 t 实际知道什么 | 怎样处理 |
|---|---|
| 同一合约正常午休、隔夜或节假日休市，两端记录有效 | 方案要求在日历和时钟证实相邻、报价口径相同时，向两臂提供真实前收至今开的价比，例如上段收 100、下段开 105 时的 `log(105/100)`。当前实现提供有旁证的日间休息跳幅。对已核实的隔夜等跨段，仅保留端点相对原价的标签资格，跳幅尚未进入输入。严格收益、波动预热及描述标签沿用各自资格 |
| 应有交易的分钟记录欠缺，两侧价格均已观察 | 先检查合法粗周期能否用共同价格边界连接两侧。若另行把“两端净变化”作为共同输入，可用最后已见收盘到恢复报价时首个已见开盘的比值，标明跨缺失段和实际跨度。它只能定位两端，缺段内的高低、顺序和逐分钟收益仍未知。这条桥不进一分钟相邻差分或连续收益预热 |
| 已观察的较早区间仍无可核实的价格联系 | 在现行输入下按第 5.2 节分层。若两端属于不同合约，或报价口径变化尚未核实，按各自来源分开处理 |

**一个锚点能补什么。** 对数价格之间若只给差值，在任一连通分量上给所有价格加同一个常数，差值全部相同。在这个差值系统里，若共有 k 个分量，给定当前收盘后还剩 k−1 个独立的价位差。每个其余分量只需一个可定位的已知价格，便能给段内精确的相对形态定价。档案中有原始 OHLC 的场景具备提供这个价格的条件。锚价取自截至 t 同一合约、共同观察范围内的已闭合栏，对数方案要求价格为正且报价单位已核实。若该段只观察到小时栏，就从已见小时栏取价。

**候选做法。** 在合格价比能相连的一段内，取最后一根已观察收盘 `C_s` 为锚。端点 t 的状态保存 `a_s=log(C_s/C_t)` 及这段的地址。这个比值在 t 计算，早于 t 的市场位置仍使用各自当时可得的字段。令 `p_i,p_s` 为历史头在同一份 z 上对被查询收盘和锚点收盘给出的暂定对数价位，均采用该组通常的读出与块校正。段内统一返回 `Ĉ_i=C_t exp(a_s+p_i−p_s)`。在锚点处可按存储精度恢复 `C_s`。其余位置的误差取决于 `p_i−p_s` 还原得多准。实体和两条影线按第 3.2.2 节恢复 O/H/L。整段移动同一个对数价差，保留段内相邻变化和完全位于段内的 P3 两项零和价格对比量。

例如当前收盘 110，缺失段之前最后已见收盘 100，更早一根的段内价格比是 98/100。用这两个比值相乘，`110 × (100/110) × (98/100) = 98`。这笔算术以段内价格比准确为前提。公开接口目前允许用 `z + 当前收盘` 换回报价。若希望单凭 z 就取得绝对价位，可以把当前收盘也存入 z 并计费，或直接存各段的绝对锚价。需要逐跳精确时，可在已核实的共同报价网格上保存可无损表示的整数跳差，由准确的当前报价直接还原锚价并与原始报价逐跳核对。

**容量和验收。** 一种可核算的格式是按周期给日历位置固定编号，为同周期一个连续、内部可连的已观察区间存三个 FP32 数（首槽、末槽、末槽收盘锚值），空槽用无效地址标明。每条占 12 字节，缺失位置不属于该区间。跨周期或不连续覆盖同一分量时，寻址可能需要多条记录。显式存 M 条时，从该配方原有学习坐标中扣 3M 个。全学习结构余 768−3M 个学习坐标，保留 P3 原 160 个摘要坐标时余 608−3M 个。当前收盘若随 z 存储再单独计费。M 根据非最终留出的资格样例定。超额时按离 t 最近的段优先，同刻取较细周期，再按固定槽序；未被覆盖的段沿用原读出并单报。解码只用 z 和声明的公共时刻、日历及报价基准，不能回查原行情来找地址。

这个办法登记为候选。本批已按可证明的价比链列出正常休市及未接边界。对未接部分，穷尽所有允许的跨周期连接后，才可计算确实需要段锚的端点和区间。若最后一类值得纳入交付，再固定一种基础架构，给双方的端点编码器相同的锚值和地址，在相同总字节下比较网络自行记忆与显式写入、校正。解析及 PCA 对照也取得相同报价信息。分别报锚点误差、其余已见 OHLC 的跳数误差及 P95、覆盖率和额外解码成本。锚点本身的回读列作接口核验。若结合遮挡任务，锚点和地址按可见输入重算。若要从顺序配对归因到学习坐标，新增的锚值、地址及空位也必须相同。首批比较及其预算见第 4.2 节。

<a name="frozen-uses"></a>

### 5.3 冻结后能做什么

**当前描述 U。** 评测使用冻结后从头拟合的 A′，与联合训练时的 A 参数独立。首批拟交付通过 U 验收的 A′，随选定的编码器和历史解码器打包，并附它的输入变换、目标尺度及逆变换。主训练得到的 A 在同一留出另报自身误差。最终留出前就固定交付用哪一份参数。在包含必要前收/起始持仓的 16、64、256 个交易分钟窗口内，读取净对数涨跌、路径效率、已实现波动、最大对数回撤、log1p 成交总量、标准化 asinh 净持仓变化。全平时路径效率取零，回撤含段起始收盘。每个期限用自己的训练尺度和有真值的端点拟合六项 SmoothL1。开发期分别算三档六项标准化 MSE，三档算术平均为 U，并逐项报原单位误差。四个神经状态、PCA768、同摘要＋PCA608、同信息原始输入各拟合一个宽 128 的小网络，共 7 个。共同种子 314、更新数 N_U 和训练/选模机会。原始输入第一层参数更多，要披露。按定义直接计算的数值是真值参照。U 衡量已学过的描述在新行情上的精度和易读性。P2、P3 都用过这 18 项标签来训练编码器。PCA 和原始输入对照只在拟合描述读头时使用这些标签。

<a name="reconstruction-implies"></a>

**历史重建足以回答哪些题。** 设 H 为实际观察到的有序价量，M 为约定允许的日历、报价锚点等侧信息。若 D 从 (z,M) 能逐项准确恢复 H，则任何只由这些数据决定的规则 f，都能通过先解码、再计算 f 从 (z,M) 得到同一答案。此时可以逐根还原后直接算回撤、成交总量或一个定义明确的头肩顶，无需为每条规则训练读头。用到绝对报价、起始前收、指标预热或更细时间顺序时，这些也须包含在已恢复的信息中。填空用的是另一份已经拿掉部分行情的输入。同一份剩余行情可能对应多种被遮路径，完整历史的精确回读也无法唯一确定它们。

实际重建有误差。若每个对数收盘的误差至多 ε，同一区间的最大对数回撤是有序价差的最大值，其误差至多 2ε。极值顺序可能更敏感。设 37 个收盘中 35 个为 100，另外相邻两个是 101 和 99。交换这两根后，均方根误差只有 √(8/37)≈0.465 个报价单位，最高与最低的先后完全相反。验收时，在同一支持范围并排看原行情按定义算的真值、用 D 重建后按同一公式算的结果、A 或 A′ 从状态直接读的结果。重建路径缺少起始前收等必要量时单报覆盖，不能把真实缺项补给解码路径。这个分项诊断不改 R、U 的主表资格。

**不进入预训练的路径顺序问题。** 在最近 37 个具有完整支持的分钟收盘上，标签为“最高收盘第一次出现早于最低收盘第一次出现”或相反。时间相同只可能整窗全平，此时标为不可判并单报覆盖。允许极值重复，统一取第一次；只读取分钟收盘，无需推测同一分钟内成交先后。37 分钟和标签定义事前固定，未进入编码器的损失、摘要或选 checkpoint 的目标。冻结后仅用训练期标签拟合探针，在开发集判断，封存后的最终时间/品种样本确认泛化。

四份学习状态、同摘要＋PCA608、仅 160 个摘要（其余坐标置零）各用同一闭式岭回归，标签 ±1，train 特征居中缩放，常数列置零。两类等质量，类内按原端点权重归一，总权重 1，截距免罚、λ=0.01。以零为判别阈值，平分默认预测高点先到。主读数为两类召回的平均值（平衡准确率 BA），报告类数、平盘率、净涨跌与波动分层。另设只看首末净涨跌的规则，涨判低先、跌判高先、零变按训练多数类且平票判高先。原样本直接算顺序是满信息真值。若较长走势只凭净方向已能答对，分层和规则对照会把这一点显露出来。

**全摘要相同的成对检验。** 在预先抽取的合格端点和日历上构造合法跳价的两份历史。从最近 37 分钟内最早的槽起，依次考虑相邻两槽。两槽须位于同一价格系数等权区，且与下一分钟同处所有粗周期栏内，三分钟时间连续、已确认有成交。用其余 35 个收盘最高价上方一跳与最低价下方一跳作两种顺序的收盘，按前收、开收极值重建这三分钟的开高低。两例的其余行情和全部量仓共用。若价位或当时限制无法核验就跳过，选第一组合格位置，每个端点最多一对。从两份改动后的原分钟各自重算开高低收、前收、波动预热、各视图及摘要。只纳入两种顺序标签确实相反、实际打包的 160 个 FP32 坐标逐字节相同、粗周期 OHLCV/持仓相同且两例均通过数据合法性检查的对，公开覆盖与排除原因。固定同一个已拟合的顺序读头，对高点先到的样本打分更高记 1，相等记 0.5，反序记 0。任何只依赖这份摘要的读头都恰好得 0.5。P3 若能稳定超过它，差异只能从剩余的学习坐标读出。配对样例用于归因，真实未改动行情上的平衡准确率负责衡量泛化。两者均使用原有读头，无新增拟合。

<a name="order-beyond-descriptors"></a>

**排除靠已教描述猜顺序。** 18 项描述已和编码器一起训练。只匹配 160 个分块摘要时，顺序答对仍可能借助回撤等已教线索。在上述固定配对中，另取两个状态对应的 18 项**原始行情真值**也全部相同的子集。先按预定口径计算物理描述（FP64）并精确匹配，再看模型分数。公布合格对数、占原配对的比例，使用同一个冻结顺序读头和同一计分方式。只读取这些相同数值和相同分块摘要的规则对每一对必然打平。若要进一步声称读出已教描述以外的顺序，须事前把这个比较纳入相应的配对市场时间块联合区间，两种子方向均为正且下界超过 0.5。若这组缺少独立支持，只报告原来的自然行情结果与分块摘要配对结果，不能据此宣称读出了超出 18 项描述的顺序。

一个可复算的合成例中，背景收盘均为 100，较早两根依次收于 102、98。最近 37 个分钟收盘里，邻近两根在第一条路径上为 101、99，在第二条上为 99、101。选在同一粗周期区间和相同分块权重内，成交和持仓相同。两种走法的涨跌幅绝对值只换顺序，更早的共同回撤决定较长窗口的最大回撤。复算后，全部 18 项描述与打包的 160 个坐标分别相同，三个粗周期的原始价量也相同，37 分钟顺序相反。11 月 27 日在真实来源上固定抽样的 12,157 个端点中构造并独立复算出 196 对满足上述数值条件的路径，后期的 3 对只落在两个市场周。这些是旧口径的构造诊断。11 月 29 日按 v2 核对，196 对的原始端点均缺现行完整描述资格。每对的当日跳价与涨跌停也待核。模型是否能答对尚待测量。[候选端点](../../experiments/20261127_history_qualification_v1/reports/completed_months_20261127/strong_order_candidates.jsonl) · [复算证据](../../experiments/20261127_history_qualification_v1/reports/completed_months_20261127/independent_review.json)

**固定压力样例。** 合法最小跳上调一根未触及父高的分钟上影，叶高与父高的预期物理变化为一跳与零跳。调换同摘要局部路径，检查读回与真实分钟顺序。平移一个端点，核对共同历史在相同坐标下的误差与块边界跳变。按训练来源事先分层抽样，同时展示正常和失败例。控制扰动只检验指定性质，不能代替自然留出。

<a name="technical-patterns"></a>

#### 5.3.1 用同一个冻结状态描述和解释技术形态

先让当前描述有时间尺度。近 16、64、256 个交易分钟的净涨跌、路径效率、已实现波动、最大回撤、成交总量和净持仓变化给出六组连续事实。路径效率衡量净位移占来回走过路程的比例。例如长窗向上、短窗回落且短窗成交高于同品种同时段参考，可以描述为“较长上行中的短时放量回撤”。类别的阈值可按用途事前定义，需要从行情估计的参照只用训练期数据。方向、波动和活跃程度可分别标记，临界值和证据不足的样本单列。每根已收盘 K 线的状态都可有这样的描述。

<a name="direction-classification"></a>

**先检验一种能复算的行情分类。** 取最近 64 个连续合格交易分钟的对数收益 r，含第一根所需的前收。用 `s=Σr/Σ|r|` 描述方向，整窗全平取 0。固定 s≥0.5 为“上行主导”，s≤−0.5 为“下行主导”，其余为“方向不明显”。上界的含义是累计向上路程至少为累计向下路程的三倍（全平另算）。直接从冻结状态读出的净涨跌与路径效率即可计算这个类别。先还原目标尺度，取净涨跌的符号乘以限在 [0,1] 内的效率。

开发期真值总数为下行 2,864、方向不明显 9,789,473、上行 3,593。均衡表在看模型分数前各锁定 128 个同合约互不重叠的 65 收盘窗口，每类各跨 128 个交易周。P2、P3 和两个种子共用同表。从历史头 D 重建的价格、训练描述头 A、冻结读头 A′ 分别判向，保留逐例预测、混淆矩阵及各类召回。三类等权的宏平均召回中，恒报中性的参照为 1/3。自然表从各类总体分别等概率抽 128 个，按总体数除以抽样数加权还原实际频率。顺序题另测未教内容。[均衡表](../../experiments/20261202_state_allocation_v6/configs/direction_panel.json) · [自然频率表](../../experiments/20261202_state_allocation_v6/configs/direction_natural.json)

下表列出 F11（冻结状态的用途与交付）的两个候选用途，分别是识别头肩顶和回放缠论形态。共同假设是单个状态保留了截至该收盘时刻足以定位形态的有序细节。每条标记带观察周期、拐点所属时刻、首次能够确认的时刻、关键价位和适用规则。形态材料、额外读头及其预算待该用途另行立项。

| 形态 | 在当时怎样解释和核对 |
|---|---|
| 头肩顶 | 先约定上升背景、用收盘还是高低寻找峰谷、两肩容差、峰谷间距和颈线确认方式。按时间定位左肩、第一谷、头、第二谷、右肩，两谷确定颈线。可选“收盘跌破颈线”作为确认条件。此时之前可以记录候选和已出现的拐点，越过失效条件时记录撤销。成交量是否作必要条件随规则版本登记。[Lo 等的五个极值定义](https://www.nber.org/system/files/working_papers/w7613/w7613.pdf) · [ChartSchool 的颈线定义](https://chartschool.stockcharts.com/table-of-contents/chart-analysis/chart-patterns/head-and-shoulders-top) |
| 缠论 | 固定包含关系的处理方向、同价及成笔条件、线段划分和递归级别。先核顶底分型及笔端点，再核线段和指定级别的中枢上下沿。按处理后的三根 K 线识别顶分型时，峰位在中间那根，最早确认要等右侧的有效 K 线可用。高一级中枢按至少三个连续次级别走势类型的重叠来核对，最低级别的单位另定。逐根回放，保存当时的候选、延伸和确认记录。[缠中说禅第 62 课](https://blog.sina.com.cn/s/blog_486e105c01000bf2.html) · [第 17 课](https://blog.sina.com.cn/s/blog_486e105c010007p1.html) |

![两段合成行情有同样的十五分钟开高低收和量仓，分钟收盘在左图出现三峰和颈线，在右图仅有一个峰。](figures/babel_shape_resolution.png)

**同一张粗线可以来自两种形状。** 在同一段先行上涨后，构造两条分钟路径，15 分钟的开高低收均为 100、107、99、99，成交和起末持仓也相同。按分钟收盘取峰谷，一条依次走过 104、101、107、101、104，另一条只走出一个峰。第一条的右肩在第 12 分钟，第 13 分钟收盘后才有右侧下降的证据，第 14 分钟才首次收在颈线 101 下方。若只给这根粗线，两条路径无法区分。若这段分钟历史确实进入了状态，才可测它能否读回区别。这个例子使用“看到一根右邻才确认局部拐点”的示意规则，分钟序列见 JSON 的 `bounded_checks`。

精度要联系到判断本身。若三个峰的位置固定，头比两肩中较高者高 δ 跳，三个峰各自的读回误差均不超过 ε 跳，则读回的头至少还高 δ−2ε 跳。δ>2ε 才能由这个误差界保证头仍然最高。这个界只负责三个已定位峰的高低关系，峰时、颈线和突破时点需要各自核验。所需起点或分辨率落在状态的可见历史之外时，给出“覆盖不足”。

**如何分清状态记住了什么。** 在同一批截断到当时的行情上，对照三份结果。第一份在原始行情上执行固定规则，生成当时的参照。第二份从冻结状态重建已观察的 K 线，再执行同一规则。第三份仅让小网络读取冻结状态，给出形态阶段、关键点的相对位置和相对价位。用未参与拟合的时期与品种，分别看误报与漏报、峰谷定位差几根、关键价位差几跳、相对规则首次确认的时间差，并保留相似但失效的反例。拟合形态读头时，以相同信息的简单统计或主成分表示作同预算对照。若重建后套规则失败，直接从状态却能读出形态，说明状态保留了至少一部分可用线索。若两种读法均失败，仅能报告这两种读法的失败，读头能力和标注分歧仍可能影响结果。把证据标回原图供核查，原图只用于参照和呈现。若对象是特定交易者，需要他在只看到当时行情时给出的标注，涵盖认定、否定和放弃的图例，并记录采用的其他信息。多人解释同一流派时，同时看他们独立标注同一张截断图的一致程度。规则复现、个人标注的一致程度和交易收益各有不同的评价依据。

<a name="future-uses"></a>

### 5.4 后续预测用途的评价保留，当前不作晋升门槛

此前保留的具体解码草案为两层、隐藏宽度 256 的 GRU。z 用于初始化递归状态并在每一步提供条件，输出标准化单步对数收益的 Student-t 参数（位置、正尺度、自由度大于 2）。训练时用真实前缀计算条件项，自由生成只反馈自己的采样收益。在以单一 z 检验未来用途的版本里，历史 K/V 不另行传入。GRU 的运行状态是该生成器的内部记忆。舆情等当时信息的接口随独立用途版本确定。[原解码草案](https://github.com/BardanYu2025/obson/blob/76b6ad2f758346caa5d2437f3b269106badf6713/docs/babel/BABEL_ROADMAP.md#L324-L332)

本节保留经过数学审查的后续评价要求，当前不安排这些头的拟合或用分数选择embedding。后续立项时，候选状态应获得相同容量、初始化与预算的概率AR/直接分位数头，与简单预测器及同信息直接历史模型比较；加入F_t时还需1.1节的融合对照。原1、5、15、60交易分钟范围待该用途版本锁定：

| 指标 | 通俗含义 |
|---|---|
| CRPS | 各预定期限的单步/累计对数收益分布质量；它是边际评分，不独自检验路径联动 |
| NLL | 连续收益密度的对数评分；真实前缀条件项之和恰是整条实现路径的联合NLL |
| 路径energy score | 对同一固定坐标的整条收益向量评分，补充边际CRPS；有限样本下仍须检查检验力 |
| 区间覆盖与宽度 | 说有某种把握的范围是否可信，是否只是把范围画得很宽 |
| 方向概率、累计收益/回撤分布 | 方向与完整路径风险的描述是否比简单参照更可靠 |
| 不同外推长度的skill | 相对简单参照的增益能保持到哪里，哪里开始无优势 |

自由运行不读真实未来、不重置隐状态、不重新锚定真实价格；另报每分钟收到真实新bar后的刷新预测。这两种使用方式不能混在一条成绩里。去掉z或在匹配条件内错配z，可以检查未来头是否几乎只靠前一步收益而忽略embedding；错配测试是诊断，不单独证明全部信息价值。

概率改善不直接等于交易收益。费用、滑点、换月、可成交性与时间向前交易检验属于后续用途阶段；首批不按模拟利润挑编码器。[概率评分原则](https://sites.stat.washington.edu/raftery/Research/PDF/Gneiting2007jasa.pdf)

评分约定补充：对实现路径y，`−log q(y_1:H|z,M)=−Σ_k log q(y_k|z,M,y_<k)`是链式分解。用真实前缀**计算这个联合评分**是合法的，不等于自由生成时获得未来输入；不能把随机生成的前缀代入后仍称同一实现路径的精确NLL。固定期限的边际密度需要积分，不能把某一个条件Student-t当成多步边际分布。

若收益标准化为`u=r/σ_t`且σ_t>0在预测起点固定，单步`NLL_r=NLL_u+logσ_t`，H步加H次；`CRPS_r=σ_t CRPS_u`。同样本共同尺度下NLL差可抵消常数，但绝对密度、跨样本加权和物理CRPS不能省略变换。未来价格只展示分位数/覆盖，收益或累计对数收益承担评分，推导和矩条件见已固定的解码器设计。[上一版第 3.5 节](https://github.com/BardanYu2025/obson/blob/76b6ad2f758346caa5d2437f3b269106badf6713/docs/babel/BABEL_ROADMAP.md#L324-L335)

路径评分采用损失方向`ES=E||X−y||−(1/2)E||X−X′||`，X/X′为独立生成路径，欧氏坐标和正尺度固定于训练部分。需要有限一阶矩；蒙特卡洛样本数与误差须共同固定。它的严格适当性是总体分布性质，不保证有限测试足以识别所有时间依赖；保留回撤/波动等路径诊断。逐点边际相同而相关性相反的两种生成器，CRPS可以完全相同，这正是补这一项的原因。

<a name="delivery-criteria"></a>

### 5.5 判断能交付什么

本节表格用于正式交付的用途验收。首轮开发选型先按冻结的历史改善和描述保护线决定下一阶段采用 P2 还是 P3，所得选择再进入独立用途确认。表中的 R 是历史价格误差，U 是当前描述误差，R⊥ 只看共同有效块中两项固定价格系数未约束的部分。这三项越低越好。BA 是区分“最高收盘先到”和“最低收盘先到”的两类召回率平均值，越高越好。

先在候选成绩出现前写下两张绝对质量表。一张按原始开高低收四个报价、最近形态、量仓、尾部误差及适用覆盖界定可用历史。另一张按六类当前描述的原单位误差界定实际交付读头的使用范围。再锁实际部署的刷新时延、资源、覆盖与独立组支持量。物理尺度或样本支持不足时只签发研究级范围。数值上限根据实际用途和独立留出以外的资格样例确定，先于候选成绩冻结。当前仍开放。

| 结论层次 | 事前方案 |
|---|---|
| 系统可用 | 在独立确认范围内同时满足历史、当前描述的绝对线及成本。P2 或 P3 都可以成为交付版本 |
| P3 值得替换 P2 | R 相对 P2 下降至少 5%，两成对种子方向一致且有相关组支持。最近 16 分钟价格、当前实体、U 整体各至多退化 5%，上下影各项、量仓、困难尾部、U 各类各至多退化 10%。新增共同有效块的 R⊥ 至多退化 5%，不许硬写入量的收益抵销。分母接近零时用事前锁定的绝对线 |
| 学习的剩余记忆有额外复用证据 | 在上项成立的基础上，R⊥ 优于同摘要＋PCA608，冻结后的顺序 BA 优于 P2、同摘要＋PCA608、仅摘要和净方向规则，全摘要相同的配对顺序分高于 0.5。两种子方向一致，配对市场时间块的不确定区间支持正向差异。R⊥ 比较包含各自读出器的影响，顺序证据使用相同的读头协议。只凭固定事实的精确回读，结论限于有明确约束的系统 |
| 收束 | P2 达标而 P3 未可靠获益则交付 P2。仅 P3 达到绝对使用线时可按合格用途交付，比较优势仍按前两行单独判断。P3 只在明示事实上改善，就报告机械收益与其他字段代价。双方均未达绝对线则结束这份配方。独立支持薄弱则 V13 保持开放 |

统计单位是共同市场时间块。每次抽整块同期品种和合约，各方法与配对种子共用抽样，种子不当独立行情。按真实最长输入/预热及训练或开发区的更长市场依赖预定块长，同报双倍块长敏感性。报告 95% 配对区间及实际时间块数。复用强主张用预设比较的联合下界（块自助重做所有差异，max-t 同时界，退化约束用相应上界），统计量标准误无法估计则结论未确定。交付种子 42 的价格收益点估计须达到 5%，联合下界大于零，各保护项的联合上界在退化限内。种子 43 用于复核方向。最终留出只作一次确认。绝对线、分母下限、置信实现细节、所需块数与资源必须先登记，不能按最终分数调整。

### 5.6 应用方式与真正的增值，避免自我证明

| 用途 | 具体可交付的东西 | 必须过的检验 |
|---|---|---|
| 历史形态检索 | 找出路径形态相似且标明风险/量仓差异的已发生片段 | 排除重叠近邻捷径；对真实内容误差、原始统计/PCA检索与原始z余弦比较 |
| 当前状态描述 | 用小读头输出已发生的方向、波动、活跃变化 | 跨时间/品种固定预算，与直接计算规则比较，不声称唯一真实牛熊标签 |
| 状态变化/异常 | 提醒当前内容与近期分布发生多大变化 | 控制波动尺度、窗口移出、粗bar闭合及质量缺口，变化不等于转折信号 |
| 小样本复用 | 同一个冻结z适配事前留出的新用途 | 同信息简单表示和原始输入对照；测试标签不参与预训练目标设计 |
| 后续概率未来条件 | z与当时可得外部因子结合，给出可能走势与不确定性 | 当前不评价；以后比较z、因子、二者融合与同信息原历史，历史相似不等于未来相同 |

若只想知道已发生的净涨跌或波动，直接算原始统计既准确又便宜，模型不需要在这个定义题上“击败真值”。embedding的额外价值应是：固定容量保存更丰富历史、统一支持多个用途、减少新任务的样本/读出成本、或在同信息条件下提高后续泛化。18 项描述已进入预训练，在新样本上达到使用精度说明这些已学用途容易读取。未提供标签的 37 分钟顺序题另行检验新用途。

逐分钟应用需报告完整状态生成时延、原始输入/预热成本、冷启动与缺失、窗口移出和粗周期闭合引起的变化。内部因果mask不提供自动KV复用；误把重算当常数成本会影响多品种部署。趋势/震荡在界面可用描述量和事前明确规则呈现，必须标成操作性定义，不是客观唯一市场状态；信号价值另做独立后续检验。

若把状态坐标作可逆变换并让解码器作相应逆变换，同一历史的回读可以完全相同，而状态之间的余弦距离可能改变。因此检索需要事先指定想找的相似性，例如同样的价格路径、相近的回撤或量仓变化。固定查询与检索库时间/合约边界，剔除重叠输入支持与近时间重复，锁定相似性的物理定义和权重；用真实内容距离衡量检索排序、覆盖和失败组。形态相似/波动相反等受控扰动只检查所声明的不变性，不充当真实留出。未来结果不得参与历史相似定义后又用来证明预测增益。

检索可直接使用历史头定义一项可核对的距离。固定共同可见的查询集 Q、参考坐标、字段尺度和非负对角权重 W，令 f_Q(z) 是这些查询的物理坐标读出，则 `d_Q(i,j)=‖W^(1/2)(f_Q(zᵢ)−f_Q(zⱼ))‖₂`。它在等价的编码/解码重参数化下保持不变，能区分到什么程度取决于所选查询。不同状态在所选字段上可能给出相同答案，距离可以为零，因此它是伪度量。若每对状态临时更换 Q，三角不等式就失去保证。在固定条件的可微点，其局部二次型为 `JᵀWJ`，可奇异。按形态、风险或量仓选择各自的 Q 和 W，再用真实历史内容检验检索质量。

快速检索也保留了原有设计。若逐次解码的时延过高，可固定编码器，让每项用途用自己的小投影 `uₖ=gₖ(z)` 近似相应的内容距离。它只读取 z，验证时同时比较真实内容排序、精确解码距离和检索时延。这项拟合属于后续检索用途。[原检索投影](https://github.com/BardanYu2025/obson/blob/76b6ad2f758346caa5d2437f3b269106badf6713/docs/babel/BABEL_ROADMAP.md#L228-L236)

<a name="first-batch-decision"></a>

## 6. 首批实验要选什么，做到哪里就结束

P2 与 P3 使用相同的六层区间关系/首层内容主干结构、FiLM 结构、描述头、查询相位、三类样本及损失，各自联合训练 E、D、A。变化的整体是“全部由网络学习的 768 维”与“160 维已知事实＋608 维学习内容并作对应读出校正”。显式路径会替网络承担一部分监督，也会减少学习容量。这里不能把差异单独归给某一个系数、相位或投影。P0/P1、旧四臂和独立读头网格保留各自的固定 Git 身份。只练回读的上一稿 P2/P3 固定在 [8a15f57](https://github.com/BardanYu2025/obson/blob/8a15f57c6e1780e97b3cb17d236593d416aad87a/docs/babel/BABEL_ROADMAP.md#L403-L446)。这些配方在本轮新数据上尚未执行。

**实验准备做到哪里算够。** 当前首批的原始来源、分期限共同样本、配对初始化与曝光、三任务权重、更新数和资源上限已封存，已具备限定来源单位研究的主体实现。v6 的跨段输入、配对初始化、开发评测题目与 GPU 微批实测规则已落实，入口会先在真实 CUDA 上复核。每臂每种子固定 1,000 次更新，loss 仍下降也不自动续训。样本或设备预检失败先停止相关执行，不能修改封存版本后冒用原身份。正式用途交付还需要在明确的品种和日期范围内，事前登记历史单位、原始四价和描述允许误差、独立时间块及成本要求；这些未通过前只能报告研究表现。指数及“相同摘要、相同描述、顺序不同”的稀少配对只限制相应主张，不重新阻塞已有真值的首批研究。[各用途的证据](#next-deliverable) · [现行配额和资源](../../experiments/20261202_state_allocation_v6/configs/protocol.json)

**实验结果要改变哪个决定。** 先按实际误差和成本看每套方案能交付什么，再判断给摘要留空间值不值得。比如远处收盘更准，最近几根的价格或影线却越过底线，结论就要把这项代价算进去。

| 一批跑完看到什么 | 作什么决定 |
|---|---|
| 两套都达到使用线 | 摘要方案通过事前的替换判据就选它，否则选全学习方案。 |
| 只有一套达到使用线 | 按独立确认过的用途交付达标的一套。若选摘要方案，学到的坐标是否有额外价值，另看剩余价格细节和未教顺序的对照。 |
| 有足够证据表明两套均未达到使用线 | 结束这份配方，记录具体丢失了哪类行情。 |
| 个别用途缺少足够独立的市场时段 | 该用途保留未验，其他证据充分的用途按原判据结案。 |

唯一预留的模型补验是在开发集出现事前指定的分歧时，冻结各自的状态，各拟合一次同规格的历史读头，看价格优势能否保住。它只用来定位原因。重开已结束的分支，须有能区分旧解释、足以改变下一决定的新证据或实质方法变化。[验收与停止线](#delivery-criteria) · [补验的触发条件](#conditional-history-diagnostic) · [实验分析原则](BABEL_EXPERIMENT_WORKFLOW.md#analysis-principles) · [回复原则](BABEL_EXPERIMENT_WORKFLOW.md#reply-principles)

两种方案、配对种子和上述对照属于同一个问题，实施时同放一个独立版本，各次运行分别留档。达到使用线的候选按预定留出确认，完成恢复验证并取得完整模型的离机备份回执后交付。[实验独立及冻结规则](../../experiments/README.md)

## 7. 借鉴与保留：旧经验怎么进入，新数学方法何时进入

### 7.1 真正继承的经验，不是照搬旧配置

| 已有教训及证据入口 | 本方案具体怎样吸收 | 不据此下的结论 |
|---|---|---|
| [上下文/目标同时改变导致归因越界](https://github.com/BardanYu2025/obson/blob/e060ca98f660579f0784c9f72a2ead6f31f13502/docs/BABEL_RECOVERY_CONTEXT_REVIEW.json) | 各组统一输入依赖、真值和曝光，区分固定摘要、学习残差和用途证据 | 不宣布只要扩历史就有效或无效 |
| [全位置覆盖结果受其他监督影响](https://github.com/BardanYu2025/obson/blob/e060ca98f660579f0784c9f72a2ead6f31f13502/docs/BABEL_STATE_COVERAGE768_REVIEW.json) | 所有合格端点有完整上下文，查询抽样职责明确 | 不把组合收益全归给全位置，不谎称过去只训练末端 |
| [多尺度损失改善远段却伤最近内容](https://github.com/BardanYu2025/obson/blob/e060ca98f660579f0784c9f72a2ead6f31f13502/docs/babel/archive/BABEL_ROADMAP_BEFORE_REWRITE_20261125.md#20-f01f03继续学习embedding先检验主目标的尺度分配2026-10-12) | 物理误差、最近16分钟与字段底线单列 | 不把小波/频域变换视为免费新信息 |
| [反馈保护仍未守住内容](https://github.com/BardanYu2025/obson/blob/e060ca98f660579f0784c9f72a2ead6f31f13502/docs/BABEL_CONTENT_GUARD768_REVIEW.json) | 记录真实梯度、裁剪和内容保护 | 不认定换动态权重就能保证不退化 |
| [patch4与local4均有近端损害](https://github.com/BardanYu2025/obson/blob/e060ca98f660579f0784c9f72a2ead6f31f13502/docs/BABEL_INPUT_PATCH768_REVIEW.json) | 近期分钟逐根保留，P2 与 P3 同期训练并共用改造过的注意力 | 不判死所有片段化或将问题唯一归于token少 |
| [固定读头差不等于状态信息丢失](https://github.com/BardanYu2025/obson/blob/e060ca98f660579f0784c9f72a2ead6f31f13502/docs/BABEL_RECOVERY_INTERFACE_REVIEW.json) | 两组的历史解码器结构相同、权重各自训练，冻结后的用途读头有相同拟合机会 | 不把读头兼容或线性分数当全部信息量 |
| [深度与预算需要分开解释](https://github.com/BardanYu2025/obson/blob/e060ca98f660579f0784c9f72a2ead6f31f13502/docs/BABEL_DEPTH768_REVIEW.md) | 固定本轮尺寸、共同更新，另报真实成本 | 不称4层最优，也不因6层更多就保证有效 |
| 完整权重没有离机备份，旧AutoDL清理后丢失 | 每阶段导出完整资产并验证恢复、离机哈希回执 | 不把Git和轻量报告当模型备份 |

原V01～V12/V14纠错已按当时范围结案，V13独立验收仍开放；新科学负结果不会自动重开这些修复。详细处置与全部固定ID在归档中保留，不用新结论覆盖旧失败。

<a name="conditional-directions"></a>

### 7.2 保留而不自动排队的研究方向

| 方向与原编号 | 什么时候值得进入 | 为什么首批不一起加 |
|---|---|---|
| 重叠共同历史与状态增量，F03（相邻状态怎样保留共同历史） | 新系统出现同一已观察内容随时间保留不稳，且现有输出支持定位 | 已有一致性配方有取舍，不再只压两个向量距离 |
| 跨分辨率共同内容监督，F04（同段行情的跨周期对齐） | 能声明共同物理内容和细尺度额外信息，辅助目标不抹掉后者 | 首批先检验同源多尺度组织，先做无新增参数的聚合审查，额外监督条件保留 |
| 路径signature/logsignature，F04（同段行情的跨周期对齐）、F05（模型的记忆容量分配）、F10（价格与量仓还原） | 粗视图丢掉的分钟顺序对声明任务确有价值 | 要与获得同样分钟路径的学习汇聚比较，不能给它额外信息再归功于数学变换 |
| 递归状态空间或Neural CDE，F02（历史窗口的长度与精度）、F07（无新行情的未来推演） | 有限窗口重算成本或记忆更新缺口成为实际约束 | 需核对插值因果性、缓存总量、遗忘和冷启动；不预设真实市场动力学 |
| 预测真实未来embedding，F07（无新行情的未来推演）、F08（预测误差是否更新编码器） | 有新证据说明状态距离与新增价格信息有关，定义完整未来真值 | 候选概率生成器的内部状态与下一时刻由真实行情算出的状态各有定义。旧确定性外推无优势的结论保留 |
| 外部因子融合与未来监督，F06（随真实新行情更新预测）、F08（预测误差是否更新编码器）、F09（趋势、噪声与未来分布） | 已有合格行情状态，取得当时可得的因子数据且有明确用途问题 | 先比较z、因子、融合及同信息原历史；初始冻结编码器，是否联合微调另定；当前未排队 |
| EMA/PCA教师、渐进监督、影线配方，F12（技术指标与辅助监督） | 新数据上存在明确内容缺口，教师提供可区分作用 | 本轮的 PCA 是冻结表示对照。用 PCA 输出监督编码器是后续选项 |
| PCGrad/GradNorm或新优化器，F01（三项任务同一步混训） | 实际更新诊断支持可辨别的冲突/尺度问题 | 不将多种优化变化与新架构一起混入主比较 |
| 原输入结构×初始化适配四臂，F05（模型的记忆容量分配） | 新模型确实出现该适配歧义，旧因子能改变决定 | 保留未完成假设，但它不是新数据设计的前置任务 |

路径签名的数学吸引力在于：在相同坐标和插值下，路径片段摘要可以通过Chen关系组合；低阶项包含变化顺序。4维路径的三阶signature有85个含常数坐标，logsignature有30个独立Lie坐标。有限截断有损，粗OHLC也丢失分钟路径，不能因此声称跨分辨率完全等价、可逆加密或识别开平仓。[路径签名入门](https://arxiv.org/html/1603.03788v1)、[Deep Signature Transforms](https://arxiv.org/html/1905.08494v2)

状态空间/CDE提供“新观察驱动状态更新”的数学语言，但没有从我们的OHLCV推出守恒定律。不能为了数学外观强加Hamiltonian或确定性低维动力学。[Deep Kalman Filters](https://arxiv.org/abs/1511.05121)、[Neural CDE](https://arxiv.org/abs/2005.08926)

Perceiver提供输入压缩和查询读出的结构参考，旧研究已经讨论过；本方案不是它的复现，大latent数组也不等于一个768维公开状态。[Perceiver IO](https://arxiv.org/abs/2107.14795)。这些是参考机制与条件备选，尚无Babel效果或原创性声明。

<a name="work-sequence"></a>

## 8. 从现在到交付

| 实际顺序 | 当前状态 | 做到什么算完成 |
|---|---|---|
| **1. 划定两套模型共用的样本范围** | 研究范围已封存，两次发布的全量资格复算一致 | 16/64 分钟拟合覆盖 39 品种，256 分钟限 ag/au/sc；补齐平栏、未知缺口和换月按共同规则处理。历史单位与当时可选范围仍限制正式用途，不将研究范围冒充全市场资格。[本轮回执](../../experiments/20261129_state_allocation_v3/reports/mainline_recheck_20261130/source_identity.json) |
| **2. 锁定验收误差和运行预算** | 研究预算及相对比较规则已封存；用途验收线仍开放 | 四次主训练各 1,000 更新、每次最多 12 小时；冻结阶段最多 8 小时。预算是上限而非耗时估计。来源单位的研究误差可比较；绝对报价/量仓容差、部署时延及独立确认按用途事前另锁。[现行协议](../../experiments/20261202_state_allocation_v6/configs/protocol.json) · [验收规则](#delivery-criteria) |
| **3. 实现模型并检查能否可靠运行** | 首轮选型及本次重建均已完成真实 CUDA 运行，本次重建归档包含 12 份阶段回执。[首批训练实验与 AutoDL 命令](../../experiments/20261202_state_allocation_v6/README.md) | 可从固定版本恢复的独立实验，以及 AutoDL CUDA 运行前检查记录。在独立版本中封存预处理、模型、训练和评测。核对数据与代码哈希、FP32 打包、遮挡是否泄漏答案及梯度，实测 GPU 前反向、断点恢复与失败导出。[结构检查](#architecture-checks) |
| **4. 同批混训，再冻结比较** | 此前四份开发成绩保留 P2 作参照。本轮从零重建在 5,000 步停止，P2 通过两项、P3 通过三项；现有输出已定位转折和跨周期差异，下一项对照见页首。[本轮复核与两组实价对照图](../../experiments/20261202_reconstruction_fidelity_v1/reports/20261203_validation_607e010f/review.md) | 用同一批样本报告各项成绩与成本。现有样本能否支持“学到额外顺序信息”的结论，单独判断。P2、P3 各用两个种子，共四次主训练，每次更新都有三种题。固定编码器后，分别测历史四价、当前描述、方向分类和未教的收盘顺序，按预定规则在开发集比较。[三任务同一步更新](#joint-update) |
| **5. 独立确认并交付** | 近期重建尚无通过全部门槛的架构；已收到完整包的服务器回执，离机包体待核，独立样本保持封存 | 交付通过验收的用途、覆盖和失效范围，附可恢复资产及离机哈希回执。预留的时间与品种只作最终确认。存好权重、优化器、运行状态、源码、统计、环境、固定样例和恢复记录。独立证据不足时 V13（最终独立验收）仍开放。两套模型均未达使用线时结束该配方。[完整资产交付规则](BABEL_EXPERIMENT_WORKFLOW.md) |

<a name="next-deliverable"></a>

### 现有月份行情能检验什么

一个端点是一份合约某一分钟的收盘时刻。严格口径认可连续自然分钟和有旁证的日间休息。扩展口径再接入有同品种时间戳旁证的跨段行情。以下均为原始数据或构造路径的资格，模型表现仍待实测。

| 用途 | 已查明的范围 | 能下什么结论，哪里还缺证据 |
|---|---|---|
| 原价回读 | 从当前价以严格前收关系向前数，含当前在内连续 256 根，清除跨分区依赖后有 512,770 个端点。 | 同一合格段内可逐根对照原价。断处前的合格实体、影线、段内涨跌和量仓仍可单独检验。 |
| 64 分钟方向分类 | 44 个品种共 28,688,980 个端点，上行 11,471、下行 8,743，其余方向不明显。后期有 9 个品种同时具备上行与下行真值。 | 按类别和品种报样本量与召回率，标出缺类区间。 |
| 37 个收盘的自然顺序 | 44 个品种共 35,043,531 个非全平端点，其中预留品种与后期交集为 38,036 个。 | 可检验冻结状态能否读出最高与最低收盘的先后。 |
| 完整 18 项当前描述 | 严格口径共 505,507 个端点。拟合 251,856、验证 12,849、开发 231,879、后期 8,923，仅 ag、au、sc。五个预留品种全部为零。 | 三任务混训有样本。全项描述的适用范围还须按生效日期核实量仓单位与交易时段。 |
| 相同摘要、相同描述，顺序相反 | v2 复核的原 196 对候选中，满足当时完整描述资格的为 0 对。 | 这些候选保留为旧口径记录。超出已教描述的顺序信息待取得合格配对后验证。 |

上述数量是可重叠的收盘时刻。分区代码 0–3 依次为非预留品种的拟合、验证、开发与后期，4–7 是五个预留品种同期的覆盖。[v6 全量复算](../../experiments/20261202_state_allocation_v6/reports/prescore/qualification.json) · [原候选逐项核对](../../experiments/20261129_state_allocation_v2/reports/final_download_20261129/previous_pair_screen.json)

短档与长档分开取样。现行拟合期 16/64/256 分钟描述分别有 21,449,112、15,431,787、251,856 个端点，前两档覆盖 39 个拟合品种，长档限于 ag/au/sc。这些端点允许重叠，不是独立样本数，也不要求每个短档端点同时具备全部 18 项标签。[现行分期限资格](../../experiments/20261202_state_allocation_v6/reports/prescore/qualification.json)

**v6 的正式训练入口已包含预检及全部配对修订。以下三项用于扩大用途及正式交付。**

1. 先核实能否接上跨夜行情、量仓能否统一计量。对预留品种和拟交付时期，按历史生效日查跨夜时段、特殊休市、成交量和持仓量各自的计数口径。历史未接边界按来源保留原因，按实际价比核跨周期连接。将候选逐项标成可用或待核，优先解决会改变用途范围的部分。
2. 再定两套模型按任务共用的端点。用当时可得的记录核主力日与换月取窗，核每个任务所需历史、预热和合法字段。单列预留品种、后来日期及两者交集的类别数、市场时间块和构造路径的当日价格限制。不能证明当时可选的窗口只支持对这批已选历史的描述。
3. 在看到模型成绩前，核定能承诺的品种、日期和用途，并锁原价及描述的物理误差上限、时间块要求和运行预算。若跨段或量仓依据只支持部分范围，就记录该范围及其余未决用途。后续若使用指数，按有文件的 33 个品种单独评估。

## 9. 已有决定和复查依据

| 时间 | 定下或核实了什么 | 对照资料 |
|---|---|---|
| 11 月 26 日 | 明确同一段多周期行情怎样进入编码器，补全区间注意力、首层内容如何供深层读取、历史解码器四个 FiLM 块与架构图。价格摘要的算例和合成反例用于检验设计。 | [结构及其来历](#architecture-decisions) · [已有算术](#summary-evidence) |
| 11 月 27 日，方案复核 | 核对数据主键、输入来源、参数归属、块数上限、价位可辨性、抽样损失和技术指标。写明缺口前的段锚怎样定价，头肩顶和缠论怎样按当时时刻回放。重建精度按实际观察到的周期验收。 | [价格锚点](#historical-price-anchors) · [技术形态](#technical-patterns) |
| 11 月 27 日，训练与验收设计 | P2/P3 的早期单任务草案改为每次更新三种题。回读和填空共用历史解码器，当前描述直接监督编码器。明确交付读头、原始四价逐项验收、方向分类和独立的顺序题。两套模型共用混训配方，混训本身的增益另需对照。 | [方案沿革](#model-recipes) · [同一步混训](#training-tasks) · [首批验收](#requirement-fit) |
| 11 月 27 日，真实月份数据核对 | 用第二套计算复核所有分钟端点的分类、顺序及跨分区标记。从 44 个品种、132 份文件抽 1,188 个端点，独立复算 679,654 次历史 K 线查询，每次都核对开高低收。实测的是原价和样本资格，模型误差待测。 | [全批标签复算](../../experiments/20261127_history_qualification_v1/reports/completed_months_20261127/natural_labels_review.json) · [原价独立复算](../../experiments/20261127_history_qualification_v1/reports/completed_months_20261127/independent_review.json) |
| 11 月 27 日，等数据期间复查路线 | 从封存索引核清完整描述的品种限制和后期构造配对的周数。把三类召回、价格校正贡献和各任务的共同样本写进评测，并明确实验怎么分析和汇报。 | [各用途与范围](#next-deliverable) · [价格误差拆分](#price-gain-attribution) · [实验分析原则](BABEL_EXPERIMENT_WORKFLOW.md#analysis-principles) |

固定工作目录为 `/Users/bardan/Documents/Codex/来自旧电脑-20261031/obson`，分支为 `codex/babel-next`。九项长期需求和旧复核事项保留各自的编号，V13（最终独立验收）仍开放。研究问题的当前用途、证据和历次变更均可回查。[研究问题速查](#research-questions) · [机器可读路线图](BABEL_ROADMAP.json) · [逐次进度记录](BABEL_PROGRESS_LOG.jsonl)

| 复查事项 | 已有依据 | 待验证 |
|---|---|---|
| 目的 | 首批检验已发生的价量、当前描述，以及新用途中的顺序信息。 | 哪些能力达到实际使用要求。 |
| 架构 | 状态和读头方案已写定。有效块的固定价格校正可用同一状态分别在校正前后计分。 | 实际压缩精度、注意力前反向开销、滚动稳定性和刷新时延。 |
| 训练 | 每次更新混三种题；16/64 分钟描述覆盖 39 个拟合品种，256 分钟覆盖三个；共同配额、权重和 1,000 更新已封存。 | 实测 CUDA 梯度、数值、耗时及训练成绩，不自动扩预算。 |
| 验证 | 已从原行情复算四价、方向及自然顺序标签。原构造候选在 v2 没有同时满足完整描述资格的原始端点。 | 分类逐类召回、额外顺序、报价误差和独立确认仍待相应证据。 |
| 数据 | 全部月份、主连时钟及映射在本轮通过 SHA；v3 全量独立资格复算与原回执相同，39 品种训练期聚合抽查通过。 | 历史跨段时段、量仓口径和当时可选合约仍限制实际用途，抽查不等于穷尽历史日历。 |
| 工程 | 独立封存修订后的模型、评测与恢复代码。独立封存副本覆盖合成端到端、明细损坏恢复、独立重载及条件读头；真实设备回执按版本归档。 | 正式训练版本的 CUDA 核验、模型成绩和权重离机恢复回执。 |

## 10. 之前的逐行审计（固定于 76b6ad2）

2026 年 11 月 26 日审计的是 P0/P1 草案。处置表、原文行号及当时的未决事项可在归档版本逐项核对。[完整历史审计](https://github.com/BardanYu2025/obson/blob/044597e06001d175293559237ffb52a8daf86e14/docs/babel/BABEL_ROADMAP.md#L832-L921)

</details>
