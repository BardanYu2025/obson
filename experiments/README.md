# 每个实验独立，发布后不改

2027-01-02　[第 251 步，区间读取与同宽旋转](./20270102_segment_action_v1/reports/20270102_action/review.md)。第 251 步，两个边界能读出片段偏向，但加入价格间交互在 65,106 段里只改变 7 次读数符号。加法摘要的顺序上限已证明。让前段改变后段写入方向，在同宽下分开了三对人工反例。 保留原逐价模型、时间价格旋转、路径注意力与固定时间对照。关闭本次加法摘要的训练配方。只考虑价格自监督能否在同等访问量下选出有用的历史作用。暂不安排 GPU。

2027-01-02　[第 250 步，共同观察与必要的价格方向](./20270102_paired_observation_v1/reports/20270102_pair/review.md)。第 250 步，同一记录的一个方向可以同时承担跨段关系和必要的价格信息，已有构造证明。人工自监督可识别关系。真实历史两观察能配对，但固定累计几何已达到该类原始一致分样本上界的 99% 以上。 保留原逐价模型、价格方向互换证明和固定几何对照。关闭本轮两次观察一致及扣除局部匹配的训练方案。下一步只考虑相同读取预算下单份记录能否复用到多项未教问题。不安排 GPU。

2027-01-02　[第 249 步，相同粗图的真实路径配对](./20270102_inverse_assignment_v1/reports/20270102_inverse/review.md)。第 249 步，五分钟粗图与接缝相同后，简单活跃程度在原组后期和另一组分别配对命中 59.57% 与 61.26%，随机为 50%。多根顺序没有稳定增益。十五分钟另一组只有 74 对，覆盖不足。 保留单份逐价记录与原解码器。结束用前后互猜决定结构学习的做法。下一步只核对同一段已发生行情的两份观察能否共同辨认跨段关系，同时排除活跃程度、同价复制和固定非线性。不启动 GPU。

2027-01-02　[第 248 步，反向解码与交叉相加](./20270102_joint_path_v2/reports/20270102_path/review.md)。第 248 步，人工反例中交叉相加排除了简单拼接，保留三段共同作用。真实两档两板均未通过，完整方向表比加法胜算对照每条多花 0.014 至 0.032 比特。 结束两侧方向填空，保留原逐价模型与拼接检验。只研究粗图尚未确定的细节能否由历史给出更好的概率，先排除聚合恒等式。不安排 GPU。

2027-01-02　[第 247 步，价格次序的联合贡献与三段反例](./20270102_order_residual_v2/reports/20270102_order/review.md)。第 247 步，遮住四根时，两侧单独线索相加能帮助辨认次序，去掉首尾后证据不稳。额外联合项在原品种后期和另八品种均增加误差。三段反例证明，逐对核对价格也会遗漏共同规律。 保留原逐价模型及人工乘性写入证据。关闭两侧方向解释中间逐对高低的目标。先查整段联合分布能否排除简单拼接、边界与波动解释，不安排 GPU。

2027-01-02　[第 246 步，多段交互进入同一份逐价记录](./20270102_joint_write_v1/reports/20270102_joint/review.md)。第 246 步，人工市场中乘法写入让同一记录能盲读四价并直接比较两段交互。原位置两种子均 1024 组全对，换位后未迁移。真实价格频数不支持该题。 保留已有逐价架构和四组合检验，保留乘法写入的可行性证据。关闭固定位置和用两段峰谷回推同向的配方。先核对扣除单段及共同背景后是否还有可重复的价格信息，不上 GPU。

2027-01-02　[第 245 步，注意力学习共同规律的范围](./20270102_attention_law_v1/reports/20270102_synthetic/review.md)。第 245 步，合成注意力只从逐价记录代价找回两套未知配对，每窗净省 0.63 至 0.88 字节。镜像组离已知规则仍有差距。真实训练区的固定反向借用未过。 保留逐价模型与因果重放。停止单根形状计数和硬套反向关系。先区分有序历史的交互与整窗共同偏向，不安排 GPU。

2027-01-02　[第 244 步，识别基点与检查共享规律](./20270102_shared_law_v1/reports/20270102_arithmetic/review.md)。第 244 步，两个合成系统可从前八根识别等价的演化坐标。真实 54,381 个连续片段中，至少 45,023 段超过这类 12 维仿射系统的逐价精度上限。两个早期片段的方向合读未通过。 保留原逐价模型和盲还原核对。停止本次方向合读，不单独奖励交互差。先查同一经历从不同入口能否恢复共同事实，同时保留新出现的变化。不开 GPU。

2027-01-02　[第 243 步，单一初态逐价展开与历史利用检查](./20270102_seed_dynamics_v1/reports/20270102_arithmetic/review.md)。第 243 步，九种规则均从单份变长记录恢复了 12,060 窗四价。历史幅度有助于缩短记录，额外两个位置按序合读未胜过合并次序。 保留原逐价模型和初态展开的研究方向。两种间距的有序查表到此结束。下一步先区分两个片段的独立、重复与共同贡献。不开 GPU。

2027-01-02　[第 242 步，旧行情关系方向的迁移与顺序检查](./20270101_history_signal_v1/reports/20270102_arithmetic/review.md)。第 242 步，整段关系方向在原品种后期通过两种控制，另八品种未过。八根和相邻顺序的专门方向均未稳定复现。 保留原逐价模型与整段价格对照，停止把本项固定参照分数直接作为通用自监督目标。先区分两段交互本来可计算和训练使它更容易直接读取。不开 GPU。

2027-01-01　[第 241 步，从 OHLC 反推状态与演化的边界](./20270101_ohlc_observability_v1/reports/20270101_arithmetic/review.md)。第 241 步，给足每分钟开收和全部滚动五分钟图，4083389 个分钟位置中 19.40% 的高低两价都可唯一确定。回到同价的配对可能制造历史关联。 保留原逐价编码解码，停止把同价配对直接作为关系监督。先核对不按价格选时点、扣除简单解释后能否跨环境复现。没有真实训练或 GPU 入口。

2027-01-01　[第 240 步，观测与市场过程、同价区回看反例](./20270101_price_route_v1/reports/20270101_arithmetic/review.md)。第 240 步，将 OHLC 视为市场过程经时间聚合留下的一层表征。局部核对 12060 窗，连续回看过早汇总会混淆价区。开收分区无法同时胜过三等分的地址与状态读取。 保留同价回看算术作为局部反例，结束分区替代方案。保留现有逐价架构，先厘清哪些过程差异可由观察支持。未新增语义标签、训练或 GPU 任务。

2027-01-01　[第 239 步，历史对补价和细读选择各有什么用](./20270101_history_budget_v1/reports/20270101_screen/review.md)。第 239 步，原训练区 12060 窗。前八段振幅、缺口与当前形状的组合让盲补逐价平方误差减少 1.78% 至 3.20%。额外有序配对在补价和选择先读哪里两问各为 0/4。 保留尺度与缺口组作补价对照，停止本次有序交叉和选择一半段的方案。保留原逐价架构，不开 GPU。

2027-01-01　[第 238 步，区分旧行情的解释力和提前混写的收益](./20270101_local_relation_v2/reports/20270101_arithmetic/review.md)。第 238 步，价格还原能给历史注意力提供梯度。12060 个训练区复核窗中，形状配对盲读和对称混写均为 0/4。盲读沿当前方向即使事后挑整体强度，收益上界也都低于按时间间隔加权。 关闭这两个具体配方，保留原逐价架构。保留旧价不动、先按共同背景读、最后纠正独有细节的设计要求。先核对历史内容对时间基线剩余误差的新增解释力，暂不上 GPU。

2027-01-01　[第 237 步，历史能否让同样长的记录更早给出准确价格](./20270101_history_read_v1/reports/20270101_arithmetic/review.md)。第 237 步，分级读回价格能给历史交互提供梯度。真实训练区 12060 窗，统一按早段二阶矩改变后段写法，八格中七格输给固定价格方向，唯一误差下降的格也增加误报与非法栏。 关闭整窗统一转轴配方。保留原逐价与时价注意力基准，按每级相同读取预算比较。先问固定法还原错误里，是否有具体历史片段能额外解释的部分。暂不上 GPU。

2026-12-31　[第 236 步，片段与背景的配对](./20261231_fragment_assignment_v1/reports/20261231_screen/review.md)。保留原价格主干、路径和时间价格旋转、可撤回性质。关闭三状态教师和无序汇总的配方。先讨论时间关系怎样进入写入，以及如何把新增项与原价投影分开核对，暂不上 GPU。

2026-12-31　[第 235 步，单次转折与反复](./20261231_shared_state_v1/reports/20261231_screen/review.md)。关闭三状态指导写入的配方。保留可撤回写入和逐价路径。局部即可解背景组合题，时点得分还会排斥靠窗尾的事件。禁止据此启动真实训练。

2026-12-31　[第 234 步，公式复现与自主学习](./20261231_shared_order_bits_v1/reports/20261231_screen/review.md)。保留价格记忆和可撤回写入，固定关系回归只作基准。上一步的人工用途判定保留，按自主发现的目标暂停这套 GPU 计划。先查跨区间净信息收益和独立组合迁移。

2026-12-31　[第 233 步，同一份记忆的两种用途](./20261231_chart_clock_v1/reports/20261231_screen/review.md)。达到一次受限的真实写入验证条件。保留原价格主干。验证全长回读、跨品种和没教过的组合。没有证据说明语义已自主涌现。未启动或授权 GPU。

2026-12-31　[第 232 步，连续动作和时间顺序](./20261231_ordered_moves_v1/reports/20261231_screen/review.md)。保留可撤销的正交写入与有限的局部节奏用途。结束以相邻两段替代全图结构的配方。检查同一记录能否同时表达变化所处的整体位置与局部关系。不上 GPU。

2026-12-31　[第 231 步，一根 K 线在整段中的作用](./20261231_anchor_role_v1/reports/20261231_screen/review.md) · [同一轮的独立判定修复](./20261231_anchor_role_v2/reports/20261231_recovery/review.md)。保留分开前后两侧的证据，人工应变未过。

2026-12-31　[第 230 步，先看整体再选两段历史](./20261231_history_zoom_v1/reports/20261231_screen/review.md) · [同一张粗图的反例](./20261231_history_zoom_v1/reports/20261231_screen/example.html)。保留按用途选择，停止单段收益监督。

2026-12-31　[第 229 步，现价与历史的关系](./20261231_close_context_v1/reports/20261231_screen/review.md) · [交互示意](./20261231_close_context_v1/reports/20261231_screen/guide.html)。人工短窗六路结案，直接距离监督伤及价格，停止该配方。

2026-12-31　[第 228 步，原向量无卡核对结果](./20261231_position_contrast_v1/reports/20261231_saved_8fa58612/review.md) · [全部 24 项对照](./20261231_position_contrast_v1/reports/20261231_saved_8fa58612/effects.md)。第 217 步完成，保留原有价格能力，不据此立项续训。

2026-12-31　[第 227 步，能否迁移到未教过的关系](./20261231_independent_recurrence_v1/README.md) · [人工对照与结论](./20261231_independent_recurrence_v1/reports/20261231_screen/review.md) · [真实训练区条件重排](./20261231_conditional_path_v1/reports/20261231_arithmetic/review.md)。两项迁移未通过，不启动 GPU。

2026-12-31　[第 226 步，同一记录先看走势再恢复价格](./20261231_progressive_record_v2/README.md) · [首版中止](./20261231_progressive_record_v1/reports/20261231_interrupted/review.md) · [八路人工结果与关系题更正](./20261231_progressive_record_v2/reports/20261231_screen/review.md) · [反馈差分上限](./20261231_feedback_floor_v1/reports/20261231_arithmetic/review.md) · [相同位数的大跳空构造](./20261231_variable_steps_v1/reports/20261231_arithmetic/review.md)。不启动 GPU。

2026-12-31　[第 225 步，去噪、骨架与逐根恢复](./20261231_predictive_skeleton_v2/README.md) · [首版中止](./20261231_predictive_skeleton_v1/reports/20261231_interrupted/review.md) · [16 路人工行情结果](./20261231_predictive_skeleton_v2/reports/20261231_screen/review.md) · [真实训练区片段数界](./20261231_swing_budget_v1/reports/20261231_bound/review.md)。关闭固定四方向组合，保留真实逐价系统。

2026-12-31　[第 224 步，一个向量与两种相似](./20261231_shared_shape_v1/README.md) · [合成对照和决定](./20261231_shared_shape_v1/reports/20261231_screen/review.md)。10 路合成运行及[独立判定审计](./20261231_shared_shape_v2/reports/20261231_audit/review.md)完成。保留价格模型，停止镜像配对。

2026-12-31　[第 223 步，逐根与片段互相纠错](./20261231_dual_recall_v1/README.md) · [合成对照和决定](./20261231_dual_recall_v1/reports/20261231_screen/review.md)。16 路合成运行完成，保留原价格模型，关闭本次双向交换。

2026-12-31　[第 222 步，多尺度编码与逐级还原](./20261231_scale_memory_v1/README.md) · [合成对照和决定](./20261231_scale_memory_v1/reports/20261231_screen/review.md)。28 路合成运行完成，保留原价格模型，关闭硬约束组合。

2026-12-31　[第 221 步，父级四价约束下的逐级细化](./20261231_nested_ohlc_v1/README.md) · [构造核查](./20261231_nested_ohlc_v1/reports/20261231_mechanics/review.md)。原权重未动，不上 GPU。

2026-12-31　[第 220 步，四处同时替换能否激励跨行情关系学习](./20261231_joint_edits_v1/README.md) · [合成对照和真实算术](./20261231_joint_edits_v1/reports/20261231_screen/review.md)。原权重未动，不上 GPU。

2026-12-31　[第 219 步，同形历史内部走法](./20261231_hidden_path_v1/reports/20261231_screen/review.md) · [一次近期来源定位](./20261231_recent_sources_v1/reports/20261231_screen/review.md)。只复算原训练区行情，原模型未动。

2026-12-31　[第 218 步，价格尺度、注意力头与相似性](./20261231_view_gates_v1/README.md) · [合成对照和真实算术](./20261231_view_gates_v1/reports/20261231_screen/review.md)。原权重未动，不上 GPU。

2026-12-31　[第 217 步，四段配对的位置核验](./20261231_position_contrast_v1/README.md) · [本地对照与无卡核验](./20261231_position_contrast_v1/reports/20261231_controls/review.md)。原价算术已复算，五组缓存待核，零训练。

2026-12-31　[第 216 步，同一份已存记录换问题](./20261231_single_record_questions_v1/README.md) · [结果](./20261231_single_record_questions_v1/reports/20261231_screen/review.md) · [推导](./20261231_single_record_questions_v1/reports/20261231_screen/method.md)。复算五组分数，停止用八图示例续训。

2026-12-30　[第 215 步，跨周期可见性和双位置的计数捷径](./20261230_clock_binding_v1/README.md) · [结果](./20261230_clock_binding_v1/reports/20261230_screen/review.md) · [推导](./20261230_clock_binding_v1/reports/20261230_screen/method.md)。保留逐价，停止强制对齐和四版相消。未触及权重。

2026-12-30　[第 214 步，前五有无更好选择](./20261230_single_witness_v1/README.md) · [结果](./20261230_single_witness_v1/reports/20261230_screen/review.md) · [推导](./20261230_single_witness_v1/reports/20261230_screen/method.md)。共同改善和方向验证均未通过。停止自动排序提案，原价格模型未动。

2026-12-30　[第 213 步，复述变化与单条历史](./20261230_collective_recall_v1/README.md) · [结果](./20261230_collective_recall_v1/reports/20261230_screen/review.md) · [推导](./20261230_collective_recall_v1/reports/20261230_screen/method.md)。关闭这一项损失，保留双查询材料，无真实训练。

2026-12-30　[第 212 步，固定引用频率核对历史配对](./20261230_query_exchange_v1/README.md) · [复核](./20261230_query_exchange_v1/reports/20261230_screen/review.md) · [后续设计](./20261230_query_exchange_v1/reports/20261230_screen/design.md)。[关系证据要求](../docs/babel/BABEL_EXPERIMENT_WORKFLOW.md#relation-evidence)已纳入决策卡。未运行网络。

2026-12-30　[第 211 步，两端的偏好能否解释中段](./20261230_pair_transfer_v1/README.md) · [时间单位勘误与推导](./20261230_pair_transfer_v1/reports/20261230_screen/reading.md) · [复核](./20261230_pair_transfer_v1/reports/20261230_screen/review.md)。原模型保留，结束该自动标签方案，无真实训练。

2026-12-30　[第 210 步，不同行情之间的关系如何进入训练](./20261230_interval_votes_v1/README.md) · [算术复核](./20261230_interval_votes_v1/reports/20261230_screen/review.md) · [保价与排序](./20261230_interval_votes_v1/reports/20261230_screen/mechanism.md)。保留原价模型，关闭单用多跨度方向的提案。未训练。

2026-12-30　[第 209 步，五组直接检索和三项补充](./20261230_gallery_gpu_v2/README.md) · [判据](./20261230_gallery_gpu_v2/DECISION.md) · [交付复核](./20261230_gallery_gpu_v2/reports/20261230_delivery/review.md)。覆盖第 208 步，保持原主判。[结果复核](./20261230_gallery_gpu_v2/reports/20261230_review_635ed13b/review.md)已完成。保留价格复原，结束这套直接余弦检索验证。

2026-12-30　[第 208 步，同库直接检索](./20261230_gallery_gpu_v1/README.md) · [判据](./20261230_gallery_gpu_v1/DECISION.md) · [发布审查](./20261230_gallery_gpu_v1/reports/20261230_delivery/review.md)。两份 A 及初值直接比较，另核原价与匿名引用。只由用户在 AutoDL 运行。

2026-12-30　[第 207 步，历史图库范围与价格训练的贡献](../experiments/20261230_history_search_v1/reports/20261230_screen/review.md) · [检索收益的归因](../experiments/20261230_history_search_v1/reports/20261230_screen/method.md)。固定价格算法扩大图库有改善，原八选一未证实价格训练改善首名。附匿名阅图初筛，未执行真实模型。

2026-12-30　[第 206 步，量仓奖励与涨跌先后](../experiments/20261230_reward_information_v1/reports/20261230_screen/review.md) · [数学推导与偏好检验](../experiments/20261230_reward_information_v1/reports/20261230_screen/method.md)。保留旧价格能力。两种单独奖励未通过有向过程检索筛查，不启动训练。

2026-12-30　[第 205 步，同一段行情与相似行情的直接检索](../experiments/20261230_direct_neighbors_v1/reports/20261230_screen/review.md) · [数学推导与反例](../experiments/20261230_direct_neighbors_v1/reports/20261230_screen/method.md)。保留旧价格系统与直接余弦检索，停止同源加方向反转提案。

2026-12-30　[第 204 步，同一份记录与两种问题](../experiments/20261230_question_condition_v1/reports/20261230_screen/review.md) · [数学与合成验证](../experiments/20261230_question_condition_v1/reports/20261230_screen/method.md)。保留旧价格系统。普通题出现按问题变化的效果，复杂往返和跨品种证据不足，人工弱背景未过。停止这套训练提案。

2026-12-30　[第 203 步，重访先后与单一分数上界](../experiments/20261230_visit_order_v1/reports/20261230_screen/review.md) · [数学与合成验证](../experiments/20261230_visit_order_v1/reports/20261230_screen/method.md)。保留定向测量和人工可学强度。真实跨品种、跨尺度未过，暂停上机，先讨论如何区分问题。

2026-12-30　[第 202 步，跨阶段价位与顺序分开检验](../experiments/20261230_level_crossing_v1/reports/20261230_screen/review.md) · [第 201 步，四图标注和独立人审工具](../experiments/20261230_revisit_transfer_v1/reports/20261230_screen/review.md) · [结构与训练推导](../experiments/20261230_level_crossing_v1/reports/20261230_screen/method.md)。保留价格主模型。阶段关系通过算术检查，段内顺序与低维容量依据不足，暂不上机。

2026-12-30　[第 200 步，保留内容的背景旋转和配对验证](../experiments/20261230_context_rotation_v1/reports/20261230_screen/review.md) · [第 199 步，历史位置与实际成交](../experiments/20261230_activity_context_v1/reports/20261230_screen/review.md) · [训练与架构设计](../experiments/20261230_activity_context_v1/reports/20261230_screen/design.md)。前者通过人工检查，后者未通过跨尺度筛查。真实价格模型保持不动。

2026-12-30　[第 198 步，自动标注的边界与跨段组合](../experiments/20261230_unseen_binding_v1/reports/20261230_screen/review.md)。检验五行事实漏掉了什么、均价能替代多少判断。保留顺序反例，触边样本不足。未训练。

2026-12-30　[第 197 步，看图候选标注和事实核对](../experiments/20261230_chart_annotation_v1/reports/20261230_pilot/review.md)。生成离线盲审与样例。完成 12 组三图两遍初读，尚无独立人审，候选不入训。

2026-12-30　[第 196 步，切断前后联系的对照](../experiments/20261230_context_binding_v1/reports/20261230_screen/review.md)。保留价格成果。两项时间监督均未达标，撤回第 195 步的上机建议。

2026-12-30　[第 195 步，同一时间跨品种关系](../experiments/20261230_shared_clock_v2/reports/20261230_screen/review.md) · [首版配对中止](../experiments/20261230_shared_clock_v1/reports/20261230_screen/review.md) · [第 194 步，复杂震荡的关系图](../experiments/20261230_recurrence_v1/reports/20261230_screen/review.md)。仅做训练区算术和人工小网络，未运行实盘权重。

2026-12-30　[第 193 步，训练区跨行情补段筛查](./20261230_history_completion_v1/reports/20261230_screen/review.md) · [原架构与联合关系假设](./20261230_history_completion_v1/reports/20261230_screen/theory.md)。固定背景观察未超过等权参照。关闭本配方，不排 GPU。

2026-12-29　[第 192 步，三路价格模型的直接检索复核](./20261229_geometry_transfer_gpu_v1/reports/20261229_review_8013ffca/review.md) · [同一次检索的四项补充](./20261229_transfer_tests_v1/reports/20261229_review_8013ffca/review.md)。第 190、191 步完成，保留价格回放，未见训练带来的直接排序增益，无待运行任务。

2026-12-29　[第 191 步，三类复用的事前检查](./20261229_transfer_tests_v1/reports/20261229_screen/review.md) · [CPU 复核口径](./20261229_transfer_tests_v1/README.md)。仅复用第 190 步的同一份结果，原 GPU 入口和判定不变。

2026-12-29　[第 190 步，三份原模型联合冻结验证](./20261229_geometry_transfer_gpu_v1/README.md) · [判据](./20261229_geometry_transfer_gpu_v1/DECISION.md) · [审计](./20261229_geometry_transfer_gpu_v1/reports/20261229_delivery/review.md)。保留第 188 步诊断，增加无示范检索、价格对照和写入定位。已在 AutoDL 运行，复核见第 192 步。

2026-12-29　[第 189 步，原价格几何与训练净增益](./20261229_geometry_transfer_v1/reports/20261229_screen/review.md) · [数学边界](./20261229_geometry_transfer_v1/reports/20261229_screen/mechanism.md) · [一次冻结验证与训练选择](./20261229_geometry_transfer_v1/reports/20261229_screen/decision.md)。训练区价格算术与反例完成，不启用 GPU。

2026-12-29　[第 188 步，冻结原模型，直接检查跨段关系](./20261229_latent_intervention_gpu_v1/README.md) · [判据](./20261229_latent_intervention_gpu_v1/DECISION.md) · [交付审计](./20261229_latent_intervention_gpu_v1/reports/20261229_delivery/review.md)。原模型不变，无读头训练。第 189 步已暂停单独启动。

2026-12-29　[第 187 步，潜空间干预与结构响应的数学边界](./20261229_latent_intervention_v1/reports/20261229_screen/mechanism.md) · [输入检查与两期题源](./20261229_latent_intervention_v1/reports/20261229_screen/review.md)。直接改变影线会影响价格尺度。交换已有报价消除输入交互，真实权重未执行。

2026-12-29　[第 186 步，去掉趋势捷径后的无读头检验](./20261229_conditional_geometry_v1/reports/20261229_screen/review.md) · [单段与组合关系的数学边界](./20261229_conditional_geometry_v1/reports/20261229_screen/meaning.md)。人工两种子各七组。价格保护通过，结构比较未达到事前要求，关闭此训练配方。

2026-12-29　[第 185 步，冻结定位训练奖励](./20261229_supervision_gap_v1/reports/20261229_screen/review.md)。旧人工权重冻结，真实训练区只做算术。换配对的影响小，方向符号可以拿高分。

2026-12-29　[第 184 步，跨范围提问和直接余弦上限](./20261229_single_record_screen_v1/reports/20261229_screen/review.md)。人工 512 根同批能拟合，新行情不能稳定辨认。未执行真实模型。

2026-12-29　[第 183 步，同一份向量跨长度提问](./20261229_span_compatibility_v1/reports/20261229_screen/review.md) · [结构与独立预测的判定设计](./20261229_span_compatibility_v1/reports/20261229_screen/next.md)。扩展候选域相容性检查与构造。优先验证截取例子。未运行真实模型。

2026-12-29　[第 182 步，去掉趋势捷径后的先后题与原行情预测](./20261229_order_identification_v1/reports/20261229_screen/review.md)。两期训练区算术和人工权重复查。原跨行情上机版保持暂停。

2026-12-29　[第 181 步开训前复审](./20261229_cross_path_gpu_v1/reports/20261229_preflight_audit/audit.md)。预检触发磁盘保护。趋势反例与对照限制已记录，建议暂缓原版正式训练。

2026-12-29　[跨行情提问与直接比较](./20261229_cross_path_gpu_v1/README.md) · [判定书](./20261229_cross_path_gpu_v1/DECISION.md) · [审计](./20261229_cross_path_gpu_v1/reports/20261229_release/audit.md)。两份 A 冻结，四组独立重学可逆写入，不增加读头。发布时状态见原审计，后续判断见上方复审。

2026-12-29　[不用额外网络比较不同历史](./20261229_cross_path_v1/reports/20261229_screen/review.md) · [原理](./20261229_cross_path_v1/reports/20261229_screen/math.md)。只建议准备先后关系的 GPU 机制验证，保留形状作为失败对照。候选只读一个向量，提问须有行情例子。未证明超出相对四价或净方向，不晋升，未运行真实模型。

2026-12-29　[直接比较与同源局限](./20261229_native_geometry_v1/reports/20261229_screen/review.md) · [原理](./20261229_native_geometry_v1/reports/20261229_screen/math.md)。停止同源辨认，保留四格相消和价格保护。只用独立人工样本检验换问法与训练来源，未运行真实模型。

2026-12-29　[双条件读头与表征贡献复核](./20261229_boundary_read_gpu_v1/reports/20261229_review_1497b273/review.md) · [学习曲线](./20261229_boundary_read_gpu_v1/reports/20261229_review_1497b273/curves.svg)。冻结验证完成。保留读法，表征额外收益未过。

2026-12-29　[冻结价格和关系写入，验证双条件读取](./20261229_boundary_read_gpu_v1/README.md) · [判定与停止条件](./20261229_boundary_read_gpu_v1/DECISION.md) · [审计](./20261229_boundary_read_gpu_v1/reports/20261229_release/audit.md)。保留两份 ordered-v2 原包。已交付，待用户核对与预检。

2026-12-29　[前收参照、监督与读取](./20261229_adjacent_reference_v1/reports/20261229_screen/review.md) · [读头样本压力](./20261229_reader_ratio_v1/reports/20261229_limit/review.md) · [GPU 验证范围](./20261229_reader_ratio_v1/reports/20261229_limit/gpu.md)。保留价格主干。只支持准备冻结权重的独立读取验证。未启动真实训练。

2026-12-28　[历史关系写入与训练预算](./20261228_ordered_context_gpu_v2/README.md) · [判据与诊断](./20261228_ordered_context_gpu_v2/DECISION.md)。384 步主实验，保留独立 96 步参照，按品种和季度分层。[开发复核](./20261228_ordered_context_gpu_v2/reports/20261229_review_b11a3bd6/review.md)确认价格保留和基础关系迁移，复杂配对未通过，本配方结案。

2026-12-28　[冻结价格后学习关系写入](./20261228_ordered_context_gpu_v1/README.md) · [研究边界与停线](./20261228_ordered_context_gpu_v1/DECISION.md)。两份 A 各四组同预算，96 次全批，独立读取和新跨度开发判定。已由第 173 步取代，原目录封存。

2026-12-28　[按观察范围读取同一份行情](./20261228_ordered_context_v1/reports/20261228_screen/review.md) · [真实行情比较](./20261228_ordered_context_v1/reports/20261228_screen/market.md) · [上机前提](./20261228_ordered_context_v1/reports/20261228_screen/decision.md)。两个 32 根人工模型通过预定筛查，复杂负例仍弱。真实价格只做算术核对，建议准备一次限定验证，先查原权重的价格精度。未启动 GPU。

2026-12-28　[从零联合学习](./20261228_joint_price_context_v1/reports/20261228_audit/review.md) · [价区与跨度定位](./20261228_relation_scope_v1/reports/20261228_audit/review.md) · [4093 维数学核对](./20261228_coordinate_geometry_v1/reports/20261228_proof/review.md) · [真实精度检查的前提](./20261228_coordinate_geometry_v1/reports/20261228_proof/decision.md)。停止这份联合配方，撤回原冻结分区写入建议。只做了人工训练、市场算术和代数验证。未启动 GPU。

2026-12-28　[单用价区的限制](./20261228_price_overlap_v1/reports/20261228_screen/review.md) · [格内过程和背景](./20261228_path_context_v1/reports/20261228_screen/review.md) · [GPU 验证建议](./20261228_path_context_v1/reports/20261228_screen/decision.md)。只跑训练区价格算术和人工模型。保留原价，当时建议限定验证关系写入，已被后续复核取代。

2026-12-28　[七层验证开发结论](./20261228_seven_layer_gpu_v3/reports/20261228_review_740faffc/review.md) · [四种行情的检索与先后](./20261228_seven_layer_gpu_v3/reports/20261228_review_740faffc/order.png)。按位置读取通过。独立读头与余弦有信号，未证明超过对照。双 A 预测 0/18。无新增训练。

2026-12-28　[多尺度先后与价格保护](./20261228_order_interaction_v1/reports/20261228_audit/review.md) · [同品种配对定位](./20261228_order_dependence_v1/reports/20261228_control/review.md)。真实训练期算术与合成反例。关闭自然排列训练提案，保留四格检查。原七层协议不变。

2026-12-28　[价格损失能否决定相似性](./20261228_price_identity_v1/reports/20261228_proof/review.md) · [多尺度背景与先后题的捷径](./20261228_structure_evidence_v1/reports/20261228_screen/review.md)。手工参数合成反例和真实训练期价格算术分别封存。保持当时七层协议不变。

2026-12-28　[七层冻结验证和同预算曲线](./20261228_seven_layer_gpu_v3/README.md) · [逐项复审](./20261228_seven_layer_gpu_v3/reports/20261228_delivery/review.md) · [离线命令](./20261228_seven_layer_gpu_v3/reports/20261228_delivery/autodl.md)。只运行第三版。原三档 16 遍和历史四项保留，固定步数及同历史加密对照独立计分。已按原判据完成开发复核。

2026-12-28　[七层验证与预测学习曲线](./20261228_seven_layer_gpu_v2/README.md) · [复审记录](./20261228_seven_layer_gpu_v2/reports/20261228_delivery/review.md) · [离线命令](./20261228_seven_layer_gpu_v2/reports/20261228_delivery/autodl.md)。未上机，第三版已纳入本版并补齐预算对照。

2026-12-28　[七层冻结验证](./20261228_seven_layer_gpu_v1/README.md) · [逐项复审](./20261228_seven_layer_gpu_v1/reports/20261228_delivery/review.md) · [离线命令](./20261228_seven_layer_gpu_v1/reports/20261228_delivery/autodl.md)。已由第二版接替。原版复用三份价格模型，自然窗口同时用于四层历史验证和三项预测。

2026-12-28　[独立读头与全库余弦](./20261227_address_transfer_gpu_v5/README.md) · [审查结果](./20261227_address_transfer_gpu_v5/reports/20261227_pre_gpu/review.md) · [离线命令](./20261227_address_transfer_gpu_v5/reports/20261227_pre_gpu/autodl.md)。第五版已纳入七层验证。第三版未上机，[第四版人工集成故障](./20261227_address_transfer_gpu_v4/reports/20261227_test_failure/review.md)已独立记录。

2026-12-27　[四种读取方式同轮验证](./20261227_address_transfer_gpu_v3/README.md) · [审查](./20261227_address_transfer_gpu_v3/reports/20261227_delivery/review.md) · [离线命令](./20261227_address_transfer_gpu_v3/reports/20261227_delivery/autodl.md)。已由第五版接替，已包含下方第二版，另加独立读头和条件余弦检索。未上卡。

2026-12-27　[按位置读取的三路冻结验证](./20261227_address_transfer_gpu_v2/README.md) · [审查](./20261227_address_transfer_gpu_v2/reports/20261227_delivery/review.md) · [AutoDL 操作](./20261227_address_transfer_gpu_v2/reports/20261227_delivery/autodl.md)。主模型只读，已交付离线包，等待用户核对权重与预检。[初版测试绑定错误](./20261227_address_transfer_gpu_v1/reports/20261227_test_failure/review.md)已封存。

2026-12-27　[按位置读取与顺序迁移](./20261227_address_transfer_v1/README.md) · [本地复核](./20261227_address_transfer_v1/reports/20261227_cpu/review.md) · [冻结验证建议](./20261227_address_transfer_v1/reports/20261227_cpu/gpu.md)。人工小模型、满宽构造和真实训练区算术均通过本地检查。真实权重没有运行，无正式启动入口。

2026-12-27　[三路末步冻结诊断](./20261227_frozen_price_diagnosis_v1/README.md)。[复核](./20261227_frozen_price_diagnosis_v1/reports/20261227_review_32be12cb/review.md)。三路冻结诊断完成。位置相关误差可重复，A 双种子未满足价格泛化恶化条件。价格可解码，但先后关系直接读取无增益，双位置探针连原始价格对照也未能可靠读取。

2026-12-26　[保留架构的尺度与历史自监督研究](./20261226_scale_history_v2/reports/20261226_cpu/review.md) · [数学推导](../docs/babel/KLINE_SCALE_HISTORY.md) · [初版本地测试纠错](./20261226_scale_history_v1/reports/20261226_expected_sign/review.md)。本地缩小版人工双种子和真实训练区算术完成。按累计波动回看没有换题收益，本配方关闭。没有新 GPU 入口。

2026-12-26　[同形 K 线与同期成交](./20261226_context_activity_v1/reports/20261226_local/review.md) · [当前价与历史区间](./20261226_price_revisit_v1/reports/20261226_local/review.md) · [同一份状态的价格保护与关系写入](../docs/babel/KLINE_PRICE_CONTEXT.md)。独立封存的训练区算术与人工反例。成交远端未过，价格题通过出题检查。原四路保持，未新增训练入口。

2026-12-25　[写入初值故障回放与数值修正](./20261225_write_start_gpu_v2/README.md)。原版 873 A 在打印第 704 步之后中断，尚无胜负。人工分数已复现路径前向有限、梯度非有限的缺陷。独立修正版本已发布，实际故障归因待原机器回放。用户先在原 AutoDL 机器做只读断点回放和预检。仅在复现、归因、修正同批及四路预检全部通过并核对成本后，单独启动四路新训练。保留原版。

2026-12-24　[整窗写入初值的正式 GPU 对照](./20261224_write_start_gpu_v1/README.md)。正式实现、逐文件复核和离线包交付完成。合成测试和真实行情地址算术通过。CUDA 预检、真实训练和开发评测均未执行。用户在 AutoDL 的 96 GB 单卡上先执行预检，核对预计耗时后单独启动 run。不开最终留出，不自动晋升。

2026-12-24　[写入初值、价格还原和先后](./20261224_write_start_v1/reports/20261224_cpu/review.md)。样本初始化让完整 512 根网络在独立人工上影变动中保留约 97% 的隐藏变化能量。64 根实际人工训练的两个种子末步逐价误差分别降低 35.22% 和 15.34%。直接读取四种顺序组合均未通过。建议准备随机和样本两种初始化的完整长窗 GPU 价格验证。辅助配方保持关闭。未授权代为开训，没有正式运行入口。

2026-12-24　[逐价与区间联合](./20261224_price_interaction_v1/reports/20261224_cpu/review.md) · [一次限幅定位](./20261224_auxiliary_ceiling_v1/reports/20261224_cpu/review.md)。单向限幅在两个新种子上挽回四价通过率，保留多数联合变化读取收益。首尾连续价格与先后迁移未过预设保护或增益线。 两批仅人工 16 根，未启动真实训练。

2026-12-24　[聚合价与逐根回看](./20261224_reciprocal_attention_v1/reports/20261224_cpu/review.md)。只用人工短段高低价更新汇总层。四份底座均通过 96 组一档交换和上下倒置，直接按段记高低也全对。按注意力总量选分支仅通过 38 至 39 组。保留逐根证据、事后按区间读取与聚合价格监督的迁移证据。关闭为高低定位单独增加可学习汇总层的方案，不上 GPU。

2026-12-24　[凭整体印象选细节](./20261224_shared_query_v1/reports/20261224_cpu/review.md)。训练区 1 分钟 12,060 窗，第一眼只读 128 字节。相对固定方向，凭初步印象选细节使整窗四价均方误差下降 7.68%，但先后与位置联合命中在 64 根下降 3.09 个百分点，在 128 根下降 2.27 个百分点。保留印象可指导读取的证据，停止按价格能量筛掉其余逐根细节的方案。本轮不进入 GPU。

2026-12-24　[第一眼与高低点定位](./20261224_first_read_v1/reports/20261224_cpu/review.md)。1 分钟的 12,060 个整窗，每窗先读 128 字节。按内容选方向相对固定投影使四价均方误差降低 11.76%。相反顺序配对中，先后与位置联合命中在 64 根提高 2.87 个百分点，128 根下降 3.39 个百分点。保留提问前概括整窗和等字节核对。精读未达原报价存储单位零错误，本次按能量选方向的方案结案，不进入 GPU。

2026-12-24　[记住价格与使用背景](./20261224_protected_context_v1/reports/20261224_cpu/review.md)。同一份记录用固定出口读价，两种子保留了人工反常位置的四价命中。切换题带背景训练命中 251 和 249 个，仅局部训练命中 252 和 250 个，简单算术全中 256 个。真实训练区 1 分钟控制幅度等因素后，相邻方向只让单根补价误差再降 0.061%。保留单份记录和保护读价的条件，结束用后段背景补单根有向实体的方案。不上 GPU，不改旧模型。

2026-12-24　[用背景补价，能否记住例外](./20261224_context_update_v1/reports/20261224_cpu/review.md)。在已给定对应位置的人工长窗中，普通更新让遮挡涨跌的均方误差相对猜零降低 27.50% 和 30.33%，但看全后反常位置的涨跌命中仅剩 36.07% 和 8.94%。额外交叉门控没有通过。保留既有逐根价格参照和条件补价问题，停止让补价更新直接改写已知报价。本轮不加交叉门控，不上 GPU。

2026-12-24　[第一印象、回看位置和记忆修正](./20261224_impression_revision_v1/reports/20261224_cpu/review.md)。一分钟 12,060 个窗口各多读一处收盘，按轮廓改变选址与修正的组合，相对最大振幅段中点配统一修正只多降 0.346% 的均方误差，未达到事前 1%。只换修正方式下降 0.650%，只换选址反增 0.224%。保留逐根证据、时价旋转、路径注意力和末根双向回看作为设计参照。关闭本次选点配方，不叠加独立选择器或多轮循环。背景调节修正留作未验问题，暂不上 GPU。

2026-12-24　[按关注顺序记住方向和关系](./20261224_ordered_attention_v1/reports/20261224_cpu/review.md)。同一份 4096 维向量的人工逐价读取受保护。普通、移到前半、改为三角形三个面板各有 128 组四问。按关注顺序读取，种子 873 全部为零组，874 分别为 128、127、86 组。保留按注意力先后汇总和分开读取方向、关系的候选。关闭本次人工波形和配对总相关目标。未通过双种子换形判据，不上 GPU。

2026-12-24　[先形成印象再读实际关系](./20261224_expectation_observation_v1/reports/20261224_cpu/review.md)。人工 512 根收盘向量在校准读法下保住了价格。额外从共同变化学习，两种子在常规形状 128 组四问中全对 127、0 组，改变位置和波形后只剩 3、0 组。相同向量解码再计算时间矩可过 95 组。关闭这份绝对位置池化和二阶联合训练配方。保留分别读取第一次印象与实际证据的条件、指定价格读法保护、简单算术对照。没有达到稳定关系复用，不追加训练，不上 GPU。

2026-12-24　[逐价与价格组合的信息](./20261224_joint_price_information_v1/reports/20261224_cpu/review.md)。单独还原每根价格无法保证学到行情关系。一分钟旧训练区 12060 个核对窗，保持每根影线的概率相同，保留两根价格组合后，组合误差相对降低 1.03%，受限读者判断三根影线连续换边的均方误差相对降低 1.55%。保留逐根实际价格与局部联合信息候选。5、15 分钟未通过，关闭这次经验表与前半窗反复标志。尚无全局语义证据，不启动 GPU。

2026-12-24　[背景参与写入与选边价值](./20261224_context_read_value_v1/reports/20261224_cpu/review.md)。人工构造能让一份 4096 维向量保留逐价与背景交互。真实训练区 1 分钟 5491 个合格窗口中，按远处先后挑一个邻居，影线分配均方误差从波动对照的 0.581879 变为 0.582698，未获稳定增益。保留逐根价格保护与印象参与的共享注意力候选。结束专用选边和统一力度调整。只在相同读取条件下追问背景能否帮助整份向量复用未教过的关系。暂不启动 GPU。

2026-12-24　[第一眼印象与主动回看](./20261224_impression_access_v1/reports/20261224_cpu/review.md)。主动回看只有在值得查的位置随背景变化且印象能识别这种差别时，才比最优固定位置多提供信息。有限人工总体里，按背景切换把另外三处价格的最小总平方误差从 0.625 降至 0.500，独立和固定关联两种情况下均无额外收益。保留每根价格与单独的同价保护，印象只指导有限的关系写入。关闭单次观察必要条件题，不据此指定真实选址、调整主干或发布 GPU 入口。

2026-12-24　[逐价与受限读取选点](./20261224_landmark_price_v2/reports/20261224_cpu/review.md)。冻结人工底座，限制轮廓只能读取首尾和一个内部点，仅按价格误差校准的选择器在四份状态都完成了 96/96 组背景交换。直接算折线最优位置也全部通过，普通游走误差比约 0.4385 对 0.4375，算术略优。保留单向量的逐价与受限读取、时价二维旋转、路径注意力和历史回看。固定三点题结案，禁止把它当语义增益。后续重点是同价跨位置一致与未按折线定义的关系复用。不开 GPU。

2026-12-24　[写入区间和保护指定读价](./20261224_path_write_transfer_v1/reports/20261224_cpu/review.md)。冻结人工底座上，把两端之间的局部形状分方向写入后，联合底座四题幅度同时过关 91/96、94/96 组，只写两端均为 0 组。先估价按定义计算两次都为 96/96。保留指定读价保护与分方向区间写入作为架构候选，保留原主干，额外配对项未过增量线。关闭极值题，不开真实训练。

2026-12-24　[冻结人工状态的条件路径与两轴旋转](./20261224_conditional_path_v1/reports/20261224_cpu/review.md)。冻结人工状态上，让起点参与中间位置选择通过双种子筛查。只给价格答案也能定位。未显示两轴旋转在本题的增益或联合编码器相对逐行编码的优势。保留条件路径读取与旧主干，明确事实仍先解码再计算。停止中点题配方，不启动真实训练。

2026-12-24　[同一行情的镜像、滑窗与首根读回](./20261224_mirror_roll_v1/reports/20261224_cpu/review.md)。同一背景反射后，长窗高低点直接读回差距仍在。联合模型滑窗误差集中在新首根，冻结五个学习数换读法后，两种子的四个移位面板首根都读对。保留镜像诊断与逐价读回，结束本次镜像训练。不开真实训练或独立留出。

2026-12-24　[价格尺度、相邻取值与换题](./20261224_price_scale_context_v1/reports/20261224_cpu/review.md)。联合训练在 512 根人工游走中达到逐价底线，桥接样本的错误全部在首根。相邻取值展现专项效果，未过双种子关系、换题和相对保护。无真实网络执行，关闭本轮配方。

2026-12-24　[长窗影线、分位置写入和先后关系](./20261224_candle_resolution_v1/reports/20261224_cpu/review.md)。人工长窗分位置写入改善单档响应。逐价未达标，直接先后读取无增益。保留写入机制和无上下文对照，结束本配方。无真实训练或新 GPU 入口。

2026-12-24　[单份价格记忆与三种关系读法](./20261224_price_geometry_gpu_v1/README.md)。双种子各 8 轮，逐价梯度隔离。[两种子开发完成](./20261224_price_geometry_gpu_v1/reports/20261224_development_b7f7fcaf/review.md)，本配方未达标，关闭且不启动新训练。[AutoDL 命令](../docs/babel/PRICE_GEOMETRY_AUTODL.md)。

2026-12-24　[真实长窗与单向量关系复用资格](./20261223_long_window_readiness_v2/reports/20261223_cpu/review.md)。1 分钟主问题通过事前数据和人工通路资格。开发区只看前半段净涨跌就能猜对 89.04% 的极值顺序，四格等权后仅 50%。5 和 15 分钟校准不够，不能合并认定。结束人工短窗推演，建议一次真实长窗双种子验证。逐价学习和末层关系训练隔离，比较同一主干的直接内容、初始变换、学习变换。未发布正式训练入口，用户未启动 GPU，旧配方保持暂停。

2026-12-23　[同一向量的先后与解码定位](./20261223_order_resolution_v1/reports/20261223_cpu/review.md)。两个逐价模型都能从同一向量解码找对 384 组人工行情的两处极值位置。要求随背景反转先后时，线性读取四题全对均为 0 组。末根回看前已经很弱，不能将差距只归因于最后写入。结束本次人工分支，保留逐价主任务与独立解码。停止把直接可读语义视作逐价学习的必然结果。下一项决策回到最长 512 根真实历史的价格记忆与独立复用边界，未启动 GPU。

2026-12-23　[区间价格题是否回传的人工对照](./20261223_interval_gradient_v1/reports/20261223_cpu/review.md)。32 根人工对照中，联合训练让未教过的 12、24 根区间归一化均方误差降低 34% 至 41%。直接读两根影线的联合影响接近零，先后未改善，单根响应误差四项均增加。保留跨跨度迁移和同一向量两种读取的证据，关闭本次辅助梯度配方。优先核验只学逐价后，固定开头与尾部、只换中间事件先后是否仍可区分。未启动真实训练。

2026-12-23　[用逐价问题检验两段历史比较](./20261223_multiscale_price_questions_v1/reports/20261223_cpu/review.md)。逐根四价与选定区间的高低价增量在抽象维度上可以并存。人工读法能精确回答原题，晚段内部出现更高上影后六组检查全部失败。真实训练区只有 1 分钟远距离双影线题通过本次样本量筛查。保留收盘架构与逐价主任务，停止使用本次人工读法判断语义。下一步只检验辅助价格问题的梯度能否帮助未教过的跨度和先后关系，保护远近价格、影线、平价及转折。没有启动 GPU。

2026-12-23　[末根回看与逐位置写入](./20261223_attention_write_v3/reports/20261223_cpu/review.md)。一次查询同时更新当前与过去的写法有稳定界。人工有序例加入中性位置后仍能读出顺序，交互输入限幅修正极端幅度响应消失。可行性不代表模型学会选择历史。保留末根回看与逐位置写入，停止架构分支。只有正常向量中远端关系的增益和逐根价格保护能支持后续取舍。未开训。

2026-12-23　[收盘向量、价格保留与正常输入的关系读取](./20261223_window_contract_v1/reports/20261223_cpu/review.md)。连续价格的精确恢复受最窄环节限制。按位置写入的单向量有同时保价和表达关系的数学解，但两套完整读价和遮挡都成功的构造，对正常输入的同一背景读法仍能给出不同答案。建议采用变长收盘窗口，保留逐根四价和独立读回。停止以扩维或还原成绩推断语义。下次只核验正常向量能否利用远处背景且不损失同价、影线与峰谷。未开训。

2026-12-23　[价格监督、有序注意力与宽度](./20261223_ordered_price_v2/reports/20261223_cpu/review.md)。有序读取在24维两种子无干扰长窗各32/32组全对，加孤立大波动后各0/128组全对，逐条仍有75%。主比较96维两种子长窗32/32和14/32。完整价由显式差额保住，不能算作学得的语义。保留有序与无序的碰撞对照、价格保护及独立读回要求。停止本题扩宽和固定远近权重优化，不启动 GPU。

2026-12-23　[同价保护、内容汇总与真实训练区匹配](./20261223_order_transfer_v1/reports/20261223_cpu/review.md)。六路人工价格与严格转折均过。按内容汇总在一个种子上移至 144–192 根外仍 32 组全对，加干扰只有 66/128 组，另一个种子未复现。真实训练区严格非重叠匹配只剩 6 和 2 段，不能确立远端价值。保留同价、位置移位与干扰检查，关闭本配方。价格有简单的记录路径，不能据此宣称学会语义。不启动 GPU。

2026-12-23　[联合价格与历史关系的人工对照](./20261223_context_detail_v1/reports/20261223_cpu/review.md)。人工内点盲读在一个种子近处 128 组全对，移远仅 1 组，另一种子未复现。40 根短窗四价可全达标，但仍出现 976 个假峰谷，至少 846 个发生在含相邻平价处。保留单行及历史必要性检查，恢复同价共同映射要求，关闭本次相加和盲读配方。不启动原 96G 训练。

2026-12-23　[4096 维自带历史长度](./20261223_intrinsic_length_v1/reports/20261223_cpu/review.md)。人工前缀报长全部正确。方向相除和双坐标均过绝对门槛，但最近 64 根相对原方案最多分别下降 5.37 和 8.79 个百分点，超过 2 个百分点保护。逐价还原允许绕过历史条件。保留结构报长和单行独立读回原则，结束两种读写配方。原 96G 训练仍暂停，不启动真实预检或训练。

2026-12-23　[同价读回与冻结报长定位](./20261223_frozen_length_v1/reports/20261223_cpu/review.md)。冻结报价后的定位证实，部分细报价行情已能读回，报长仍截断历史。原压力面板一组平价缺失 18.41%，超过 15%，当前配方结案。 不启动原 96G 方案。保留同价共享和独立读回证据。若重新立项，先区分长度应由网络学习还是可由存储结构确定。未改变现行标准。

2026-12-23　[损失设计复核](./20261223_prefix_loss_audit_v2/reports/20261223_cpu/review.md)。人工双种子四组完成，合改主判失败。暂停下方 96G 长训，没有新 GPU 入口。

2026-12-23　已暂停的[四轮远端价格记忆对照](./20261223_prefix_distance_gpu_v1/README.md)。原权重与距离补偿各两个种子，用户指定 96G 单卡、预检估时、不设时限。[事前判据](./20261223_prefix_distance_gpu_v1/DECISION.md)。[原单行普查版](./20261223_prefix_price_gpu_v2/README.md) 和更早发布均保留，待新版预检。

2026-12-21　[主动回看开发复核](../docs/babel/BABEL_ROADMAP.md#active-history-result)。两种子完成，主动选择未过线。保留原 A 和固定极值读法作参照，关闭本次选择配方。编码器保持冻结。无自动后续，不晋升，不开留出。

2026-12-21　[关键历史的定位与回看](../docs/babel/BABEL_ROADMAP.md#selective-history)。局部四维压缩未通过。冻结人工补验能够读取已存价格，固定统计的组合题高于学习背景。真实行情仅做训练区计数。当时只建议限定验证，未发布正式入口。

2026-12-21　[价格关系四组开发复核](../docs/babel/BABEL_ROADMAP.md#price-relation-result)。双种子各组均完成 4,096 步。价格和背景检查通过，关系增量未达线。停止本配方，不晋升，不开留出。完整包离机核验待补。

此前[150 分钟预检](../docs/babel/BABEL_ROADMAP.md#budget-150)已通过。算法和原判据不变。

前版[正式预检前复查](../docs/babel/BABEL_ROADMAP.md#fixed-preflight-review)。该版因超出原预检估算上限已停止。 两种差值能力分开验。

此前[人工行情动态调权对照](../docs/babel/BABEL_ROADMAP.md#dynamic-balance)。动态调权未过双种子判据，结案。 真实训练未启动，人工系数不带入真实预检。

[真实训练行情预检校准](../docs/babel/BABEL_ROADMAP.md#price-relation-calibrated)。已按用户决定恢复固定方案。 正式步骤、曲线、主判和数据资格不变。

上一版[历史开盘、差值与四组学习曲线](../docs/babel/BABEL_ROADMAP.md#price-relation-curves)。之前固定系数版本未启动，由上方独立校准版本取代。 每步测真实梯度，17 个时间点只监测，不选模型。保持原判据并增加背景交互检查。

首版[四组价格关系 GPU 实验](../docs/babel/BABEL_ROADMAP.md#price-relation-gpu)。未开训，已由上方新版取代。 五项同算，仅两处梯度开关不同。交叉题仅作诊断，单影上下分近远逐层核验。

前轮[可逆价格与行情关系](../docs/babel/BABEL_ROADMAP.md#price-relation)。该建议已落实为上方独立实验。 单条行情、交叉组合、孤立影线分别报告。价格可逆与语义读取分别验，较早考点须向前取足历史。

前轮[滑动窗口和背景](../docs/babel/BABEL_ROADMAP.md#sliding-innovation)。已由上方价格关系研究取代。 先转到同一背景再做差，挡住末行抄价。单份读取和交叉配对分开，224 个位置在每个母对内平均。

前轮[价格学习和相似度的用途](../docs/babel/BABEL_ROADMAP.md#price-emergence)。已由上方滑窗研究取代。 完整状态读取、遮挡拼回和价格回放分开评。相似度监督的增益需要和只从价格学习的同容量对照比较。旧三窗题保留时段混杂记录。

前轮[价格精度约束与直接检索](../docs/babel/BABEL_ROADMAP.md#precision-contract)。建议单独准备一次真实 GPU 机制试验。原四组与旧配方保持关闭，不启动。真实执行须独立发布、通过 CUDA 逐位预检并由用户启动。 必须分开回放格号、学习读价、原生夹角和读回后计算。方向损失不得由波动优势抵消。

前轮[单向量与相似度](../docs/babel/BABEL_ROADMAP.md#single-vector-geometry)。保留单向量目标。相似度线性变换与正负响应两份配方结案，等容量价格参照与组内定位均有未通过项。原四组保持暂停，无 CUDA 计划，不租卡。 人工行情的神经结果、真实训练区的算术和实际市场网络结果分别报告。存储后直接比较、读回后比较与原始价格算术分开计分。

前轮[逐根回读、整窗向量和变长历史](../docs/babel/BABEL_ROADMAP.md#stable-patch-context)。原互补分钟四组暂停。保留逐根回读和 512 根共同题面。整窗稳定性与加入更早历史均未过，本配方结案，不安排 GPU。 同一历史按八次全对与逐次正确分别报告。核对错配历史与仅缩小原估计，不能把变平带来的误差下降计作记忆增益。

前轮[时间与价格研究汇总](../docs/babel/BABEL_ROADMAP.md#time-price-research)。原互补分钟四组暂停。时间与价格几何、整窗回读补验和事后给例子的原配方全部结案。仅建议一次远端信息机制验证。尚无新 CUDA 入口，不启动、不租卡。 真实报价回放、读取逐根行与单独读取整窗行分别报告。

此前的[互补分钟四组 GPU 训练与学习曲线](20261218_disjoint_clock_gpu_v3/README.md)。前两版均未开训。本版保留 24 轮，14 个时点在两个种子全部训练完成后重放。用户已决定暂停。双种子四组只比较两项相似度的可见分钟和梯度，检查结构顺序、整窗应用、连续峰谷和非转折误报。[预先判据](20261218_disjoint_clock_gpu_v3/DECISION.md)仅用于机制探索，合约反向题仍未决。 v3 保留原评测，另用同位置相减排查固定位置影响，在刚确认和即将移出窗口时核对转折与误报。两套要求均满足才支持机制归因。

此前为[尺度与移位筛查](20261218_scale_and_shift_v1/reports/20261218_cpu/review.md)和[互补时间观察](20261218_disjoint_clock_v1/reports/20261218_cpu/review.md)。两批均只运行合成网络及训练区算术。首次结构检索未过，单次补验通过研究条件，误报有代价，未超过强固定法。[GPU 研究建议](20261218_disjoint_clock_v1/reports/20261218_cpu/gpu.md)由上述独立实验落实。

此前已完成[历史记忆机制复核](20261217_memory_mechanisms_gpu_v1/reports/20261218_development_fa15a98f/review.md)。两个种子各两组 3,984 步已评测，保留[原判据](20261217_memory_mechanisms_gpu_v1/DECISION.md)。增大保存空间有助于方向和振幅，训练后短折返的独立线性可读性下降，三项均未胜固定法。合约反向题覆盖仍不足。配方结案，无新训练排队，禁止晋升与解封最终留出。完整包备份仍待核验。

前次为[变长与历史地址](20261217_growing_history_v1/reports/20261217_cpu/review.md)、[固定参照复算](20261217_growing_history_v2/reports/20261217_cpu/review.md)和[真实相反顺序资格](20261217_confirmed_turns_v1/reports/20261217_cpu/review.md)。直接变长替换未通过。正式实现暂停，[容量与读取设计](20261217_growing_history_v1/reports/20261217_cpu/gpu.md)只作研究建议，禁止沿用旧命令。

此前为[同一转折跨窗口核对](20261217_boundary_audit_v2/reports/20261217_cpu/review.md)和[全位置分辨率检查](20261217_address_resolution_v1/reports/20261217_cpu/review.md)。原小模型未能跨窗稳定辨认峰谷，交界网络和平移损失均关闭。全地址评测通过算术灵敏度筛查，建议一次保存容量验证，尚无正式 GPU 入口。 [固定题与入口修复](20261217_boundary_audit_v1/reports/20261217_cpu/review.md)保留，没有重新排队。[GPU 决策卡草案](20261217_boundary_audit_v2/reports/20261217_cpu/gpu.md)不含启动命令。

此前为[逐根记忆与回看](20261217_causal_revisit_v1/reports/20261217_cpu/review.md)、[振幅联合训练](20261217_joint_history_v1/reports/20261217_cpu/review.md)。基础方案值得做一次真实容量验证。每根收盘只交付一个状态，九级合并，不额外回看。振幅共同更新损伤方向，保留作诊断。未发布正式训练入口。 [研究设计](20261217_joint_history_v1/reports/20261217_cpu/gpu.md)不能作为启动命令。

此前为[跨合约同期价格监督](20261217_cross_observation_v1/reports/20261217_cpu/review.md)和[513 根真实数据资格](20261217_twin_capacity_v1/reports/20261217_cpu/review.md)。此前只读 192 个学习数做历史检索。未训练真实行情，未证明超过固定收盘投影。原上机方案暂停。

此前为[远处顺序表达证明及下一步方案](20261217_remote_order_witness_v1/reports/20261217_cpu/review.md)和[升维可逆记录与左右分布](20261217_lifted_history_v1/reports/20261217_cpu/review.md)。该提案暂停。局部能力合成达标，深层贡献未证实。 合成验证和真实训练区算术分开记录。[逐根可逆的初步核对](20261217_reversible_sequence_v2/reports/20261217_cpu/review.md)、[限定复查](20261217_process_moments_v2/reports/20261217_cpu/review.md)及两次工程中止保留。无自动训练入口。

用户暂停了[可逆记忆三组 GPU 路径监督](20261217_path_supervision_gpu_v1/README.md)。[判据](20261217_path_supervision_gpu_v1/DECISION.md)与[代码复核](20261217_path_supervision_gpu_v1/AUDIT.md)均已固定。种子 42、43 各自共享底座和三组初值，保持同一批次、步数、整窗评分和跨位置复核。该次发布没有开训。

此前为[逐根注意力的跨窗复核](20261217_phase_transfer_v1/reports/20261217_cpu/review.md)。[分块、多尺度和扩大参数对照](20261217_temporal_attention_v1/reports/20261217_cpu/review.md)的主项未通过。[真实训练区先后题](20261217_native_order_v1/reports/20261217_cpu/review.md)只做数据算术。扩大局部组达到合成单组条件。建议一次训练目标对照，三个目录均无真实训练入口。

此前为[可逆向量的块内变化研究](20261217_centered_lift_v1/reports/20261217_cpu/review.md)。[互补观察](20261217_reversible_views_v1/reports/20261217_cpu/review.md)、[反射对称](20261217_reflection_memory_v1/reports/20261217_cpu/review.md)、[示例检索](20261217_conditional_match_v1/reports/20261217_cpu/review.md)的失败各自保留。新组达到合成筛选标准，建议真实验证。四个目录均无真实 GPU 训练入口。

此前为[完整相对价格与单向量读取](20261217_relative_embedding_v2/README.md)。[精度复核与信息来源](20261217_relative_embedding_v2/reports/20261217_input_and_routes/review.md)通过输入检查和合成接口验证。第一次[单精度检查](20261217_relative_embedding_v1/reports/20261217_quote_precision/review.md)未过，记录保留。新目录没有正式训练入口。

此前另有[小模型同题与换长度评测](20261216_small_reader_eval_v1/README.md)。冻结主训练不变。补测只读取轻量复核包中已经保存的向量及可核对的历史行情，在本机做算术。两项分别记录，不重训。

此前见[跨品种示例辨认 GPU 实验](20261216_example_readout_gpu_v1/README.md)。两组只有示例损失是否回传不同。预检与正式启动分开，双种子各配对更新 4,096 步，用户在 AutoDL 操作。此处交付代码，尚无 CUDA 成绩。

此前见[保留能力和价格过程核查](20261216_price_evidence_v1/reports/20261216_screen/review.md)与[下一次真实验证的建议](20261216_price_evidence_v1/reports/20261216_screen/design.md)。只运行已发布的本地算术和八次合成试验。停止目前的可写码，保留固定记录上的示例读取问题。未启动真实训练。

此前见[冻结顺序诊断复核](20261216_frozen_order_gpu_v2/reports/20261216_development_51238ce5/review.md)。四组回放逐值相同，16 项记录复算完成。训练后汇总前局部顺序更难读，全局摘要接近猜测。按预定分支停止，不追加训练。

此前见[逐根状态与冻结干预方案](20261216_order_intervention_v1/reports/20261216_screen/review.md)、[逐根写入](20261216_asof_state_v1/reports/20261216_screen/review.md)、[越界定位](20261216_contact_v1/reports/20261216_screen/review.md)和[遮挡上下文](20261216_mask_context_v1/reports/20261216_screen/review.md)。四项均为已完成的数据算术。此前建议的同一事实逐层诊断已经完成。

此前见[指定区间再定标](20261216_region_access_v1/reports/20261216_screen/review.md)、[示例检索](20261216_example_search_v1/reports/20261216_screen/review.md)、[同时段检验](20261216_shared_episode_v1/reports/20261216_screen/review.md)与[跨度筛查](20261216_span_transfer_v1/reports/20261216_synthetic/review.md)及其[算术修复](20261216_span_transfer_v2/reports/20261216_frozen/review.md)。本批结束，保留无需训练的强对照。没有启用新训练入口。

[真实行情价格参照对照](20261216_reference_gpu_v2/README.md)四路均完成 4,096 步。[结果与证据](20261216_reference_gpu_v2/reports/20261216_development_139952ad/review.md)已按[冻结判据](20261216_reference_gpu_v2/DECISION.md)复核。保留末收参照和近期持续、反复的辅助证据。主判未过，结束本配方，暂不安排新训练。两份原始完整包已随本轮[离机核验](20261216_frozen_order_gpu_v2/reports/20261216_development_51238ce5/receipt.json)。

此前[稳定记录与当前摘要](20261216_stable_content_v1/reports/20261216_screen/review.md)及[同价补充检查](20261216_reference_precision_v1/reports/20261216_screen/review.md)均已完成。两项只运行合成模型，真实部分只做算术。[原提案](../docs/babel/BABEL_ROADMAP.md#stable-content)的正式实现见上方入口。

此前完成[冻结状态的路径与末端复核](20261216_path_readback_v1/reports/20261216_gate/review.md)。[主判据](20261216_path_readback_v1/DECISION.md)未过，停止整根平移式的价格校正。只作 CPU 合成定位。

此前完成[逐根字节与交叉出题的合成检查](20261215_crossfit_screen_v1/reports/20261215_synthetic_gate/review.md)。[判据](20261215_crossfit_screen_v1/DECISION.md)未过，停止本组合。无真实训练入口。

此前只含 CPU 研究。[互补观察及合成检查](20261215_disjoint_views_v1/reports/20261215_gate/review.md) · [拿掉配对头的复核](20261215_disjoint_readback_v1/reports/20261215_readback/review.md) · [此前互补观察提案](../docs/babel/BABEL_ROADMAP.md#disjoint-proposal) · [当时的结构提案](../docs/babel/BABEL_ROADMAP.md#cross-fit-plan)。没有真实训练入口，不能用旧命令开训。

此前为[段内位置的配对训练](20261215_position_memory_v1/README.md)。[判断规则](20261215_position_memory_v1/DECISION.md)与[开训复查](20261215_position_memory_v1/reports/20261215_readiness/review.md)已归档。[开发复核](20261215_position_memory_v1/reports/20261215_development_ee069d44/review.md)已结束此次配方，不追加训练。

此前为[同容量顺序与幅度的上机判断](20261215_conditional_capacity_v2/README.md)。[共享原型未过](20261215_conditional_capacity_v1/reports/20261215_capacity/review.md)，[有界定位和结构反例](20261215_conditional_capacity_v2/reports/20261215_gate/review.md)支持一次独立 GPU 机制验证。当时两个入口只运行行情算术和合成数据，禁止当作正式训练脚本。

此前为[换参照与跨品种检索](20261215_range_reentry_v1/README.md)。[开发数据复核完成](20261215_range_reentry_v1/reports/20261215_development_arithmetic/review.md)，无 GPU 训练。固定相似排序无法覆盖相互矛盾的提问。待验证按问题读同一份状态。

此前为[固定记忆后联合修正价位](20261215_price_consensus_v1/README.md)。原过程模型只读。两个种子各比较三种读法，另做同权重约束检查。[判据](20261215_price_consensus_v1/DECISION.md) · [上机前证据](20261215_price_consensus_v1/reports/20261215_cpu_readiness/review.md)。[两种子开发集已结案](20261215_price_consensus_v1/reports/20261215_development_648999be/review.md)。额外读取记忆与放开两处收盘均有收益，逐根平滑损伤真实转折召回，正式候选不晋级，完整模型离机核验待办。

已归档的[单行价格与先后、持续和反复](20261215_event_memory_v3/README.md)。四路训练已完成。[开发结果与备份范围](20261215_event_memory_v3/reports/20261215_development_0fe1ea31/review.md)显示过程题和局部峰谷有改善，价格保护未过，停止该配方。完整模型离机回执待核。[事前判据](20261215_event_memory_v3/DECISION.md)

此前的[一行向量能否记住行情发生的顺序](20261214_ordered_geometry_v1/README.md)。普通组与有序汇总组的对照留档，先看[目标复核](20261214_ordered_geometry_v1/reports/20261214_training_target_check/review.md)。[事前判据](20261214_ordered_geometry_v1/DECISION.md)

[先前的查询式记忆与专家对照](20261214_queryable_memory_v1/README.md)保留版本及其[研究复核](20261214_queryable_memory_v1/reports/20261214_geometry_and_order/review.md)，无需先运行。

最近完成的[四任务同一步学习 K 线 embedding](20261212_four_task_embedding_v2/README.md)已核对两个种子各 24,576 步。[开发复核与历史检索](20261212_four_task_embedding_v2/reports/20261212_development_08a0d9c5/review.md)显示主档未通过，仅末根影线入围。1、5 分钟末根影线的确认结果和两份完整包的离机回执待核。本配方不加训。

一个目录对应一个明确问题及其匹配对照。例如早期 P2/P3 的两种状态分配和成对种子使用同一实验版本，每次运行写独立的 run 目录，共用已冻结的比较协议。

```text
experiments/YYYYMMDD_question_v1/
├── README.md          前因、假设、训练说明、完整启动/导出、接受/停止与限制
├── experiment.json    ID、任务、状态、来源/前身、入口与数据身份
├── configs/           本轮所有臂/seed/预算/选择/数值配置
├── src/               本轮model、data、loss、train、evaluate代码
├── scripts/           本轮启动、恢复、打包脚本
├── requirements.lock  本轮固定依赖；发布时补环境/设备回执
├── tests/             本轮因果、损失、坐标、恢复等检查
├── release.json       发布快照SHA；不再改写
├── reports/<run_id>/  轻量报告，只追加；不覆盖原包/评价
└── runs/<run_id>/     权重、优化器和缓存；忽略Git，另作离机备份
```

`_template`只有结构和未就绪标记，没有可运行训练代码。复制模板后使用新ID，不能把模板当已完成实验。数据审计类实验的模型/神经训练项为不适用，不伪造占位模型。

- 新假设、新模型/损失/训练/评测配方必须新目录；未发布的同一实验草稿允许在自己的目录内完善。
- 发布或开始执行前封存。冻结后的小修复也用新版本，例如`..._v2`；记录`predecessor`、改动原因、受影响结论，旧目录保留。
- 同一已冻结配置的seed、合法断点恢复、预定控制臂是新run，不是新实验代码。改变科学配置就是新版本。
- 禁止从兄弟实验、旧`src/obson`或外部可变研究脚本导入/执行。需要复用就复制最小文件并登记来源哈希；以后修改只影响新副本。
- 外部Python库依赖固定；大数据和只读参照权重按清单/SHA定位，不在多个目录重复存放。内部链接不能指向兄弟目录。
- `release.json`绑定本轮所有源码、配置、测试、说明和依赖；原报告另列校验。新的报告可追加，已有报告字节不能改。纠错报告新run或新文件注明取代对象。
- `tools/`仅放治理工具，不承载可变共享模型、特征、损失或科学评价；检查器变化不能改变已封存实验的数值逻辑。

发布前流程：完善README及完整配置 → 本地合成/隔离检查 → 锁定协议 → 生成release → 检查并推送 → AutoDL同提交预检 → 正式运行。真实运行版本、数据身份和环境写入run清单。完整备份与独立目录干净恢复仍必需。

```bash
# 只在本实验真正就绪后封存；这里的ID是格式示例，不可直接执行
python3 tools/experiment_guard.py --seal YYYYMMDD_question_v1
python3 tools/experiment_guard.py --base HEAD
```

检查器覆盖目录、常见跨实验导入、符号链接、发布哈希和相对Git基线的冻结文件变更。它不证明任意动态代码没有逃逸、不证明环境可恢复、更不证明模型有效；发布审查和干净环境预检负责补足这些部分。GitHub分支保护不是本工具能自动保证的事。
