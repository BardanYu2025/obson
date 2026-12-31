# 如何在真实滚动行情里识别确实有用的改选

[返回结果](review.md) · [计算记录](natural.json) · [换序压力检查](shift.md)

这是看到人工压力问题后的解释性算术。它不改变事前判定，不用模型，不是新增的确认集。下列样本取自同一训练区，重用历史。没有把两张图拿来联合编码。

## 在同一批旧 K 线上问两次

同一品种、同一合约、同一有效段内，按 1,024 根不重叠分组。整组都在训练期 2021 年初之后、2022 年 10 月前，排除与匿名池相交的组。只取前 640 根。时间为有效栏序，可能跨休市。取两次已经收盘的历史。

    第一次   [   1 ─────────── 512 ]
    第二次           [ 129 ─────────── 640 ]
    共同提问                257, 265, …, 377

用两张图共有的 16 个真实地址，每次各挑两根。两次每根候选的 OHLC 和附近大量价格都完全一样，前一次最早的 128 根离开了，后来又有 128 根走进来。每次只用那时已发生的历史算关系。使用原来的两张收盘频率表选取关键位置，分别用高低中点衡量换边和穿越。后一次内容只能用于第二次作答与事后对照。它不会暴露给第一次。选取范围按成对的固定偏移设计，这个试验不证明整张图上任意位置的能力。

## 不改变选择，理论上能得多高

设 f 和 g 是两次对同一候选的实际价值向量。设 K(v) 是 v 的两个最大数之和。两次都能选时，最好成绩是 A=K(f)+K(g)。两次必须使用同一对历史位置时，最好成绩是 B=K(f+g)。每个固定选择的两次得分之和都不超过 B，且 B≤A。这个上界允许事后看到两次标准答案，普通模型没有这个条件。它不能作为线上基线。

下面全部以总 A 为 100。原收盘列只看各自窗口的收盘表。互换列将两图的选择交换后按原坐标核分。固定上限列给总 B 占比。最后一列是存在一个固定选择让两次都满分的窗口对比例。按原始计分，平手到小数点后十位均分。

| 样本 | 用途 | 原收盘 | 互换 | 固定上限 | 固定也能满分的对数占比 |
|---|---|---:|---:|---:|---:|
| 后期 31 品种，4,684 对 | 换边 | 99.80 | 92.02 | 97.93 | 35.25% |
| 同上 | 穿越 | 86.79 | 80.47 | 96.62 | 23.70% |
| 其中首图复杂往返 1,074 对 | 换边 | 99.74 | 87.97 | 96.65 | 30.26% |
| 同上 | 穿越 | 87.51 | 81.38 | 96.75 | 23.09% |
| 另八品种，997 对 | 换边 | 99.80 | 91.60 | 97.78 | 33.80% |
| 同上 | 穿越 | 86.68 | 80.03 | 96.38 | 23.37% |
| 其中首图复杂往返 251 对 | 换边 | 99.76 | 87.64 | 96.67 | 29.48% |
| 同上 | 穿越 | 86.31 | 79.58 | 96.29 | 19.92% |

**辨别能力取决于升降的幅度。** 例如后期换边题，约 65% 的图对必须换选择才能全对。但很多替代位置只差一点。即使两个窗口都答到最优，相对最优固定选择也只有 2.07 个百分点空间。穿越题中，按收盘表改选比交换选择好约 6.32 个百分点，仍没超过知道两次答案的固定选择上限。这不能说模型一定没用前后文。这个上界是充分证据标准的一部分，不是必要条件。两类成绩不能相减当模型的净增益。

重叠窗的自然价格变化中，涉及同价的五格对九格频率表变化平方和的贡献约 0.50% 和 0.35%。图对有自然位置漂移、掉出和新增，不能把差异全归因于哪一项。没有用合成接缝，未发现同价主导。这一对照和原来的人造压力题要分开判读。前面四个真实面板的 3 个百分点规则比较的是用途互换和远处置换，不适用于这里的静态上限。

## 这改变了训练的方向

不要根据两个窗口是否选了同一根来给奖励。最容易入选的历史可能确实一直重要。比较同一批候选上两次实际用途的差值。

设 p₀、p₁ 是分别从两份状态给出的分值向量。定义 e₀=p₀−f，e₁=p₁−g。两个窗口独立监督的平均平方损失恒等于

    (‖e₀‖² + ‖e₁‖²)/2 = ‖(e₀+e₁)/2‖² + ‖e₁−e₀‖²/4

普通逐窗训练已经包含改变答案的压力。若大部分是共同成分，整体高分可以掩盖第二项很差。直接再加差分损失只是改权重。用两次完整 embedding 相减还混入位置移动和旧数据离开。更重要的是让模型在不知道要考哪一种变化时，学会在整体背景下挑出有用的旧证据。

可以在候选维上减去各次分数的均值，用成对的相对变化查排序。再设 a、b 为两次实际选择向量，每个分量在 0 与 1 之间，总和各为 2。匹配与互换的净收益有一个无须拟合读头的恒等式。

    ⟨a,f⟩ + ⟨b,g⟩ − ⟨a,g⟩ − ⟨b,f⟩ = ⟨a−b, f−g⟩

固定选择严格得零。无根据地乱换也没有必然收益。即使分数整体一起增长，右边仍自动扣掉共同增长。该统计量自身无法排除只靠地址漂移取巧、只顾改选却选择了很差的证据，必须同时报告单次效用、应稳损失、只看相对位置、局部与简单价格参照。同一用途上，若实际成绩还超过 B，可以进一步排除任何逐对固定选择。

以上只给可用的数学判别，不能直接当作新模型的奖励。两次揭晓的答案若都来自设计者的价格公式，最大化它只能保证会这两种用途。未教用途、同价压力、跨品种和独立人工核验仍须保留。图对按整对和行情区间划分，一份窗口不得跨训练与检验。

## 算术复核

与同价检查使用同一份第 231 步代码副本和输入，输出写到空目录 VW。

~~~python
from pathlib import Path
import os
import numpy as np
from market import repeated
from role import tables,unseen,roles,select
from frames import parent_runs,forbidden,CUT
from base import ROOT,sha,read,save
for f,digest in read(ROOT/"release.json")["files"].items():
    assert sha(ROOT/f)==digest
x,by,reserved=parent_runs(Path(os.environ['M']))
drop=forbidden(Path(os.environ['QA']))
rows={'later':[], 'other':[]}
for (p,c),all_runs in by.items():
    for start,end in all_runs[1]:
        for i in range(start,end-1023,1024):
            a,b=x[i,0],x[i+1023,0]
            if a>=CUT and not any(a<r and b>=l for l,r in drop[c]):
                rows["other" if p in reserved else "later"].append((x[i:i+640,1:],p))
def stats(a,sl):
    y=tables(a[:,:,3],8)[:,sl]
    return y, roles(y), unseen(a,8)[:,:,sl]
def summarize(q):
    a=q[:,:512]; b=q[:,128:]
    assert np.array_equal(a[:,256:384],b[:,128:256])
    g,h,y=stats(a,slice(16,32)); k,m,t=stats(b,slice(0,16))
    delta=(g-k)**2
    ideal=select(y,y)+select(t,t)
    correct=select(h,y)+select(m,t)
    wrong=select(h,t)+select(m,y)
    # Same selection made on both readings. Even an oracle can only take the two largest sums.
    static=select(y+t,y+t)
    assert np.all(static[:,:2]<=ideal[:,:2]+1e-8)
    return dict(ideal=ideal[:,:2],correct=correct[:,:2],wrong=wrong[:,:2],static=static[:,:2],
        ties=delta[:,:,:,[1,3,4,5,7]].sum((1,2,3)),total=delta.sum((1,2,3)),
        exact=(static[:,:2]>=ideal[:,:2]-1e-9),repeat=repeated(a))
out={}
for name,batch in rows.items():
    v=np.stack([r[0] for r in batch])
    blocks=[summarize(v[j:j+128]) for j in range(0,len(v),128)]
    z={k:np.concatenate([b[k] for b in blocks]) for k in blocks[0]}
    for sub,keep in [('all',np.ones(len(v),bool)),('repeat',z['repeat'])]:
        sums={k:a[keep].sum(0) for k,a in z.items()}
        out[name+'_'+sub]=dict(pairs=int(keep.sum()),products=len({batch[j][1] for j in np.flatnonzero(keep)}),
            tie_share=float(sums['ties']/sums['total']),static_sufficient=z['exact'][keep].mean(0).tolist(),
            **{k:(sums[k]/sums['ideal']).tolist() for k in ['correct','wrong','static']})
save(Path(os.environ["VW"])/"natural.json",out)
print(out)
~~~
