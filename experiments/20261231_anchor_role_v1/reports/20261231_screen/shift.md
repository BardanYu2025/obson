# 事后检查｜为什么不能把换序失败扩大解释

[返回结果](review.md) · [数值](shift.json) · [事前标准](../../README.md)

发现两个起点在换序时都比保持原答案的变化误差大之后，复算原题。未修改输入、模型、评分、训练或判定。这里只用已锁定的人工生成和真实训练区价格算术，未运行真实模型。

为防止调换 4 根的段落后出现人工跳空，每段首开、首收、尾收都对齐 10000。32 根中至少 16 根同价。检查的第 16 根必然在其中。其余 31 根与它同收的数量，从人工普通图的中位 1、最多 12，变成压力图中位 16、最少 15。两组观察范围没有重叠。

对每个参考时点，前后各有一张九项频率表。只要时点对任一端与参考时点同收，就落入五格之一。第一列先给各表中这五格的概率和，再跨表平均。第二列给互换远处历史后，这五格变化平方和在全部九格变化平方和中的占比。两列都用真值。第二列并非这五格造成的模型误差占比。

| 观察条件 | 含同价的时点对 | 含同价的格子占答案变化的份额 |
|---|---:|---:|
| 普通人工图，第 16 根 | 11.31% | 未构造互换 |
| 人工压力图，第 16 根 | 87.52% | 93.61% |
| 训练区后期，32 个参考位置 | 3.60% | 0.21% |
| 其中复杂往返 | 3.75% | 0.34% |
| 另八品种 | 3.00% | 0.13% |
| 其中复杂往返 | 3.25% | 0.25% |

若这五格的预测完全不动，即使另外四格的变化猜得一丝不差，人工压力图的误差比仍至少为 0.9361，高于事前上限 0.75。此题对同价的依赖是可证明的。无法从现有聚合记录反推出模型具体错在哪一格。不同长度、图的来源、换序方式和参考位置都可能影响占比，不做逐项因果归因。真实算术中虽然价格取自实际交易，换序后的图仍属人为干预。

保留原判失败，限制其解释范围。要判断正常行情里能否按背景调整，宜优先使用未拼接的重叠历史，整对留在同一时间划分，重叠窗口不增加独立证据数。另保留极端同价压力并单列。不能在看过结果后把已失败的压力项移出本轮决策。

## 原件复算摘录

按第 231 步发布 987fc94 的独立副本，将其 src 加入本次进程的模块路径。M 为锁定的训练缓存，QA 为排除池，VR 为原结果目录，VW 为新的空输出目录。下列是等价的算术记录。人工生成、换序和频率函数均来自该次发布。复算核对了 792 对应变人工图，和真实算术的原始变化总量。

~~~python
from trial import edit
from paths import tape
from role import tables
from market import repeated
from frames import parent_runs, forbidden, CUT
from base import save, read, sha, ROOT
from pathlib import Path
import os
import numpy as np

for f,digest in read(ROOT/'release.json')['files'].items():
    assert sha(ROOT/f)==digest
out={}
tied=[1,3,4,5,7]
def stat(m,delta=None):
    u={'windows':len(m),'tables':int(m.size//18),'tie_frequency':float(m[...,tied].sum(-1).mean())}
    if delta is not None:
        t=delta**2
        u.update(tie_change_share=float(t[...,tied].sum()/t.sum()),change_norm=float(t.sum()/len(m)))
    return u
x,y,z=edit(tape(1024,763864)).numpy().reshape(3,1024,32,4)
a,b,h=[tables(v[:,:,3])[:,7] for v in [x,y,z]]
assert np.array_equal(a,h) and np.any(b!=a,axis=(1,2)).sum()==792
out["synthetic_edit"]=stat(a,b-a)
for name,u in [('ordinary',tape(2048,763862).numpy()),('edit',x)]:
    c=u[:,:,3]
    count=np.count_nonzero(c==c[:,15:16],axis=1)-1
    out[name]=dict(stat(tables(c)[:,7]),median=float(np.median(count)),minimum=int(count.min()),maximum=int(count.max()))
tape0,by,reserved=parent_runs(Path(os.environ["M"]))
exc=forbidden(Path(os.environ["QA"]))
rows={'later':[],'other':[]}
for (p,c),runs in by.items():
    for i,j in runs[1]:
        for k in range(i,j-511,512):
            a,b=tape0[k,0],tape0[k+511,0]
            if a>=CUT and not any(a<y and b>=u for u,y in exc[c]):
                rows['other' if p in reserved else 'later'].append(tape0[k:k+512,1:])
order=np.r_[0:16,384:496,128:384,16:128,496:512]
assert len(set(order))==512
for name,r in rows.items():
    x=np.stack(r)
    c=x[:,:,3]
    def compute(y):
        return np.concatenate([tables(y[j:j+192],8) for j in range(0,len(y),192)])
    a=compute(c)
    b=compute(c[:,order])
    for label,mask in [('all',np.ones(len(c),bool)),('repeat',repeated(x))]:
        u=stat(a[mask],b[mask]-a[mask])
        v=read(Path(os.environ['VR'])/'market.json')['panels'][name][label]
        assert v['count']==u['windows'] and abs(v['order_change']-u['change_norm']/64)<1e-12
        out[name+'_'+label]=u
save(Path(os.environ['VW'])/'post.json',out)
print(out)
~~~
