# 对前述计数的独立复算

不改判分，只复查四十八个价格误差和真实窗口的计数。源码按最高价频数计算上界，这里把各组排序后逐对配出。跨区的第二条边判据来自一个简单事实，在两侧都有至少两个非孤立顶点的二分图里，若一条边的两端已经覆盖所有其他边，那么从两端各找一个不同的邻居就组成两条不相交的边。若未覆盖则已经有第二条边。复核只重算跨区 0、1、至少 2 对三档，未独立复算跨区总配对数。

~~~bash
Z=experiments/20261224_impression_access_v1
M=experiments/20261224_price_geometry_gpu_v1/runs/offline/test-remote/inputs
export PYTHONPATH="$PWD/$Z" PYTHONDONTWRITEBYTECODE=1
.venv/bin/python - "$M" <<'PY'
import sys, json
from pathlib import Path
import numpy as np
from collections import Counter
from src.identity import ROOT, CFG, read, verify, sha
path=Path(sys.argv[1])
d=ROOT/'reports/20261224_cpu'
e=read(d/'evidence.json')
assert e['release']==verify()
for file,meta in read(ROOT/'configs/tape.json').items():
    assert sha(path/file)==meta['sha256']
facts={}
bars=np.memmap(path/'bars.i8',dtype='<i8',mode='r').reshape(-1,5)
runs=read(path/'runs.json')
# Independent two-pair witness. Pair each sorted lower half with the upper half.
# The far test needs only zero / one / at least two. A nonempty bipartite
# graph has matching size one precisely when all edges share one vertex.
def count(x):
    boxes={}
    for i,(o,h,l,c) in enumerate(x.tolist()):
        boxes.setdefault((o,c,h-l),[]).append((i,h))
    allpairs=remote=0
    for g in boxes.values():
        if len(g)<2: continue
        a=sorted(h for _,h in g)
        if a[0]==a[-1]:continue
        r=len(a)//2
        allpairs+=sum(u!=v for u,v in zip(a[:r],a[-r:]))
        if remote>=2 or g[0][0]>=128 or g[-1][0]<384: continue
        L=[h for i,h in g if i<128]
        R=[h for i,h in g if i>=384]
        mL=len(L) if min(R)!=max(R) else sum(h!=R[0] for h in L)
        mR=len(R) if min(L)!=max(L) else sum(h!=L[0] for h in R)
        remote+=min(mL,mR,2)
    return allpairs,min(2,remote)
for period,ref in e['market'].items():
    sums,dist=[],[]
    for product,contract,k,part,i,n in runs:
        if part!='train' or str(k)!=period:continue
        for j in range(i,i+n-511,512):
            a,b=count(bars[j:j+512,1:])
            sums.append(a)
            dist.append(b)
    def summary(z):
        return [len(z),sum(v>0 for v in z),sum(v>=2 for v in z)]
    for name,z in [('anywhere',sums),('far',dist)]:
        assert summary(z)==[ref[name][i] for i in ('windows','one_or_more','two_or_more')]
    assert sum(sums)==ref['anywhere']['sum'] and float(np.median(sums))==ref['anywhere']['median']
    facts[period]=dict(anywhere=summary(sums),far=summary(dist),pairs=sum(sums),median=float(np.median(sums)))
    print(period,facts[period],flush=True)
for law in CFG['arms']:
    r=e['finite'][law]
    for i in range(4):
        for j in range(4):
            p={'independent':0,'fixed':(int(i<2)+int(j<2))/2,'switch':(int(i<2)+int(j>=2))/2}[law]
            assert r['risk'][i][j]==.75-.25*p
assert e['finite']['invalid_peek']==dict(blind=.75,read=.625)
print('Verified all 48 risks, the leak example and real ambiguity frequencies.')
PY
~~~

2026-12-24 复算通过。人工 3×16 种合法选址风险和违规示例一致。真实 1、5、15 分钟的全窗最大配对合计为 1532597、100434、8845，中位数分别为 40、10、2。跨区至少两对的窗口数分别为 12773、930、87。
