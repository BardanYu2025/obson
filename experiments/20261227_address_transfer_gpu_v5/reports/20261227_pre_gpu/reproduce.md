# 复算补充证据

仅在核验过的第五版解压目录执行。需要 NumPy 和原环境。下列命令不会加载真实权重。实际行情仅用于价格算术与覆盖核对。合成测试以独立生成的随机数组为输入。价格数据位置不同时将 T 指向已核验的 inputs。

```bash
set -eo pipefail
export PYTHONPATH="$PWD" PYTHONDONTWRITEBYTECODE=1 OPENBLAS_NUM_THREADS=1
T=/root/autodl-tmp/babel-write-start-v2/inputs
python3 scripts/audit_cpu.py "$T"
python3 - <<'PY'
import json,numpy as np
from src import blind
rng=np.random.default_rng(700)
n=1373
x=rng.normal(size=(n,4093)).astype('f4')
market=rng.normal(size=(n,2048))
t=np.arange(n)
clock=np.column_stack([t*100,t*100+60,t//400])
y=np.repeat([-1,1,-1,1,0],[333,50,34,348,608])
s=np.repeat([-1,1,1],[383,382,608])
i=rng.permutation(n)
w,d,o=blind.fit(x,y[i],s[i],market,clock)
assert w.shape==(4094,19) and o.shape==(1373,19)
print(json.dumps(dict(fitted=d['in_sample'],oof=d['out_of_fold'],regularization=d['order'],w=list(w.shape),pred=list(o.shape))))
PY

python3 - "$T" <<'PY'
import sys,json,numpy as np,tempfile
from pathlib import Path
from types import SimpleNamespace
from src import heldout as h, blind,standalone as s
from src.tape import Panel
from src.identity import offline_ticks,CFG
p=Panel(Path(sys.argv[1]),offline_ticks())
d,i,_=h.matching(p)
ref=p.arrays(p.fit_rows)[0];r=p.rows['development'];q=p.arrays(r)[0]
by=s.order(ref[:,:,1:3])[i]
g=s.cells(s.quotes(q)['summary'][:,0],s.order(q[:,:,1:3]))
m=(by>0).any(1)&(by<0).any(1)
b=np.array([j[3] for j in r])
sup={k:h.paired(dict(content=np.zeros(len(b))),group,b)['effective'] for k,group in [('all',g),('old',g & m[:,None])]}
# Artificial input intervention, no real embeddings
rng=np.random.default_rng(2701)
n=40
bars=rng.uniform(90,110,(n,512,4)); bars.sort(axis=2);bars=bars[:,:,[1,3,0,2]]
f=SimpleNamespace(fit_rows=[('A',)]*n,rows={'development':[('B',)]*6},arrays=lambda r:(bars,None),candidates=np.tile(np.arange(32),(6,1)))
with tempfile.TemporaryDirectory() as td:
    folder=Path(td)/'native';fit=Path(td)/'fit';fit.mkdir()
    x=dict(content=rng.normal(size=(n,4093)),initial=rng.normal(size=(n,4093)))
    widths={k:v.shape[1] for k,v in {**x,**s.quotes(bars),**blind.unordered(bars)}.items()}
    for k in blind.ALL:
        x['cap_'+k]=rng.normal(size=(widths[k]+1,19))
    for k in s.SOURCES:
        x['w_'+k]=rng.normal(size=(widths[k]+1,10))
    np.savez(fit/'external.npz',**x)
    z=rng.normal(size=(6,4096)).astype('f4')
    def outputs(z,q):
        ob=h.External(f,folder)
        ob.add(slice(0,6),z,z,q,dict(unpack=q[:,:,1:3],decoded=q[:,:,1:3]))
        return {k:v[0] for k,v in ob.out.items()}
    a=outputs(z,bars[:6])
    f.candidates=np.tile(np.arange(39,7,-1),(6,1))
    z[:,:3]+=100
    swapped=outputs(z,bars[7:13])
    checks={}
    for k in ['full_content','bounded_content','scores_content']:
        np.testing.assert_array_equal(a[k],swapped[k])
        checks[k]='identical'
    assert not np.array_equal(a['cos_content'],swapped['cos_content'])
    assert not np.array_equal(a['truth'],swapped['truth'])
    print(json.dumps(dict(effective=sup,min_required=CFG['effective'],unchanged=checks,old_candidates_changed=True,answers_changed=True)))
PY
```
