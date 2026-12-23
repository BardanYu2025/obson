# 人工审计的补充复算

从工作目录根进入，环境同本次 README。以下为已运行的算术，结果已经封存。复算时原输出文件不得覆盖。第一段只将最终余弦及向量范数的归约换成双精度，复核其余距离统计完全一致。不变更源文件、初值、人工输入、训练与判定。第二段为反例与数学推导的数值检查，不属于四组主判，也不新增训练。

## 最终归约

~~~python
import json
from src.full import *
from src.identity import read,ROOT
original=read(ROOT/"reports/20261223_cpu/full.json")
def exact(left,right,dim):
    v=left.double()
    w=right.double()
    assert dim==0
    return v.dot(w)/(v.norm()*w.norm())
# Only replace final reduction in the analysis. Same gradients and no changes to frozen files.
from pathlib import Path
s=Path(ROOT/"src/full.py").read_text()
s=s.replace("torch.nn.functional.cosine_similarity(", "exact(").replace("norm=float(flat[k].norm())","norm=float(flat[k].double().norm())")
s=s.replace('emit("full.json",', 'save_analysis("fp64.json",')
def save_analysis(name,payload):
    assert name=='fp64.json'
    for seed,rows in payload['results'].items():
        for k,r in rows.items():
            for key,val in r.items():
                if key not in ('norm','cosine_B'):
                    assert val==original['results'][str(seed)][k][key]
            assert abs(r['cosine_B'])<=1+1e-12
    emit(name,payload)
exec(compile(s,"exact_reduction","exec"),{"__name__":"__main__","__package__":"src","exact":exact,"save_analysis":save_analysis,"extra":None,"__builtins__":__builtins__})
~~~

## 固定预测、单改高价标签

~~~python
import torch,json
from src.identity import verify,emit,ROOT,read
from src.net import cost
torch.set_num_threads(1)
v=verify()
cfg=read(ROOT/'reports/20261223_cpu/arithmetic.json')
R=cfg['radius']
def split(e):
    m=e.mean(-1)
    r=torch.linalg.vector_norm(e-m[...,None],dim=-1)/2
    return cost(m,R)+cost(r,None)
g=torch.Generator().manual_seed(44)
err=6*torch.randn(2048,4,dtype=torch.float64,generator=g,requires_grad=True)
a=err.mean(1)
b=(err-a[:,None]).square().mean(1).sqrt()
assert torch.allclose(err.square().mean(1),a.square()+b.square())
assert torch.autograd.gradcheck(split,(err[:12],))
assert torch.allclose(split(err)[:,None],split(err[:,[3,1,2,0]])[:,None])
assert torch.allclose(split(torch.ones_like(err)*a[:,None]),cost(a,R))
def derivative(e):
    x=torch.tensor(e,dtype=torch.float64,requires_grad=True)
    def grad(loss):return torch.autograd.grad(loss,x)[0].tolist()
    return {"old":grad(cost(x,None).mean()),"candidate":grad(cost(x,R).mean()),"orthogonal":grad(split(x))}
checks={}
for y in [0.,3.,10.,30.]:
    base=derivative([y]*4)
    # Only H truth moves up. Same model output throughout.
    moved=derivative([y,y-1,y,y])
    checks[y]=dict(base=base,moved=moved)
    if y>1:
        assert moved['candidate']==base['candidate']
        assert moved['orthogonal'][1]<0<base['orthogonal'][1]
print(checks[10.])
emit("label-geometry.json",dict(source=v,meaning="Algebraic example only, no fit",rows=checks))
~~~
