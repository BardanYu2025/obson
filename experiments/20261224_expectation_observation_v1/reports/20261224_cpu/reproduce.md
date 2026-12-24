# 核算和图中数据

这两段记录事后核对，均不训练。以[本次环境](../../README.md)设置好的仓库根目录、R、A 为准。已存在的报告只读。第一段枚举生成规律、核验权重与曝光、核算四格，第二段用相同模型和相同底稿重新分解。报告中的原输出独占创建，下方复算改用只读断言。

额外核对中最初把 FP64 矩阵求出的正交方向与已存成 FP32 的价格矩阵直接按双精度精度要求比较，未通过。复查使用同一校准样本重新求原双精度矩阵。双精度残差不超过 4×10⁻¹⁶，两种子与已舍入矩阵的乘积残差为 1.72×10⁻⁸ 和 1.25×10⁻⁸ 量级，逐元素检查了原矩阵舍入导致的误差界。正式评分显式只反投影价格的四个方向。该精度复核不改变发布代码和原 0.002 的价格漂移要求。

~~~bash
.venv/bin/python - "$A" <<'PY'
from pathlib import Path
from src.identity import ROOT, verify, read, sha, emit
from itertools import product
import numpy as np
import sys,torch,io,tarfile,hashlib
p=ROOT/'reports/20261224_cpu'
rev=verify()
labels=np.array(list(product((-1,1),repeat=4)))
sign=labels[:,0]*labels[:,2]
actual=labels[:,1]*labels[:,3]
w=np.where(sign==actual,7,1)
frequency={}
for a in (-1,1):
 ix=sign==a
 ww=w[ix]
 def average(x):
    return np.average(x[ix],weights=ww)
 val=[average(labels[:,1]),average(labels[:,3]),average(actual)]
 assert val==[0.,0.,a*.75]
 frequency[str(a)]=val
cases={}
from src.study import parent,encode,walk,loose,stream
from src.write import rows
from src.identity import CFG
from torch.nn import functional as F
torch.use_deterministic_algorithms(True)
torch.set_num_threads(1)
for i in (873,874):
 r=read(p/f'pair-{i}.json')
 repeat=read(p/f'replay-{i}.json')
 assert repeat['restored'] and r['sha']==repeat['sha'] and rev==r['release']==repeat['release']
 ck=ROOT/f'runs/pair-{i}.pt'
 assert sha(ck)==r['sha']
 saved=torch.load(ck,weights_only=True,map_location='cpu')
 b=saved['w']['basis'].numpy()
 d=saved['w']['d'][:8].double().numpy()
 parent_net=parent(Path(sys.argv[1]),'J',i)
 g=stream(CFG['fit'])
 x=torch.cat([walk(g,128,512),loose(g,128,512)])
 z=encode(parent_net,x)
 features=F.pad(rows(z).flatten(0,1).double(),(0,1),value=1.)
 target=(x.double()/z[:,2:3,None].double())[:,1:].flatten(0,1)
 D=torch.linalg.lstsq(features,target,driver='gelsd').solution[:8].numpy()
 assert np.array_equal(D.astype('f4'),d)
 prec=abs(b[:,4:].T@D).max()
 assert max(abs(b.T@b-np.eye(8)).max(),prec)<1e-12
 bound=abs(b[:,4:]).T @ (0.5*np.spacing(abs(d.astype('f4'))))
 assert np.all(abs(b[:,4:].T@d)<=(bound+1e-12))
 assert r['init']==hashlib.sha256(b''.join(x.numpy().tobytes() for x in saved['ms']['initial'].values())).hexdigest()
 assert r['history']['trace']['1']['single'][:2]==r['history']['trace']['1']['joint'][:2]
 for key in ('check','shift'):
  t=r['stats'][key]
  u=t['methods']['joint']
  for name,q in t['methods'].items():
   assert q['complete']==sum(q['success']) and len(q['success'])==128
   assert q['actual']==.5*(q['surprise']+q['expected'])
   if name!='joint':
    assert q['joint_minus_method']==(u['complete']-q['complete'])/128
  assert t['methods']['prior']['complete']==0
  assert u['mark_first_range']==0
  print(i,key,[(k,row['complete'],round(row['surprise'],4)) for k,row in t['methods'].items()])
 print(i,r['checks'],r['stats']['jump'])
 print(r['stats']['prices']['after'])
 cases[str(i)]={'checks':r['checks'],'exposure':r['history']['exposure'],'null_residual_double':float(prec),'max_roundoff_bound':float(bound.max()),'null_residual':float(abs(b[:,4:].T@d).max())}
assert cases['873']['exposure']==cases['874']['exposure']
assert read(p/'crosscheck.json')==dict(release=rev,sign_expectations=frequency,runs=cases)
PY
~~~

~~~bash
.venv/bin/python - "$A" <<'PY'
from pathlib import Path
import torch,sys,numpy as np
from src.identity import ROOT,CFG,read,sha,verify,emit
from src.study import models,parent,stream,panel,write_check
torch.set_num_threads(1)
torch.use_deterministic_algorithms(True)
rev=verify()
D=ROOT/'reports/20261224_cpu'
extra={}
charts={}
for seed in (873,874):
 p=ROOT/'runs'/f'pair-{seed}.pt'
 r=read(D/f'pair-{seed}.json')
 assert sha(p)==r['sha'] and rev==r['release']
 w=torch.load(p,map_location='cpu',weights_only=True)
 model=parent(Path(sys.argv[1]),'J',seed)
 ms=models(seed)
 for k,v in ms.items():v.load_state_dict(w['ms'][k])
 for label in ('check','shift'):
    x,y=panel(stream(CFG[label]),128,label=='shift')
    z,px,drift,_,_=write_check(model,w['w'],ms,x)
    out={}
    for method,marks in z.items():
        ans=marks.double()
        if method in ['initial','joint','single','prior']:
            a,b=w['coefs']['joint' if method=='prior' else method]
            ans=a+b*ans
        ref=r['stats'][label]['methods'][method]
        actual=ans[:,1].view(128,4)
        correct=(actual.sign()==y[:,1].view(128,4))
        assert correct.all(1).int().tolist()==ref['success']
        assert correct.double().mean()==ref['actual']
        # Walsh decomposition of the errors in the 4 matched answers.
        F=torch.tensor([[1,1,1,1],[-1,-1,1,1],[-1,1,-1,1],[1,-1,-1,1]],dtype=torch.float64)
        terms=actual@F.T/4
        mse=((terms-torch.tensor([0,0,0,1]))**2).mean(0)
        assert abs(mse.sum().item()-ref['balanced_mse'])<1e-10
        out[method]=dict(hits=correct.sum(0).tolist(),groups_by_score=torch.bincount(correct.sum(1),minlength=5).tolist(),mse_by_term=mse.tolist(),mean_by_term=terms.mean(0).tolist())
        if method=='joint':
            charts[str(seed)+label]=dict(a=y[0,0].item(),actual=ans[:4].tolist(),
               first=marks[:4,0].tolist(),obs=x[:4,:,3].tolist(),price=px[:4,:,3].tolist())
    extra[str(seed)+label]=out
    print(seed,label,out['joint'])
assert read(D/'decomposition.json')==dict(release=rev,posthoc=True,panels=extra)
import json
source=(D/'evidence.html').read_text()
assert charts==json.loads(source.split('const data=',1)[1].split(', stat=',1)[0])
PY
~~~
