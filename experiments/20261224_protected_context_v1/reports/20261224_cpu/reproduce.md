# 在同一固定仓库复核人工记录与市场统计

目录里的报告和模型资产只读。以下均在项目根目录执行。需要 [发布指纹](../../release.json)中的环境与原始资产。CPU 使用本地 .venv 内的 torch 2.8.0、numpy 2.3.3、pytest 8.4.2。只读人工 J 权重，不载入真实权重。

~~~bash
B=experiments/20261224_protected_context_v1
P=experiments/20261224_mirror_roll_v1
A="$P/runs/mirror-roll-cpu.tar.gz"
M=experiments/20261224_price_geometry_gpu_v1/runs/offline/test-remote/inputs
PY=.venv/bin/python
export PYTHONPATH="$PWD/$B"
export PYTHONDONTWRITEBYTECODE=1 VECLIB_MAXIMUM_THREADS=1 OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
"$PY" -m pytest -q -p no:cacheprovider "$B/tests"
"$PY" -c 'from src.identity import verify; print(verify())'
~~~

首发时在不存在本次输出的环境中执行下列命令。每个种子的 run 和 replay 是两个进程，市场二阶统计在独立进程执行两次。本次已完成，不要删除已有输出重跑。写入采用排他创建。

~~~bash
for seed in 873 874; do
  "$PY" -m src.study "$A" "$seed" run && "$PY" -m src.study "$A" "$seed" replay || break
done
"$PY" -m src.market "$M" run && "$PY" -m src.market "$M" replay
~~~

[人工重放 873](replay-873.json)和 [874](replay-874.json)在新进程中核对归档和主干身份，载入新增写入、读者、优化器及标定参数，核对 AdamW 步数和全部末步数值。没有再做一次训练更新。[市场重放](market-replay.json)核对所有字段，无真实神经网络。若仅复算报告，在上面设好环境后，把下面两段分别送入 "$PY" 的标准输入。文中移除了写文件的语句，已有报告不会覆盖。复算第二段需要[本地清单](local_archive.json)里的两个 memory 文件。

## 独立聚合与理论参照

~~~python
from src.identity import CFG, ROOT, read, sha, verify, emit
import torch
import numpy as np
import hashlib,itertools
torch.set_num_threads(1)
d=ROOT/'reports/20261224_cpu'
rel=verify()
for k in ['copied','adapted']:
 for f in read(ROOT/'experiment.json')['predecessor'][k]:
  assert sha(f['path'])==f['sha256']
runs={}
g=torch.Generator().manual_seed(CFG['draw'])
order=hashlib.sha256(b''.join(torch.randperm(2048,generator=g).numpy().tobytes() for _ in range(16))).hexdigest()
idx=torch.randint(256,(4000,256),generator=torch.Generator().manual_seed(151037)).numpy()
def confirm(q,a,b,ratio=True):
 a=np.array(a,dtype=float)
 b=np.array(b,dtype=float)
 v=1-a[idx].mean(1)/b[idx].mean(1) if ratio else (a-b)[idx].mean(1)
 np.testing.assert_allclose(q['interval'],np.quantile(v,[.025,.975]),rtol=0,atol=2e-13)
 assert abs(q['mean']-(1-a.mean()/b.mean() if ratio else (a-b).mean()))<1e-12
for i in (873,874):
 r=read(d/f'pair-{i}.json')
 a=r['stats']
 rp=read(d/f'replay-{i}.json')
 assert r['release']==rp['release']==rel and rp['restored'] and sha(ROOT/f'runs/memory-{i}.pt')==rp['sha']==r['sha']
 assert r['history']['order']==order and len(r['history']['trace'])==16
 assert r['init_writer']==r['writers']['fixed']!=r['writers']['learn']
 assert r['parameters']=={'writer':172,'reader':241}
 for k in ['unit128','unit512','vary128','vary512','null512']:
  p=a[k]
  assert len({str(t) for t in p['states'].values()})==1
  for col,comp in [('loss','hidden_gain'),('slope','slope_gain')]:
   v=p['paired'][col]
   for key,y in v.items():
    assert len(y)==256 and abs(np.mean(y)-p[col][key])<1e-12
    if key!='learn':confirm(p[comp][key],v['learn'],y)
 sw=a['switch']
 for key,v in sw['paired'].items():
  e=np.abs(np.array(v['estimate'])-sw['truth'])
  assert np.array_equal(e,v['error']) and not np.any((e>16)&(np.array(v['ok'])>0))
  assert sum(v['ok'])==sw['summary'][key]['correct']
  if key!='learn':confirm(sw['contrasts'][key],sw['paired']['learn']['ok'],v['ok'],False)
  s=np.array(sw['example']['series'][key])
  assert np.argmax(abs((s-s.mean()).cumsum()[:-1]))+2==v['estimate'][0]
 runs[str(i)]=dict(checks=r['checks'],tape=r['tape'],identity=r['init'],order=order,wall=a['wall'],parent=r['parent'],sha=r['sha'])
assert runs['873']['tape']==runs['874']['tape'] and runs['873']['identity']!=runs['874']['identity']
m=read(d/'market.json')
assert read(d/'market-replay.json')==dict(release=rel,result_sha=sha(d/'market.json'),all_fields_equal=True)
for k,p in m['periods'].items():
 b=np.array(p['blocks'])
 n=len(b)
 assert b[:,1].sum()==p['n'] and p['prior']+p['n']+p['skipped']==CFG['sources'][k]
 np.testing.assert_allclose(b[:,2:].sum(0)/p['n'],list(p['means'].values()),rtol=1e-12)
 rng=np.random.default_rng(CFG['seed'])
 v=b[rng.integers(n,size=(10000,n)),2:].sum(1)
 for key,q in p['contrasts'].items():
  a,t=key.split('_vs_')
  i,j=m['keys'].index(a),m['keys'].index(t)
  np.testing.assert_allclose(q['interval'],np.quantile(1-v[:,i]/v[:,j],[.025,.975]),rtol=0,atol=1e-13)
  assert abs(1-b[:,2+i].sum()/b[:,2+j].sum()-q['relative'])<1e-12
def oracle(a):
 v=np.array([w/(w+u+t) for w,u,t in itertools.product(a,range(3),range(3))])
 v2=np.mean(v*v)
 prior=.3125
 info=(v.mean()**2)/v2
 return dict(mean_magnitude=v.mean(),mse_zero=v2,oracle=info*prior,local=info*prior*prior,mean_product=info*prior**2/(prior+(1-prior)/63))
result=dict(release=rel,results=runs,oracle=dict(unit=oracle([1]),vary=oracle([1,2,3])),market={k:t['qualifies'] for k,t in m['periods'].items()},market_sha=sha(d/'market.json'),independent_aggregates=True)
assert result==read(d/'crosscheck.json')
~~~

## 事后局部响应界

~~~python
from src.identity import ROOT,read,sha,emit,verify
import numpy as np, torch,itertools
d=ROOT/'reports/20261224_cpu'
cc=read(d/'crosscheck.json')
a={}
for seed in ('873','874'):
 p=ROOT/f'runs/memory-{seed}.pt'
 assert sha(p)==cc['results'][seed]['sha']
 st=torch.load(p,weights_only=True,map_location='cpu')
 w={k:v.numpy().astype('float64') for k,v in st['ms']['learn'].items()}
 coef=st['coefs']['learn'].numpy()
 def block(x,name):
  h=x@w[name+'.0.weight'].T+w[name+'.0.bias']
  return (h/(1+np.exp(-h)))@w[name+'.2.weight'].T+w[name+'.2.bias']
 out={}
 for k,A in [('unit',[1]),('vary',[1,2,3])]:
  v=[u/(u+r+s) for u,r,s in itertools.product(A,range(3),range(3))]
  x=np.array([(i*s,j*s*b) for i,j,s,b in itertools.product(v,v,(-1,1),(-1,1))])
  same=x[:,0]*x[:,1]>0
  c=block(x,'writer')
  ca,cb=c[same].mean(0),c[~same].mean(0)
  g=(ca+cb)/2; r=(ca-cb)/2
  lo,hi=g-.75*r,g+.75*r
  gap=hi-lo
  # SiLU is (1+1/e)-Lipschitz on the whole real line.
  bound=(1+1/np.e)*(abs(w['reader.2.weight'].ravel())@abs(w['reader.0.weight'][:,4:]@gap))
  def f(u):
   return block(np.column_stack((c,np.broadcast_to(u,c.shape))),'reader').ravel()
  effect=f(hi)-f(lo)
  need=1.5*np.mean(v)
  assert max(abs(effect))<=bound+1e-10
  out[k]=dict(expected_unit=np.mean(v),r_slope=r@coef[:4],r_offset=g@coef[:4]+coef[4],norm_context_change=np.linalg.norm(gap),required=need,max_response=max(abs(effect)),signed_response=np.mean(effect*np.sign(x[:,1])),bound=bound,ratio_bound=bound/need,coordinate_expectation_same=ca.tolist(),coordinate_expectation_opposed=cb.tolist())
 a[seed]=out
print({i:{k:{t:round(z,6) for t,z in q.items() if not isinstance(z,list)} for k,q in v.items()} for i,v in a.items()})
result=dict(release=verify(),scope='posthoc_parameter_algebra_on_population_means_only',seeds=a)
assert result==read(d/'algebra.json')
~~~
